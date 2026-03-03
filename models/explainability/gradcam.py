"""
models.explainability.gradcam
==============================
Grad-CAM (Gradient-weighted Class Activation Mapping) for the
thermal anomaly segmentation model.

Provides visual explanations of why specific regions were flagged
as anomalies by highlighting the most influential spatial areas.
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class GradCAM:
    """
    Grad-CAM implementation for the thermal segmentation U-Net.

    Computes gradient-weighted activation maps that highlight
    spatial regions most influential for the model's prediction.

    Parameters
    ----------
    model : torch.nn.Module
        The segmentation model.
    target_layer : str
        Name of the layer to compute activations from.
        Typically the last encoder block or bottleneck.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: Optional[str] = None,
    ):
        self.model = model
        self._activations = None
        self._gradients = None
        self._hooks = []

        # Find target layer
        if target_layer:
            layer = dict(model.named_modules()).get(target_layer)
        else:
            # Default: use the bottleneck layer
            layer = getattr(model, "bottleneck", None)
            if layer is None:
                # Fallback: last module in the model
                modules = list(model.modules())
                layer = modules[-2] if len(modules) > 1 else modules[-1]

        if layer is not None:
            self._register_hooks(layer)

    def _register_hooks(self, layer):
        """Register forward and backward hooks on the target layer."""
        def forward_hook(module, input, output):
            self._activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(layer.register_forward_hook(forward_hook))
        self._hooks.append(layer.register_full_backward_hook(backward_hook))

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor : torch.Tensor (1, 1, H, W)
            Input thermal image tensor.
        target_mask : torch.Tensor, optional
            Region to explain. If None, explains the full prediction.

        Returns
        -------
        np.ndarray (H, W)
            Grad-CAM heatmap normalized to [0, 1].
        """
        self.model.eval()

        # Enable gradient computation
        input_tensor.requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)

        # Backward pass
        self.model.zero_grad()

        if target_mask is not None:
            # Explain specific region
            loss = (output * target_mask).sum()
        else:
            # Explain full prediction
            loss = output.sum()

        loss.backward()

        if self._gradients is None or self._activations is None:
            logger.warning("Grad-CAM hooks failed to capture activations/gradients")
            return np.zeros(input_tensor.shape[2:], dtype=np.float32)

        # Compute Grad-CAM
        # Global average pooling of gradients
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (B, 1, h, w)

        # ReLU — only positive contributions
        cam = F.relu(cam)

        # Resize to input size
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    def generate_overlay(
        self,
        thermal_image: np.ndarray,
        cam_heatmap: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Create a colored overlay of the Grad-CAM heatmap on the thermal image.

        Returns
        -------
        np.ndarray (H, W, 3) uint8
            RGB overlay image.
        """
        import cv2

        # Normalize thermal to grayscale
        t_norm = thermal_image.astype(np.float32)
        t_min, t_max = t_norm.min(), t_norm.max()
        if t_max - t_min > 1e-8:
            t_norm = (t_norm - t_min) / (t_max - t_min)
        t_gray = (t_norm * 255).astype(np.uint8)
        t_rgb = cv2.cvtColor(t_gray, cv2.COLOR_GRAY2RGB)

        # Apply JET colormap to heatmap
        heatmap_uint8 = (cam_heatmap * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(t_rgb, 1 - alpha, heatmap_colored, alpha, 0)

        return overlay

    def cleanup(self):
        """Remove registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def __del__(self):
        self.cleanup()
