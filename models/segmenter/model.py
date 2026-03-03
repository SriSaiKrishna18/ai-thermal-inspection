"""
models.segmenter.model
======================
Thermal U-Net for hot-spot anomaly segmentation.

Architecture:
  - Dual-branch encoder: thermal intensity + gradient magnitude
  - ResNet34-style encoder blocks with skip connections
  - Decoder with transposed convolutions
  - Single-channel sigmoid output (hot-spot probability per pixel)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ConvBlock(nn.Module):
    """Double convolution block: Conv → BN → ReLU → Conv → BN → ReLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    """Residual double convolution with skip connection."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv_block = ConvBlock(in_ch, out_ch, dropout)
        self.residual = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x) + self.residual(x)


class ThermalUNet(nn.Module):
    """
    U-Net with dual-branch encoder for thermal anomaly segmentation.

    Branch 1 (thermal): Processes raw temperature intensity
    Branch 2 (gradient): Processes spatial gradient magnitude for edge-aware detection

    The branches are fused at the bottleneck and decoded jointly.

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for grayscale thermal, 2 for dual-branch).
    base_filters : int
        Number of filters in the first encoder block. Doubles at each level.
    depth : int
        Number of encoder/decoder levels.
    dropout : float
        Dropout rate for regularization.
    use_gradient_branch : bool
        If True, adds a parallel gradient-magnitude encoder branch.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_filters: int = 64,
        depth: int = 4,
        dropout: float = 0.1,
        use_gradient_branch: bool = True,
    ):
        super().__init__()
        self.depth = depth
        self.use_gradient_branch = use_gradient_branch

        # ── Thermal encoder ───────────────────────────────────────────
        self.thermal_encoders = nn.ModuleList()
        self.thermal_pools = nn.ModuleList()

        ch_in = in_channels
        encoder_channels = []  # track channel sizes for skip connections

        for i in range(depth):
            ch_out = base_filters * (2 ** i)
            self.thermal_encoders.append(
                ResidualConvBlock(ch_in, ch_out, dropout if i > 0 else 0)
            )
            self.thermal_pools.append(nn.MaxPool2d(2))
            encoder_channels.append(ch_out)
            ch_in = ch_out

        # ── Gradient encoder (parallel branch) ────────────────────────
        if use_gradient_branch:
            self.gradient_encoders = nn.ModuleList()
            self.gradient_pools = nn.ModuleList()
            g_in = 1  # gradient magnitude is single-channel
            for i in range(depth):
                g_out = base_filters * (2 ** i) // 2  # half the filters
                self.gradient_encoders.append(
                    ConvBlock(g_in, g_out, dropout if i > 0 else 0)
                )
                self.gradient_pools.append(nn.MaxPool2d(2))
                g_in = g_out

        # ── Bottleneck ────────────────────────────────────────────────
        bottleneck_in = base_filters * (2 ** (depth - 1))
        if use_gradient_branch:
            bottleneck_in += base_filters * (2 ** (depth - 1)) // 2
        bottleneck_out = base_filters * (2 ** depth)

        self.bottleneck = ResidualConvBlock(bottleneck_in, bottleneck_out, dropout)

        # ── Decoder ───────────────────────────────────────────────────
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in range(depth - 1, -1, -1):
            ch_up = base_filters * (2 ** (i + 1)) if i < depth - 1 else bottleneck_out
            ch_skip = encoder_channels[i]
            ch_out = base_filters * (2 ** i)

            self.upconvs.append(
                nn.ConvTranspose2d(ch_up, ch_out, kernel_size=2, stride=2)
            )
            self.decoders.append(
                ResidualConvBlock(ch_out + ch_skip, ch_out, dropout if i > 0 else 0)
            )

        # ── Output head ───────────────────────────────────────────────
        self.output_conv = nn.Sequential(
            nn.Conv2d(base_filters, base_filters // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_filters // 2, 1, 1),
            nn.Sigmoid(),
        )

        # ── Attention gates (squeeze-excitation for skip connections) ─
        self.attention_gates = nn.ModuleList()
        for i in range(depth):
            ch = encoder_channels[i]
            self.attention_gates.append(
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(ch, ch // 4, 1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(ch // 4, ch, 1),
                    nn.Sigmoid(),
                )
            )

    def _compute_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spatial gradient magnitude using Sobel filters."""
        # Sobel kernels
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
            dtype=x.dtype, device=x.device,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
            dtype=x.dtype, device=x.device,
        ).view(1, 1, 3, 3)

        # Apply to each channel independently
        gx = F.conv2d(x, sobel_x, padding=1, groups=x.shape[1])
        gy = F.conv2d(x, sobel_y, padding=1, groups=x.shape[1])
        magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        # Average across channels if multi-channel
        if magnitude.shape[1] > 1:
            magnitude = magnitude.mean(dim=1, keepdim=True)

        return magnitude

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input thermal image, shape (B, 1, H, W).

        Returns
        -------
        torch.Tensor
            Hot-spot probability mask, shape (B, 1, H, W), values in [0, 1].
        """
        # ── Encode thermal branch ─────────────────────────────────────
        skips = []
        t = x
        for enc, pool in zip(self.thermal_encoders, self.thermal_pools):
            t = enc(t)
            skips.append(t)
            t = pool(t)

        # ── Encode gradient branch ────────────────────────────────────
        if self.use_gradient_branch:
            grad = self._compute_gradient(x)
            g = grad
            for enc, pool in zip(self.gradient_encoders, self.gradient_pools):
                g = enc(g)
                g = pool(g)
            # Fuse branches at bottleneck
            t = torch.cat([t, g], dim=1)

        # ── Bottleneck ────────────────────────────────────────────────
        t = self.bottleneck(t)

        # ── Decode ────────────────────────────────────────────────────
        for i, (upconv, decoder, attn_gate) in enumerate(
            zip(self.upconvs, self.decoders, reversed(list(self.attention_gates)))
        ):
            t = upconv(t)
            skip = skips[self.depth - 1 - i]

            # Attention gate on skip connection
            att = attn_gate(skip)
            skip = skip * att

            # Handle size mismatch
            if t.shape[2:] != skip.shape[2:]:
                t = F.interpolate(t, size=skip.shape[2:], mode="bilinear", align_corners=False)

            t = torch.cat([t, skip], dim=1)
            t = decoder(t)

        return self.output_conv(t)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Predict binary mask from input."""
        self.eval()
        prob = self.forward(x)
        return (prob > threshold).float()

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(
    in_channels: int = 1,
    base_filters: int = 64,
    depth: int = 4,
    use_gradient_branch: bool = True,
    pretrained: bool = False,
) -> ThermalUNet:
    """Factory function to build the segmentation model."""
    model = ThermalUNet(
        in_channels=in_channels,
        base_filters=base_filters,
        depth=depth,
        use_gradient_branch=use_gradient_branch,
    )

    if pretrained:
        # TODO: load pretrained weights from model registry
        pass

    total_params = model.count_parameters()
    print(f"ThermalUNet created: {total_params:,} parameters "
          f"({'gradient branch' if use_gradient_branch else 'single branch'})")
    return model
