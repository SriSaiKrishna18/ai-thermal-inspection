"""
models.segmenter.inference
==========================
Anomaly segmentation inference engine.

Post-processing pipeline:
  1. Run U-Net forward pass → probability mask
  2. Threshold to binary mask
  3. Connected component analysis → individual anomaly regions
  4. Compute per-region temperature statistics (mean, max, 95th percentile)
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from models.segmenter.model import ThermalUNet

logger = logging.getLogger(__name__)


class AnomalySegmenter:
    """
    Thermal anomaly segmenter.

    Detects and delineates hot-spot regions in thermal images,
    returning both the binary mask and per-region temperature stats.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        img_size: int = 256,
        threshold: float = 0.5,
        min_area_ratio: float = 0.001,
        device: str = "cpu",
    ):
        self.img_size = img_size
        self.threshold = threshold
        self.min_area_ratio = min_area_ratio
        self.device = torch.device(device)
        self._model = None

        if model_path:
            self.load(model_path)
        else:
            default_path = "models/segmenter/weights/best.pt"
            if Path(default_path).exists():
                self.load(default_path)

    def load(self, model_path: str):
        """Load trained U-Net model from checkpoint."""
        path = Path(model_path)
        if not path.exists():
            logger.warning(f"Model not found at {model_path}. Running in fallback mode.")
            return

        checkpoint = torch.load(str(path), map_location=self.device, weights_only=False)

        self._model = ThermalUNet(in_channels=1, base_filters=64, depth=4)
        if "model_state_dict" in checkpoint:
            self._model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self._model.load_state_dict(checkpoint)

        self._model = self._model.to(self.device)
        self._model.eval()
        logger.info(f"Loaded segmenter from {model_path}")

    def segment(
        self,
        thermal_image: np.ndarray,
        temp_map: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, list[dict]]:
        """
        Segment hot-spot anomalies in a thermal image.

        Parameters
        ----------
        thermal_image : np.ndarray (HxW, float32)
            Thermal image (either normalized or raw temperature).
        temp_map : np.ndarray (HxW, float32), optional
            Raw temperature map in °C for computing per-region stats.
            If not provided, uses thermal_image as temperature source.

        Returns
        -------
        mask : np.ndarray (HxW, uint8)
            Binary mask: 1 = hot-spot anomaly, 0 = normal.
        regions : list[dict]
            Per-region statistics:
            - bbox: [x1, y1, x2, y2]
            - area_pixels: int
            - mean_temp: float
            - max_temp: float
            - p95_temp: float (95th percentile)
            - centroid: [cx, cy]
        """
        if temp_map is None:
            temp_map = thermal_image

        if self._model is not None:
            mask = self._model_segment(thermal_image)
        else:
            mask = self._fallback_segment(thermal_image)

        # Post-process: extract connected regions
        regions = self._extract_regions(mask, temp_map)

        return mask, regions

    def _model_segment(self, image: np.ndarray) -> np.ndarray:
        """Run U-Net inference."""
        orig_h, orig_w = image.shape[:2]

        # Preprocess
        img = cv2.resize(image.astype(np.float32), (self.img_size, self.img_size))
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 1e-8:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)

        # To tensor: (1, 1, H, W)
        tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(self.device)

        # Forward pass
        with torch.no_grad():
            prob = self._model(tensor)

        # Back to numpy, resize to original
        prob_np = prob.squeeze().cpu().numpy()
        prob_resized = cv2.resize(prob_np, (orig_w, orig_h))

        # Threshold
        mask = (prob_resized > self.threshold).astype(np.uint8)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask

    def _fallback_segment(self, image: np.ndarray) -> np.ndarray:
        """
        Fallback segmentation when no trained model is available.
        Uses adaptive thresholding on the temperature map.
        """
        # Percentile-based thresholding (top 10% as anomalies)
        threshold = np.percentile(image, 90)
        mask = (image > threshold).astype(np.uint8)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        return mask

    def _extract_regions(
        self, mask: np.ndarray, temp_map: np.ndarray
    ) -> list[dict]:
        """Extract connected components and compute per-region statistics."""
        h, w = mask.shape
        min_area = int(h * w * self.min_area_ratio)

        # Connected component analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8,
        )

        regions = []
        for i in range(1, num_labels):  # skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                continue

            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            rw = stats[i, cv2.CC_STAT_WIDTH]
            rh = stats[i, cv2.CC_STAT_HEIGHT]

            # Extract temperature values in this region
            region_mask = (labels == i)
            region_temps = temp_map[region_mask]

            if len(region_temps) == 0:
                continue

            regions.append({
                "bbox": [int(x), int(y), int(x + rw), int(y + rh)],
                "area_pixels": int(area),
                "area_ratio": float(area / (h * w)),
                "mean_temp": float(np.mean(region_temps)),
                "max_temp": float(np.max(region_temps)),
                "min_temp": float(np.min(region_temps)),
                "p95_temp": float(np.percentile(region_temps, 95)),
                "std_temp": float(np.std(region_temps)),
                "centroid": [float(centroids[i][0]), float(centroids[i][1])],
            })

        # Sort by max temperature (hottest first)
        regions.sort(key=lambda r: r["max_temp"], reverse=True)

        return regions

    def segment_batch(
        self, images: list[np.ndarray], **kwargs
    ) -> list[Tuple[np.ndarray, list[dict]]]:
        """Segment a batch of thermal images."""
        return [self.segment(img, **kwargs) for img in images]
