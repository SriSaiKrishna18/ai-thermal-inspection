"""
models.segmenter.dataset
=========================
PyTorch Dataset for thermal anomaly segmentation.

Generates pairs of (thermal_image, hot_spot_mask) for training the U-Net.
Supports both real annotated data and synthetic mask generation.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class ThermalSegmentationDataset(Dataset):
    """
    Dataset for thermal hot-spot segmentation.

    Expects:
        data_dir/
        ├── images/     (thermal .npy or .png files)
        └── masks/      (binary mask .npy or .png — 1=hotspot, 0=normal)

    If no data exists, generates synthetic samples automatically.
    """

    def __init__(
        self,
        data_dir: str = "data/segmenter",
        split: str = "train",
        img_size: int = 256,
        augment: bool = True,
        max_synthetic: int = 500,
    ):
        self.split = split
        self.img_size = img_size
        self.augment = augment and (split == "train")

        self.image_dir = Path(data_dir) / "images" / split
        self.mask_dir = Path(data_dir) / "masks" / split

        self.image_files = []
        if self.image_dir.exists():
            self.image_files = sorted([
                f for f in self.image_dir.iterdir()
                if f.suffix in {".npy", ".png", ".jpg"}
            ])

        self._synthetic_count = max_synthetic if not self.image_files else 0
        if self._synthetic_count:
            logger.info(
                f"No data in {self.image_dir} — using {self._synthetic_count} "
                f"synthetic samples for {split}"
            )

    def __len__(self) -> int:
        return len(self.image_files) if self.image_files else self._synthetic_count

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        image : torch.Tensor (1, H, W)
            Normalized thermal image.
        mask : torch.Tensor (1, H, W)
            Binary hot-spot mask (0 or 1).
        temp_map : torch.Tensor (1, H, W)
            Normalized temperature map for temperature-weighted loss.
        """
        if self.image_files:
            return self._load_real(idx)
        return self._generate_synthetic(idx)

    def _load_real(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load real thermal image and corresponding mask."""
        img_path = self.image_files[idx]

        # Load thermal image
        if img_path.suffix == ".npy":
            thermal = np.load(str(img_path)).astype(np.float32)
        else:
            thermal = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # Load mask
        mask_path = self.mask_dir / f"{img_path.stem}.npy"
        if mask_path.exists():
            mask = np.load(str(mask_path)).astype(np.float32)
        else:
            mask_path = self.mask_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                mask = (mask > 127).astype(np.float32)
            else:
                # Auto-generate mask from temperature threshold
                threshold = np.percentile(thermal, 90)
                mask = (thermal > threshold).astype(np.float32)

        return self._prepare_tensors(thermal, mask)

    def _generate_synthetic(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate synthetic thermal scene with ground-truth mask."""
        from thermaltools.radiometric import generate_synthetic_thermal, SyntheticSceneConfig

        config = SyntheticSceneConfig(
            height=self.img_size,
            width=self.img_size,
            num_components=np.random.randint(2, 6),
            anomaly_probability=0.5,
            noise_std=0.3,
        )
        thermal, annotations = generate_synthetic_thermal(config, seed=idx * 7 + 42)

        # Build ground truth mask from annotations
        mask = np.zeros_like(thermal)
        for ann in annotations:
            if ann.get("is_anomaly", False):
                x1, y1, x2, y2 = [int(v) for v in ann["bbox"]]
                # Create soft Gaussian hotspot within the anomalous component
                cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
                sigma_y = max((y2 - y1) // 4, 3)
                sigma_x = max((x2 - x1) // 4, 3)

                for y in range(max(0, y1), min(self.img_size, y2)):
                    for x in range(max(0, x1), min(self.img_size, x2)):
                        dist = ((y - cy) / sigma_y) ** 2 + ((x - cx) / sigma_x) ** 2
                        mask[y, x] = max(mask[y, x], np.exp(-dist / 2))

        # Binarize mask
        mask = (mask > 0.3).astype(np.float32)

        return self._prepare_tensors(thermal, mask)

    def _prepare_tensors(
        self, thermal: np.ndarray, mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resize, augment, normalize, and convert to tensors."""
        # Resize
        thermal = cv2.resize(thermal, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # Augmentation
        if self.augment:
            thermal, mask = self._augment(thermal, mask)

        # Normalize thermal to [0, 1] for model input
        temp_map = thermal.copy()
        t_min, t_max = thermal.min(), thermal.max()
        if t_max - t_min > 1e-8:
            thermal_norm = (thermal - t_min) / (t_max - t_min)
            temp_norm = (temp_map - t_min) / (t_max - t_min)
        else:
            thermal_norm = np.zeros_like(thermal)
            temp_norm = np.zeros_like(temp_map)

        # To tensors
        image_t = torch.from_numpy(thermal_norm).unsqueeze(0).float()     # (1, H, W)
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()              # (1, H, W)
        temp_t = torch.from_numpy(temp_norm).unsqueeze(0).float()         # (1, H, W)

        return image_t, mask_t, temp_t

    def _augment(
        self, thermal: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply paired augmentations (same transform to image and mask)."""
        # Horizontal flip
        if np.random.random() < 0.5:
            thermal = np.fliplr(thermal).copy()
            mask = np.fliplr(mask).copy()

        # Rotation (±10°)
        if np.random.random() < 0.3:
            angle = np.random.uniform(-10, 10)
            h, w = thermal.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            thermal = cv2.warpAffine(thermal, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (w, h), borderMode=cv2.BORDER_CONSTANT)

        # Temperature jitter (only on thermal, not mask)
        if np.random.random() < 0.5:
            jitter = np.random.uniform(-2.0, 2.0)
            thermal = thermal + jitter

        # Gaussian noise
        if np.random.random() < 0.3:
            noise = np.random.randn(*thermal.shape).astype(np.float32) * 0.5
            thermal = thermal + noise

        return thermal, mask


def generate_synthetic_segmentation_dataset(
    output_dir: str = "data/segmenter",
    num_train: int = 400,
    num_val: int = 80,
    img_size: int = 256,
):
    """Generate synthetic dataset for segmentation training."""
    from thermaltools.radiometric import generate_synthetic_thermal, SyntheticSceneConfig

    output = Path(output_dir)

    for split, count in [("train", num_train), ("val", num_val)]:
        img_dir = output / "images" / split
        mask_dir = output / "masks" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            config = SyntheticSceneConfig(
                height=img_size, width=img_size,
                num_components=np.random.randint(2, 6),
                anomaly_probability=0.5,
            )
            thermal, annotations = generate_synthetic_thermal(config, seed=i)

            # Build mask
            mask = np.zeros((img_size, img_size), dtype=np.float32)
            for ann in annotations:
                if ann.get("is_anomaly", False):
                    x1, y1, x2, y2 = [int(v) for v in ann["bbox"]]
                    mask[y1:y2, x1:x2] = 1.0

            np.save(str(img_dir / f"{i:05d}.npy"), thermal)
            np.save(str(mask_dir / f"{i:05d}.npy"), mask)

        logger.info(f"Generated {count} {split} segmentation samples")
