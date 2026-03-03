"""
models.detector.dataset
========================
PyTorch Dataset for thermal component detection training.

Supports:
  - YOLO-format annotation files (class x_center y_center width height)
  - Synthetic thermal data generation via thermaltools
  - Thermal-specific augmentations
"""

import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from models.detector.config import COMPONENT_CLASSES, CLASS_TO_ID, DetectorConfig

logger = logging.getLogger(__name__)


class ThermalDetectionDataset(Dataset):
    """
    PyTorch Dataset for thermal component detection.

    Loads thermal images and YOLO-format bounding box annotations.
    Applies thermal-specific preprocessing and augmentations.

    Directory structure expected:
        data_dir/
        ├── images/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── labels/
            ├── train/   (YOLO format: class x_center y_center w h)
            ├── val/
            └── test/
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        config: Optional[DetectorConfig] = None,
        transform: bool = True,
    ):
        self.config = config or DetectorConfig()
        self.split = split
        self.transform = transform and (split == "train")
        self.input_size = self.config.input_size

        self.image_dir = Path(data_dir) / "images" / split
        self.label_dir = Path(data_dir) / "labels" / split

        self.image_files = []
        if self.image_dir.exists():
            self.image_files = sorted([
                f for f in self.image_dir.iterdir()
                if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".npy"}
            ])

        if len(self.image_files) == 0:
            logger.warning(
                f"No images found in {self.image_dir}. "
                "Use generate_synthetic_dataset() to create training data."
            )

    def __len__(self) -> int:
        return max(len(self.image_files), 1)  # at least 1 for synthetic

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, dict]:
        if len(self.image_files) > 0:
            return self._load_real(idx)
        else:
            return self._generate_synthetic(idx)

    def _load_real(self, idx: int) -> Tuple[torch.Tensor, dict]:
        """Load a real thermal image and its annotations."""
        img_path = self.image_files[idx % len(self.image_files)]

        # Load image (grayscale thermal or pre-processed)
        if img_path.suffix == ".npy":
            thermal = np.load(str(img_path)).astype(np.float32)
        else:
            thermal = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)

        # Load labels (YOLO format)
        label_path = self.label_dir / f"{img_path.stem}.txt"
        boxes, classes = self._parse_yolo_labels(label_path, thermal.shape)

        # Resize
        h, w = thermal.shape[:2]
        thermal = cv2.resize(thermal, (self.input_size, self.input_size))

        # Apply thermal augmentations
        if self.transform:
            thermal = self._apply_augmentations(thermal)

        # Normalize to [0, 1]
        thermal = (thermal - thermal.min()) / (thermal.max() - thermal.min() + 1e-8)

        # Convert to tensor (1, H, W) for single-channel thermal
        tensor = torch.from_numpy(thermal).unsqueeze(0).float()
        # Repeat to 3 channels for pretrained backbone compatibility
        tensor = tensor.repeat(3, 1, 1)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if len(boxes) > 0
                     else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(classes, dtype=torch.int64) if len(classes) > 0
                      else torch.zeros((0,), dtype=torch.int64),
            "image_path": str(img_path),
        }

        return tensor, target

    def _generate_synthetic(self, idx: int) -> Tuple[torch.Tensor, dict]:
        """Generate a synthetic thermal scene for training."""
        from thermaltools.radiometric import generate_synthetic_thermal, SyntheticSceneConfig

        config = SyntheticSceneConfig(
            height=self.input_size,
            width=self.input_size,
            num_components=np.random.randint(2, 8),
            anomaly_probability=0.4,
        )
        thermal, annotations = generate_synthetic_thermal(config, seed=idx)

        # Apply thermal augmentations
        if self.transform:
            thermal = self._apply_augmentations(thermal)

        # Normalize
        thermal = (thermal - thermal.min()) / (thermal.max() - thermal.min() + 1e-8)
        tensor = torch.from_numpy(thermal).unsqueeze(0).float().repeat(3, 1, 1)

        # Convert annotations to YOLO format boxes
        boxes = []
        classes = []
        for ann in annotations:
            x1, y1, x2, y2 = ann["bbox"]
            boxes.append([x1, y1, x2, y2])
            label = ann.get("label", "other")
            classes.append(CLASS_TO_ID.get(label, CLASS_TO_ID["other"]))

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes
                     else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(classes, dtype=torch.int64) if classes
                      else torch.zeros((0,), dtype=torch.int64),
            "image_path": f"synthetic_{idx}",
        }

        return tensor, target

    def _parse_yolo_labels(
        self, label_path: Path, img_shape: tuple
    ) -> Tuple[list, list]:
        """Parse YOLO format labels (class x_center y_center width height)."""
        boxes = []
        classes = []
        if not label_path.exists():
            return boxes, classes

        h, w = img_shape[:2]
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                # Convert YOLO (normalized center) to absolute (x1, y1, x2, y2)
                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h
                boxes.append([x1, y1, x2, y2])
                classes.append(cls_id)

        return boxes, classes

    def _apply_augmentations(self, thermal: np.ndarray) -> np.ndarray:
        """Apply thermal-specific augmentations."""
        cfg = self.config

        # Temperature jitter
        if np.random.random() < 0.5:
            jitter = np.random.uniform(-cfg.temperature_jitter, cfg.temperature_jitter)
            thermal = thermal + jitter

        # Random flip
        if np.random.random() < cfg.fliplr:
            thermal = np.fliplr(thermal).copy()

        # Random rotation
        if np.random.random() < 0.3:
            angle = np.random.uniform(-cfg.degrees, cfg.degrees)
            M = cv2.getRotationMatrix2D(
                (thermal.shape[1] / 2, thermal.shape[0] / 2), angle, 1.0
            )
            thermal = cv2.warpAffine(
                thermal, M, (thermal.shape[1], thermal.shape[0]),
                borderMode=cv2.BORDER_REFLECT,
            )

        # Thermal bloom (heat spread artifact)
        if np.random.random() < cfg.thermal_bloom_prob:
            ksize = np.random.choice([5, 7, 9])
            bloom = cv2.GaussianBlur(thermal, (ksize, ksize), 0)
            alpha = np.random.uniform(0.05, 0.15)
            thermal = thermal * (1 - alpha) + bloom * alpha

        return thermal.astype(np.float32)


def generate_synthetic_dataset(
    output_dir: str,
    num_train: int = 500,
    num_val: int = 100,
    num_test: int = 100,
    img_size: int = 640,
):
    """
    Generate a complete synthetic thermal detection dataset.

    Creates YOLO-format directory structure with synthetic thermal
    images and corresponding bounding box labels.
    """
    from thermaltools.radiometric import generate_synthetic_thermal, SyntheticSceneConfig

    output = Path(output_dir)

    for split, count in [("train", num_train), ("val", num_val), ("test", num_test)]:
        img_dir = output / "images" / split
        lbl_dir = output / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(count):
            config = SyntheticSceneConfig(
                height=img_size, width=img_size,
                num_components=np.random.randint(2, 8),
                anomaly_probability=0.4,
            )
            thermal, annotations = generate_synthetic_thermal(config, seed=i + count)

            # Save image
            np.save(str(img_dir / f"{i:05d}.npy"), thermal)

            # Save labels in YOLO format
            h, w = thermal.shape[:2]
            with open(lbl_dir / f"{i:05d}.txt", "w") as f:
                for ann in annotations:
                    x1, y1, x2, y2 = ann["bbox"]
                    cls_id = CLASS_TO_ID.get(ann.get("label", "other"), 9)
                    xc = (x1 + x2) / 2 / w
                    yc = (y1 + y2) / 2 / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        logger.info(f"Generated {count} {split} samples in {output}")

    # Create data.yaml
    config = DetectorConfig(data_dir=str(output))
    import yaml
    yaml_path = output / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(config.to_yaml_dict(), f, default_flow_style=False)

    logger.info(f"Dataset YAML saved to {yaml_path}")
