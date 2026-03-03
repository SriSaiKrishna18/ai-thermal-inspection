"""
models.detector.config
======================
YOLOv8 training configuration for thermal component detection.

Trained on FLIR ADAS v2 thermal dataset (14 classes).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# 14 FLIR ADAS thermal detection classes (matching trained model)
COMPONENT_CLASSES = [
    "person",
    "car",
    "bike",
    "motor",
    "bus",
    "truck",
    "light",
    "sign",
    "other_vehicle",
    "hydrant",
    "dog",
    "deer",
    "skateboard",
    "stroller",
]

CLASS_TO_ID = {cls: i for i, cls in enumerate(COMPONENT_CLASSES)}
ID_TO_CLASS = {i: cls for i, cls in enumerate(COMPONENT_CLASSES)}



@dataclass
class DetectorConfig:
    """Configuration for YOLOv8 thermal component detector."""

    # ── Model ─────────────────────────────────────────────────────────
    model_name: str = "yolov8n"           # nano model trained on FLIR ADAS v2
    pretrained: bool = True                # use COCO pretrained weights
    num_classes: int = len(COMPONENT_CLASSES)  # 14 FLIR ADAS classes
    input_size: int = 640                  # 640×512 resized to 640×640

    # ── Training ──────────────────────────────────────────────────────
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.01
    weight_decay: float = 0.0005
    warmup_epochs: int = 3
    patience: int = 20                     # early stopping patience
    optimizer: str = "AdamW"
    scheduler: str = "cosine"
    amp: bool = True                       # mixed precision training

    # ── Augmentation ──────────────────────────────────────────────────
    hsv_h: float = 0.0                     # no hue shift for thermal
    hsv_s: float = 0.0                     # no saturation for thermal
    hsv_v: float = 0.1                     # slight brightness variation
    degrees: float = 5.0                   # rotation
    translate: float = 0.1
    scale: float = 0.3
    shear: float = 2.0
    flipud: float = 0.0                    # no vertical flip for equipment
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.15

    # ── Thermal-specific augmentation ─────────────────────────────────
    temperature_jitter: float = 2.0        # ±°C random noise
    emissivity_variation: float = 0.05     # ± emissivity perturbation
    thermal_bloom_prob: float = 0.2        # heat spread artifact probability

    # ── Inference ─────────────────────────────────────────────────────
    confidence_threshold: float = 0.35     # lower for better recall (0.696 P @ 0.35)
    iou_threshold: float = 0.5
    max_detections: int = 100

    # ── Paths ─────────────────────────────────────────────────────────
    data_dir: str = "data/detector"
    weights_dir: str = "models/detector/weights"
    export_onnx: bool = True

    # ── Experiment tracking ───────────────────────────────────────────
    wandb_project: str = "thermalguard-detector"
    wandb_enabled: bool = False

    def to_yaml_dict(self) -> dict:
        """Convert to YOLO-compatible data.yaml dict."""
        return {
            "path": str(Path(self.data_dir).resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": self.num_classes,
            "names": COMPONENT_CLASSES,
        }


@dataclass
class DetectorMetrics:
    """Tracked metrics for detector evaluation."""
    map50: float = 0.0
    map50_95: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    inference_time_ms: float = 0.0
    per_class_ap: dict = field(default_factory=dict)
