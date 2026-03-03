"""
models.detector.train
=====================
YOLOv10 training pipeline for thermal component detection.

Features:
  - Transfer learning from COCO/FLIR ADAS pretrained weights
  - Thermal-specific augmentation config (disables RGB-only transforms)
  - W&B experiment tracking integration
  - ONNX export after training
  - Evaluation with per-class mAP

Usage:
    python -m models.detector.train
    python -m models.detector.train --epochs 200 --batch-size 32
"""

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def train(
    epochs: int = 100,
    batch_size: int = 16,
    img_size: int = 640,
    model_size: str = "yolov10n",
    data_yaml: str = None,
    pretrained: bool = True,
    device: str = "",
    wandb_enabled: bool = False,
    resume: str = None,
):
    """
    Train YOLOv10 model for thermal component detection.

    Parameters
    ----------
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size per GPU.
    img_size : int
        Input image size (square).
    model_size : str
        YOLO variant: yolov10n, yolov10s, yolov10m, yolov10l, yolov10x.
    data_yaml : str
        Path to data.yaml. If None, generates synthetic dataset.
    pretrained : bool
        Use COCO pretrained weights for transfer learning.
    device : str
        CUDA device(s) or 'cpu'. Empty string = auto-detect.
    wandb_enabled : bool
        Enable W&B experiment tracking.
    resume : str
        Path to checkpoint to resume training from.
    """
    from models.detector.config import DetectorConfig, COMPONENT_CLASSES

    config = DetectorConfig(
        model_name=model_size,
        epochs=epochs,
        batch_size=batch_size,
        input_size=img_size,
    )

    # ── Generate synthetic data if no real data available ──────────────
    if data_yaml is None:
        logger.info("No data.yaml provided — generating synthetic dataset...")
        from models.detector.dataset import generate_synthetic_dataset
        data_dir = "data/detector"
        generate_synthetic_dataset(
            output_dir=data_dir,
            num_train=300,
            num_val=60,
            num_test=60,
            img_size=img_size,
        )
        data_yaml = f"{data_dir}/data.yaml"

    # ── Load model ────────────────────────────────────────────────────
    try:
        from ultralytics import YOLO

        if resume:
            model = YOLO(resume)
            logger.info(f"Resuming from checkpoint: {resume}")
        else:
            model = YOLO(f"{model_size}.pt" if pretrained else f"{model_size}.yaml")
            logger.info(f"Loaded {model_size} ({'pretrained' if pretrained else 'from scratch'})")
    except ImportError:
        logger.error(
            "ultralytics package not installed. "
            "Install with: pip install ultralytics"
        )
        logger.info("Running in config-only mode (no actual training).")
        _print_training_config(config, data_yaml)
        return None

    # ── Training configuration ────────────────────────────────────────
    train_args = {
        "data": data_yaml,
        "epochs": epochs,
        "batch": batch_size,
        "imgsz": img_size,
        "device": device if device else None,
        "patience": config.patience,
        "optimizer": config.optimizer,
        "lr0": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_epochs": config.warmup_epochs,
        "amp": config.amp,
        # Thermal-specific: disable color augmentations
        "hsv_h": config.hsv_h,
        "hsv_s": config.hsv_s,
        "hsv_v": config.hsv_v,
        "degrees": config.degrees,
        "translate": config.translate,
        "scale": config.scale,
        "shear": config.shear,
        "flipud": config.flipud,
        "fliplr": config.fliplr,
        "mosaic": config.mosaic,
        "mixup": config.mixup,
        # Output
        "project": "runs/detector",
        "name": f"thermal_{model_size}",
        "exist_ok": True,
        "save": True,
        "save_period": 10,
        "plots": True,
        "verbose": True,
    }

    # W&B integration
    if wandb_enabled:
        try:
            import wandb
            wandb.init(project=config.wandb_project, config=vars(config))
        except ImportError:
            logger.warning("wandb not installed, skipping experiment tracking")

    # ── Train ─────────────────────────────────────────────────────────
    logger.info("Starting training...")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Image size: {img_size}")
    logger.info(f"  Classes: {len(COMPONENT_CLASSES)}")
    logger.info(f"  Data: {data_yaml}")

    results = model.train(**train_args)

    # ── Evaluate ──────────────────────────────────────────────────────
    logger.info("Running validation...")
    metrics = model.val()
    logger.info(f"mAP@0.5: {metrics.box.map50:.4f}")
    logger.info(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

    # ── Export to ONNX ────────────────────────────────────────────────
    if config.export_onnx:
        logger.info("Exporting to ONNX...")
        onnx_path = model.export(format="onnx", imgsz=img_size, simplify=True)
        logger.info(f"ONNX model saved to: {onnx_path}")

        # Also save to our weights directory
        weights_dir = Path(config.weights_dir)
        weights_dir.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(onnx_path, weights_dir / "best.onnx")

    return results


def _print_training_config(config, data_yaml):
    """Print training config when ultralytics is not installed."""
    print("=" * 60)
    print("  DETECTOR TRAINING CONFIG (dry run)")
    print("=" * 60)
    print(f"  Model:      {config.model_name}")
    print(f"  Epochs:     {config.epochs}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Image size: {config.input_size}")
    print(f"  Classes:    {config.num_classes}")
    print(f"  Data YAML:  {data_yaml}")
    print(f"  LR:         {config.learning_rate}")
    print(f"  Optimizer:  {config.optimizer}")
    print(f"  AMP:        {config.amp}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv10 thermal detector")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--model", type=str, default="yolov10n")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        model_size=args.model,
        data_yaml=args.data,
        device=args.device,
        wandb_enabled=args.wandb,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
