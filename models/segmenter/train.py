"""
models.segmenter.train
======================
Training loop for the ThermalUNet anomaly segmenter.

Features:
  - Mixed precision training (AMP)
  - LR scheduling (cosine annealing + warmup)
  - Early stopping with patience
  - Best model checkpointing
  - Temperature-weighted loss
  - Real-time metrics (IoU, Dice, pixel accuracy)
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.segmenter.model import ThermalUNet, build_model
from models.segmenter.loss import CombinedSegmentationLoss, compute_iou, compute_dice
from models.segmenter.dataset import ThermalSegmentationDataset

logger = logging.getLogger(__name__)


def train(
    epochs: int = 100,
    batch_size: int = 8,
    img_size: int = 256,
    learning_rate: float = 1e-3,
    base_filters: int = 64,
    depth: int = 4,
    use_gradient_branch: bool = True,
    data_dir: str = "data/segmenter",
    output_dir: str = "models/segmenter/weights",
    device: str = "",
    patience: int = 15,
    num_workers: int = 0,
):
    """
    Train the thermal anomaly segmentation model.

    Parameters
    ----------
    epochs : int
        Maximum number of training epochs.
    batch_size : int
        Training batch size.
    img_size : int
        Input image size (square).
    learning_rate : float
        Initial learning rate.
    base_filters : int
        Base number of filters in U-Net encoder.
    depth : int
        Number of encoder/decoder levels.
    use_gradient_branch : bool
        Enable dual-branch encoder.
    data_dir : str
        Path to dataset directory.
    output_dir : str
        Path to save model checkpoints.
    device : str
        Device: 'cuda', 'cpu', or '' for auto-detect.
    patience : int
        Early stopping patience.
    num_workers : int
        DataLoader worker processes.
    """
    # ── Device setup ──────────────────────────────────────────────────
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    logger.info(f"Training on: {device}")

    # ── Build model ───────────────────────────────────────────────────
    model = build_model(
        in_channels=1,
        base_filters=base_filters,
        depth=depth,
        use_gradient_branch=use_gradient_branch,
    )
    model = model.to(device)

    # ── Datasets & Loaders ────────────────────────────────────────────
    train_ds = ThermalSegmentationDataset(
        data_dir=data_dir, split="train", img_size=img_size, augment=True,
    )
    val_ds = ThermalSegmentationDataset(
        data_dir=data_dir, split="val", img_size=img_size, augment=False,
        max_synthetic=100,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )

    logger.info(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    # ── Loss, optimizer, scheduler ────────────────────────────────────
    criterion = CombinedSegmentationLoss(
        bce_weight=0.3, dice_weight=0.5, focal_weight=0.2,
        temp_weight_power=2.0,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6,
    )

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # ── Training loop ─────────────────────────────────────────────────
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    best_val_dice = 0.0
    no_improve_count = 0
    history = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # ── Train epoch ───────────────────────────────────────────────
        model.train()
        train_losses = []

        for batch_idx, (images, masks, temp_maps) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)
            temp_maps = temp_maps.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = model(images)
                loss_dict = criterion(preds, masks, temp_maps)
                loss = loss_dict["total"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(loss.item())

        scheduler.step()

        # ── Validation ────────────────────────────────────────────────
        model.eval()
        val_losses = []
        val_ious = []
        val_dices = []

        with torch.no_grad():
            for images, masks, temp_maps in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                temp_maps = temp_maps.to(device)

                preds = model(images)
                loss_dict = criterion(preds, masks, temp_maps)
                val_losses.append(loss_dict["total"].item())
                val_ious.append(compute_iou(preds, masks))
                val_dices.append(compute_dice(preds, masks))

        # ── Metrics ───────────────────────────────────────────────────
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        val_iou = np.mean(val_ious)
        val_dice = np.mean(val_dices)
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_iou"].append(val_iou)
        history["val_dice"].append(val_dice)

        logger.info(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
            f"IoU: {val_iou:.4f} | Dice: {val_dice:.4f} | "
            f"LR: {lr:.2e} | {elapsed:.1f}s"
        )

        # ── Best model checkpoint ─────────────────────────────────────
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            no_improve_count = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_dice": val_dice,
                "val_iou": val_iou,
            }, output_path / "best.pt")
            logger.info(f"  ✓ New best model saved (Dice: {val_dice:.4f})")
        else:
            no_improve_count += 1

        # Periodic checkpoint
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
            }, output_path / f"checkpoint_epoch_{epoch}.pt")

        # ── Early stopping ────────────────────────────────────────────
        if no_improve_count >= patience:
            logger.info(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    logger.info(f"Training complete. Best Dice: {best_val_dice:.4f}")
    return history


def main():
    parser = argparse.ArgumentParser(description="Train thermal anomaly segmenter")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data", type=str, default="data/segmenter")
    parser.add_argument("--output", type=str, default="models/segmenter/weights")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        learning_rate=args.lr,
        data_dir=args.data,
        output_dir=args.output,
        device=args.device,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
