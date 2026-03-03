"""
models.segmenter.loss
=====================
Custom loss functions for thermal anomaly segmentation.

Key insight: Standard BCE/Dice treats all false negatives equally,
but missing a 200°C hotspot is far worse than missing a 50°C warm spot.
Temperature-weighted losses penalize high-temperature misses more heavily.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TemperatureWeightedDiceLoss(nn.Module):
    """
    Dice loss weighted by temperature — hotter pixels matter more.

    For each pixel, the loss contribution is scaled by the normalized
    temperature at that location. This ensures that the model prioritizes
    detecting the most dangerous (highest temperature) anomalies.

    Parameters
    ----------
    smooth : float
        Smoothing constant to avoid division by zero.
    temp_weight_power : float
        Exponent for temperature weighting. Higher = more emphasis on hot pixels.
        1.0 = linear weighting, 2.0 = quadratic (recommended for safety-critical).
    """

    def __init__(self, smooth: float = 1.0, temp_weight_power: float = 2.0):
        super().__init__()
        self.smooth = smooth
        self.power = temp_weight_power

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        temp_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute temperature-weighted Dice loss.

        Parameters
        ----------
        pred : torch.Tensor (B, 1, H, W)
            Predicted probabilities [0, 1].
        target : torch.Tensor (B, 1, H, W)
            Ground truth binary mask.
        temp_map : torch.Tensor (B, 1, H, W), optional
            Normalized temperature map [0, 1]. If None, uses uniform weighting.
        """
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        if temp_map is not None:
            weights = temp_map.contiguous().view(-1)
            # Normalize and apply power weighting
            weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)
            weights = weights.pow(self.power) + 0.1  # floor to avoid zero weight
        else:
            weights = torch.ones_like(pred)

        intersection = (pred * target * weights).sum()
        union = (pred * weights).sum() + (target * weights).sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in segmentation.

    Most pixels in thermal images are normal (background). Focal loss
    down-weights easy negatives and focuses on hard examples.

    Parameters
    ----------
    alpha : float
        Weighting factor for positive class.
    gamma : float
        Focusing parameter. Higher = more focus on hard examples.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy(pred, target, reduction="none")
        pt = torch.where(target == 1, pred, 1 - pred)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        focal_weight = alpha_t * (1 - pt).pow(self.gamma)
        return (focal_weight * bce).mean()


class CombinedSegmentationLoss(nn.Module):
    """
    Combined loss for thermal segmentation:
        L = w_bce × BCE + w_dice × TempWeightedDice + w_focal × Focal

    Parameters
    ----------
    bce_weight : float
        Weight for binary cross-entropy term.
    dice_weight : float
        Weight for temperature-weighted Dice term.
    focal_weight : float
        Weight for focal loss term.
    temp_weight_power : float
        Exponent for temperature weighting in Dice loss.
    """

    def __init__(
        self,
        bce_weight: float = 0.3,
        dice_weight: float = 0.5,
        focal_weight: float = 0.2,
        temp_weight_power: float = 2.0,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

        self.bce = nn.BCELoss()
        self.dice = TemperatureWeightedDiceLoss(temp_weight_power=temp_weight_power)
        self.focal = FocalLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        temp_map: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute combined loss.

        Returns dict with total loss and individual components for logging.
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target, temp_map)
        focal_loss = self.focal(pred, target)

        total = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
            + self.focal_weight * focal_loss
        )

        return {
            "total": total,
            "bce": bce_loss.item(),
            "dice": dice_loss.item(),
            "focal": focal_loss.item(),
        }


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute Intersection over Union (Jaccard index)."""
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    return (intersection / (union + 1e-8)).item()


def compute_dice(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute Dice coefficient (F1 score for segmentation)."""
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    return (2 * intersection / (pred_bin.sum() + target.sum() + 1e-8)).item()


def compute_pixel_accuracy(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute pixel-wise accuracy."""
    pred_bin = (pred > threshold).float()
    correct = (pred_bin == target).float().sum()
    return (correct / target.numel()).item()
