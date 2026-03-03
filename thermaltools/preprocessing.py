"""
thermaltools.preprocessing
==========================
Thermal-specific image preprocessing: denoising, normalization, CLAHE,
and data augmentation tailored for IR sensor characteristics.

Key differences from RGB preprocessing:
  - Thermal noise is correlated (fixed-pattern noise + temporal noise)
  - CLAHE parameters must be tuned for single-channel float data
  - Augmentations must preserve physical plausibility (temperatures)
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Denoising
# ---------------------------------------------------------------------------

def denoise_thermal(
    temp_map: np.ndarray,
    method: str = "nlm",
    h: float = 0.8,
    template_window: int = 7,
    search_window: int = 21,
) -> np.ndarray:
    """
    Denoise a thermal temperature map.

    Thermal cameras have two dominant noise sources:
      1. Temporal noise (NETD): random frame-to-frame variation (~0.05°C)
      2. Fixed-pattern noise (FPN): column/row striping artifacts

    Parameters
    ----------
    temp_map : np.ndarray (float32, shape HxW)
        Temperature values in °C.
    method : str
        'nlm'      — Non-Local Means (best quality, slower)
        'bilateral'— Bilateral filter (fast, edge-preserving)
        'gaussian' — Gaussian blur (fastest, smoothest)
    h : float
        Denoising strength for NLM (higher = more aggressive smoothing).
    template_window : int
        NLM template patch size (pixels).
    search_window : int
        NLM search window size (pixels).

    Returns
    -------
    np.ndarray (float32)
        Denoised temperature map.
    """
    # Work in normalized uint8 space (cv2 denoising is CV_8U only)
    t_min, t_max = temp_map.min(), temp_map.max()
    t_range = t_max - t_min if t_max > t_min else 1.0

    # Normalize to uint8 [0, 255] — cv2.fastNlMeansDenoising only supports CV_8U
    norm_u8 = ((temp_map - t_min) / t_range * 255).astype(np.uint8)

    if method == "nlm":
        denoised_u8 = cv2.fastNlMeansDenoising(
            norm_u8, None,
            h=float(h * 3.0),
            templateWindowSize=template_window,
            searchWindowSize=search_window,
        )
    elif method == "bilateral":
        denoised_u8 = cv2.bilateralFilter(norm_u8, d=9, sigmaColor=75, sigmaSpace=75)
    elif method == "gaussian":
        denoised_u8 = cv2.GaussianBlur(norm_u8, (5, 5), sigmaX=1.0)
    else:
        raise ValueError(f"Unknown denoising method: {method}. Use 'nlm', 'bilateral', or 'gaussian'.")

    # Denormalize back to temperature space
    denoised = denoised_u8.astype(np.float32) / 255.0 * t_range + t_min
    return denoised


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize(
    temp_map: np.ndarray,
    method: str = "minmax",
    clip_percentile: float = 2.0,
) -> np.ndarray:
    """
    Normalize a temperature map to [0, 1] range.

    Parameters
    ----------
    temp_map : np.ndarray (float32)
        Temperature map in °C.
    method : str
        'minmax'     — Stretch min to 0, max to 1 (sensitive to outliers)
        'percentile' — Use clip_percentile % and (100-clip_percentile)% as limits
                       (robust to hot/cold outlier pixels)
        'zscore'     — Standardize to zero mean, unit variance
    clip_percentile : float
        Percentile to clip at (only used for 'percentile' method).
        E.g., 2.0 clips the bottom 2% and top 2% of values.

    Returns
    -------
    np.ndarray (float32)
        Normalized values in [0, 1] (or z-scored for 'zscore' method).
    """
    t = temp_map.astype(np.float32)

    if method == "minmax":
        t_min, t_max = t.min(), t.max()
        return (t - t_min) / max(t_max - t_min, 1e-8)

    elif method == "percentile":
        p_low = np.percentile(t, clip_percentile)
        p_high = np.percentile(t, 100 - clip_percentile)
        return np.clip((t - p_low) / max(p_high - p_low, 1e-8), 0.0, 1.0)

    elif method == "zscore":
        mean, std = t.mean(), t.std()
        return (t - mean) / max(std, 1e-8)

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def apply_clahe(
    temp_map: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to enhance
    local contrast in thermal images.

    Particularly useful for scenes where equipment components span a wide
    temperature range — CLAHE reveals detail in both hot and cool regions.

    Parameters
    ----------
    temp_map : np.ndarray (float32, shape HxW)
        Temperature map (values in any range; internally normalized to uint8).
    clip_limit : float
        Contrast enhancement limit. Higher = more aggressive enhancement.
        Recommended: 1.5–3.0 for thermal.
    tile_grid_size : tuple (int, int)
        Number of grid tiles in (width, height). Smaller = more local adaptation.

    Returns
    -------
    np.ndarray (float32, shape HxW)
        CLAHE-enhanced image normalized to [0, 1].
    """
    # Normalize to uint8 for CLAHE
    norm = normalize(temp_map, method="percentile", clip_percentile=1.0)
    u8 = (norm * 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_u8 = clahe.apply(u8)

    return (enhanced_u8.astype(np.float32) / 255.0)


# ---------------------------------------------------------------------------
# Thermal-specific augmentations
# ---------------------------------------------------------------------------

def augment_thermal(
    temp_map: np.ndarray,
    annotations: Optional[list] = None,
    seed: Optional[int] = None,
    temperature_jitter: bool = True,
    emissivity_variation: bool = True,
    thermal_bloom: bool = True,
    lens_occlusion: bool = True,
    flip_horizontal: bool = True,
    random_crop: bool = False,
    crop_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, Optional[list]]:
    """
    Apply thermal-specific augmentations for training data expansion.

    Each augmentation is randomly applied with ~50% probability.

    Augmentations
    -------------
    temperature_jitter:
        Adds uniform noise ±2°C to simulate sensor tolerance (NETD).
    emissivity_variation:
        Randomly scales temperature values in sub-regions to simulate
        different emissivity surface conditions being encountered.
    thermal_bloom:
        Adds a Gaussian spread around hot spots, simulating thermal
        conduction and the 'bloom' artifact of IR optics near bright sources.
    lens_occlusion:
        Randomly blacks out elliptical regions simulating dust/dirt on IR lens.
    flip_horizontal:
        Standard horizontal flip (safe — no temperature semantics change).
    random_crop:
        Crops a subregion (useful for large images, e.g., drone footage).

    Parameters
    ----------
    temp_map : np.ndarray (float32, shape HxW)
        Input temperature map in °C.
    annotations : list of dict, optional
        Bounding box annotations to transform alongside the image.
    seed : int, optional
        Random seed for reproducibility.
    ... (bool flags for each augmentation)

    Returns
    -------
    augmented : np.ndarray (float32)
        Augmented temperature map.
    annotations : list or None
        Transformed annotations (if provided).
    """
    rng = np.random.default_rng(seed)
    result = temp_map.copy().astype(np.float32)
    H, W = result.shape[:2]

    # 1. Temperature jitter (sensor noise simulation)
    if temperature_jitter and rng.random() > 0.5:
        sigma = rng.uniform(0.1, 2.0)
        result += rng.uniform(-sigma, sigma, result.shape).astype(np.float32)

    # 2. Emissivity variation (surface condition changes)
    if emissivity_variation and rng.random() > 0.5:
        num_patches = int(rng.integers(1, 4))
        for _ in range(num_patches):
            x1 = int(rng.integers(0, W - 50))
            y1 = int(rng.integers(0, H - 50))
            pw = int(rng.integers(30, min(150, W - x1)))
            ph = int(rng.integers(30, min(100, H - y1)))
            scale = rng.uniform(0.85, 1.15)  # ±15% emissivity shift
            result[y1:y1+ph, x1:x1+pw] *= scale

    # 3. Thermal bloom (hot-spot spreading)
    if thermal_bloom and rng.random() > 0.5:
        # Find hottest region and add Gaussian spread
        flat_idx = np.argmax(result)
        hy, hx = np.unravel_index(flat_idx, result.shape)
        sigma = rng.uniform(5, 20)
        amplitude = rng.uniform(0.5, 3.0)
        ys = np.arange(H)
        xs = np.arange(W)
        xx, yy = np.meshgrid(xs, ys)
        bloom = amplitude * np.exp(-((xx - hx)**2 + (yy - hy)**2) / (2 * sigma**2))
        result += bloom.astype(np.float32)

    # 4. Lens occlusion (dust/dirt patches)
    if lens_occlusion and rng.random() > 0.7:
        num_spots = int(rng.integers(1, 4))
        for _ in range(num_spots):
            cx = int(rng.integers(20, W - 20))
            cy = int(rng.integers(20, H - 20))
            rx = int(rng.integers(5, 25))
            ry = int(rng.integers(5, 20))
            angle = int(rng.integers(0, 180))
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.ellipse(mask, (cx, cy), (rx, ry), angle, 0, 360, 1, -1)
            # Set occluded region to ambient-ish temperature
            ambient = float(np.percentile(result, 10))
            result[mask == 1] = ambient

    # 5. Horizontal flip
    if flip_horizontal and rng.random() > 0.5:
        result = np.fliplr(result)
        if annotations:
            flipped_anns = []
            for ann in annotations:
                x1, y1, x2, y2 = ann["bbox"]
                new_ann = dict(ann)
                new_ann["bbox"] = [W - x2, y1, W - x1, y2]
                flipped_anns.append(new_ann)
            annotations = flipped_anns

    # 6. Random crop
    if random_crop and crop_size is not None:
        ch, cw = crop_size
        if H > ch and W > cw:
            start_y = int(rng.integers(0, H - ch))
            start_x = int(rng.integers(0, W - cw))
            result = result[start_y:start_y+ch, start_x:start_x+cw]
            if annotations:
                cropped_anns = []
                for ann in annotations:
                    x1, y1, x2, y2 = ann["bbox"]
                    nx1 = max(0, x1 - start_x)
                    ny1 = max(0, y1 - start_y)
                    nx2 = min(cw, x2 - start_x)
                    ny2 = min(ch, y2 - start_y)
                    if nx2 > nx1 and ny2 > ny1:
                        new_ann = dict(ann)
                        new_ann["bbox"] = [nx1, ny1, nx2, ny2]
                        cropped_anns.append(new_ann)
                annotations = cropped_anns

    return result, annotations
