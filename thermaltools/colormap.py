"""
thermaltools.colormap
=====================
False-color palette mapping for thermal images.

Industrial thermal cameras use false-color palettes to make temperature
differences visually apparent to human operators. This module reproduces
FLIR-standard palettes and adds utility functions for scale bars and overlays.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Palette definitions (all in RGB, 256 entries)
# ---------------------------------------------------------------------------

class ThermalPalette(str, Enum):
    IRONBOW = "ironbow"        # FLIR default — blue→purple→red→yellow
    RAINBOW = "rainbow"        # Full spectrum
    WHITE_HOT = "white_hot"    # Grayscale, hot=white (surveillance standard)
    BLACK_HOT = "black_hot"    # Grayscale, hot=black (high contrast variant)
    LAVA = "lava"              # Black→red→orange→yellow (fire detection)
    ARCTIC = "arctic"          # White→blue→black (cool-object emphasis)


def _build_ironbow_lut() -> np.ndarray:
    """Classic FLIR Ironbow: blue-purple-red-yellow-white gradient."""
    # Control points: (index, R, G, B)
    points = [
        (0,   0,   0,   0),
        (32,  24,  0,   96),
        (64,  128, 0,   128),
        (96,  200, 0,   60),
        (128, 220, 30,  0),
        (160, 240, 100, 0),
        (192, 255, 180, 0),
        (224, 255, 230, 100),
        (255, 255, 255, 255),
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        idx0, idx1 = p0[0], p1[0]
        for c in range(3):
            lut[idx0:idx1+1, c] = np.linspace(p0[c+1], p1[c+1], idx1 - idx0 + 1, dtype=np.uint8)
    return lut


def _build_lava_lut() -> np.ndarray:
    """Black → deep red → orange → bright yellow (fire/industrial anomaly)."""
    points = [
        (0,   0,   0,   0),
        (80,  100, 0,   0),
        (140, 200, 40,  0),
        (200, 240, 150, 0),
        (255, 255, 255, 100),
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        idx0, idx1 = p0[0], p1[0]
        for c in range(3):
            lut[idx0:idx1+1, c] = np.linspace(p0[c+1], p1[c+1], idx1 - idx0 + 1, dtype=np.uint8)
    return lut


def _build_arctic_lut() -> np.ndarray:
    """White → cyan → blue → black (emphasizes cold objects)."""
    points = [
        (0,   0,   0,   0),
        (64,  0,   0,   80),
        (128, 20,  100, 180),
        (192, 100, 200, 230),
        (255, 255, 255, 255),
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        idx0, idx1 = p0[0], p1[0]
        for c in range(3):
            lut[idx0:idx1+1, c] = np.linspace(p0[c+1], p1[c+1], idx1 - idx0 + 1, dtype=np.uint8)
    return lut


# Pre-build all LUTs at import time
_LUTS: dict[str, np.ndarray] = {
    ThermalPalette.IRONBOW: _build_ironbow_lut(),
    ThermalPalette.RAINBOW: None,       # OpenCV's COLORMAP_RAINBOW
    ThermalPalette.WHITE_HOT: None,     # Linear grayscale
    ThermalPalette.BLACK_HOT: None,     # Inverted grayscale
    ThermalPalette.LAVA: _build_lava_lut(),
    ThermalPalette.ARCTIC: _build_arctic_lut(),
}


# ---------------------------------------------------------------------------
# Core colormap application
# ---------------------------------------------------------------------------

def apply_colormap(
    temp_map: np.ndarray,
    palette: ThermalPalette | str = ThermalPalette.IRONBOW,
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    clip_percentile: float = 1.0,
) -> np.ndarray:
    """
    Apply a false-color thermal palette to a temperature map.

    Parameters
    ----------
    temp_map : np.ndarray (float32, shape HxW)
        Temperature values in °C (or K — doesn't matter for visualization).
    palette : ThermalPalette or str
        Which color palette to apply.
    t_min : float, optional
        Minimum temperature for color scale. Defaults to image min.
    t_max : float, optional
        Maximum temperature for color scale. Defaults to image max.
    clip_percentile : float
        When t_min/t_max not provided, clip at this percentile to avoid
        outlier pixels dominating the entire color scale.

    Returns
    -------
    np.ndarray (uint8, shape HxWx3, BGR)
        False-color thermal image in BGR format (OpenCV/cv2 standard).
    """
    palette = ThermalPalette(palette) if isinstance(palette, str) else palette

    # Determine temperature range for normalization
    if t_min is None:
        t_min = float(np.percentile(temp_map, clip_percentile))
    if t_max is None:
        t_max = float(np.percentile(temp_map, 100 - clip_percentile))

    # Normalize to uint8 [0, 255]
    norm = np.clip((temp_map - t_min) / max(t_max - t_min, 1e-8), 0.0, 1.0)
    u8 = (norm * 255).astype(np.uint8)

    if palette == ThermalPalette.WHITE_HOT:
        bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    elif palette == ThermalPalette.BLACK_HOT:
        bgr = cv2.cvtColor(255 - u8, cv2.COLOR_GRAY2BGR)

    elif palette == ThermalPalette.RAINBOW:
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_RAINBOW)

    else:
        lut = _LUTS[palette]
        rgb = lut[u8]           # shape HxWx3 (RGB)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    return bgr


def apply_colormap_rgb(
    temp_map: np.ndarray,
    palette: ThermalPalette | str = ThermalPalette.IRONBOW,
    **kwargs,
) -> np.ndarray:
    """Same as apply_colormap but returns RGB instead of BGR."""
    bgr = apply_colormap(temp_map, palette, **kwargs)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Scale bar / legend
# ---------------------------------------------------------------------------

def generate_scale_bar(
    t_min: float,
    t_max: float,
    palette: ThermalPalette | str = ThermalPalette.IRONBOW,
    height: int = 40,
    width: int = 300,
    unit: str = "°C",
) -> np.ndarray:
    """
    Generate a horizontal color scale bar with temperature labels.

    Parameters
    ----------
    t_min, t_max : float
        Temperature range displayed on the scale.
    palette : ThermalPalette
        Must match the palette used in apply_colormap().
    height : int
        Bar height in pixels (includes label space).
    width : int
        Bar width in pixels.
    unit : str
        Temperature unit label ("°C", "K", "°F").

    Returns
    -------
    np.ndarray (uint8, shape height x width x 3, BGR)
        Scale bar image, ready to concatenate with a thermal image.
    """
    gradient = np.linspace(t_min, t_max, width, dtype=np.float32).reshape(1, -1)
    bar_strip = apply_colormap(gradient, palette, t_min=t_min, t_max=t_max)
    bar_strip = cv2.resize(bar_strip, (width, height // 2))

    # Create white background for text area
    scale_bar = np.ones((height, width, 3), dtype=np.uint8) * 255
    scale_bar[:height//2, :] = bar_strip

    # Draw temperature labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.35
    color = (50, 50, 50)
    thickness = 1

    n_labels = 5
    for i in range(n_labels):
        t = t_min + (t_max - t_min) * i / (n_labels - 1)
        x = int(width * i / (n_labels - 1))
        label = f"{t:.1f}{unit}"
        (tw, _), _ = cv2.getTextSize(label, font, font_scale, thickness)
        x_pos = max(0, min(x - tw // 2, width - tw))
        cv2.putText(scale_bar, label, (x_pos, height - 4), font, font_scale, color, thickness)

    return scale_bar


# ---------------------------------------------------------------------------
# Overlay utilities
# ---------------------------------------------------------------------------

def overlay_thermal(
    rgb_image: np.ndarray,
    temp_map: np.ndarray,
    palette: ThermalPalette | str = ThermalPalette.IRONBOW,
    alpha: float = 0.6,
    mask: Optional[np.ndarray] = None,
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
) -> np.ndarray:
    """
    Blend a thermal heatmap over an RGB reference image.

    Useful for overlaying thermal anomaly highlights on a visual camera
    reference frame (e.g., from a dual-sensor camera like FLIR Duo).

    Parameters
    ----------
    rgb_image : np.ndarray (uint8, shape HxWx3, RGB)
        Reference visible-light image.
    temp_map : np.ndarray (float32, shape HxW)
        Temperature map (must match rgb_image spatial dimensions after resize).
    palette : ThermalPalette
        False-color palette for thermal overlay.
    alpha : float
        Blend weight for thermal layer (0=invisible, 1=fully thermal).
    mask : np.ndarray (bool, shape HxW), optional
        If provided, only blend thermal in masked (True) regions.
        Useful for showing only anomaly hot spots.
    t_min, t_max : float, optional
        Temperature range for colormap scaling.

    Returns
    -------
    np.ndarray (uint8, shape HxWx3, RGB)
        Blended image.
    """
    H, W = rgb_image.shape[:2]

    # Resize thermal to match RGB if needed
    if temp_map.shape[:2] != (H, W):
        temp_resized = cv2.resize(temp_map, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        temp_resized = temp_map

    thermal_bgr = apply_colormap(temp_resized, palette, t_min=t_min, t_max=t_max)
    thermal_rgb = cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2RGB)

    base = rgb_image.astype(np.float32)
    overlay = thermal_rgb.astype(np.float32)

    if mask is not None:
        mask_3ch = np.stack([mask, mask, mask], axis=-1).astype(np.float32)
        blended = base * (1 - mask_3ch * alpha) + overlay * (mask_3ch * alpha)
    else:
        blended = base * (1 - alpha) + overlay * alpha

    return blended.clip(0, 255).astype(np.uint8)
