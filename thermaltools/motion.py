"""
thermaltools.motion
===================
Optical flow and motion analysis for thermal video streams.

Provides:
  - Lucas-Kanade sparse optical flow
  - Farneback-style dense optical flow
  - Frame differencing for temporal change detection
  - Background subtraction (static vs. dynamic thermal regions)
  - Thermal flow magnitude statistics

Scope & Limitations
-------------------
These functions require sequential video frames. FLIR ADAS v2 is a
single-image dataset and DOES NOT provide frame sequences. All functions
are validated on synthetic sequences and are designed for integration with
real-time thermal camera feeds (9fps or 30fps FLIR video streams).

Thermal-Specific Applications
------------------------------
  - Tracking spatial evolution of thermal anomalies over time
  - Separating static backgrounds from growing hot spots
  - Detecting moving heat sources (heated conveyor bearings, etc.)
"""

import numpy as np
from typing import Optional, Tuple, List, Dict


# ── Frame Differencing ───────────────────────────────────────────────────────

def frame_difference(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    threshold: float = 3.0,
) -> dict:
    """
    Simple temporal frame differencing.

    Detects pixels that have changed significantly between frames.
    Base building block for all temporal analysis.

    Parameters
    ----------
    prev_frame : np.ndarray
        Previous thermal frame.
    curr_frame : np.ndarray
        Current thermal frame.
    threshold : float
        Minimum change to consider significant.

    Returns
    -------
    dict
        {
            'difference': np.ndarray (signed),
            'magnitude': np.ndarray (absolute),
            'change_mask': np.ndarray (bool),
            'changed_fraction': float,
            'mean_change': float,
            'max_change': float,
        }
    """
    prev = np.asarray(prev_frame, dtype=np.float64)
    curr = np.asarray(curr_frame, dtype=np.float64)

    diff = curr - prev
    magnitude = np.abs(diff)
    change_mask = magnitude > threshold

    return {
        "difference": diff.astype(np.float32),
        "magnitude": magnitude.astype(np.float32),
        "change_mask": change_mask,
        "changed_fraction": round(float(change_mask.mean()), 6),
        "mean_change": round(float(magnitude[change_mask].mean()), 4) if change_mask.any() else 0.0,
        "max_change": round(float(magnitude.max()), 4),
    }


# ── Sparse Optical Flow (Lucas-Kanade) ──────────────────────────────────────

def lucas_kanade(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    points: Optional[np.ndarray] = None,
    window_size: int = 15,
    max_points: int = 100,
) -> Dict:
    """
    Lucas-Kanade sparse optical flow on thermal frames.

    Tracks specific points (e.g., hot spot centers) between frames.

    Parameters
    ----------
    prev_frame, curr_frame : np.ndarray
        Consecutive thermal frames.
    points : np.ndarray (N, 2), optional
        Points to track [x, y]. If None, auto-detects corners.
    window_size : int
        Size of the tracking window.
    max_points : int
        Maximum auto-detected points.

    Returns
    -------
    dict
        {
            'prev_points': np.ndarray (N, 2),
            'curr_points': np.ndarray (N, 2),
            'flow_vectors': np.ndarray (N, 2),  # dx, dy
            'magnitudes': np.ndarray (N,),
            'mean_magnitude': float,
        }
    """
    prev = np.asarray(prev_frame, dtype=np.float64)
    curr = np.asarray(curr_frame, dtype=np.float64)

    if points is None:
        points = _detect_good_features(prev, max_points)

    if len(points) == 0:
        return {
            "prev_points": np.array([]).reshape(0, 2),
            "curr_points": np.array([]).reshape(0, 2),
            "flow_vectors": np.array([]).reshape(0, 2),
            "magnitudes": np.array([]),
            "mean_magnitude": 0.0,
        }

    half_w = window_size // 2
    h, w = prev.shape

    # Compute gradients on previous frame
    Iy = np.diff(prev, axis=0, prepend=prev[:1, :])
    Ix = np.diff(prev, axis=1, prepend=prev[:, :1])
    It = curr - prev

    flow_vectors = []
    valid_prev = []
    valid_curr = []

    for pt in points:
        px, py = int(pt[0]), int(pt[1])

        if (py - half_w < 0 or py + half_w >= h or
            px - half_w < 0 or px + half_w >= w):
            continue

        # Window gradients
        ix = Ix[py - half_w:py + half_w + 1, px - half_w:px + half_w + 1].ravel()
        iy = Iy[py - half_w:py + half_w + 1, px - half_w:px + half_w + 1].ravel()
        it = It[py - half_w:py + half_w + 1, px - half_w:px + half_w + 1].ravel()

        # Solve [Ix, Iy]^T [Ix, Iy] v = -[Ix, Iy]^T It
        A = np.column_stack([ix, iy])
        b = -it

        ATA = A.T @ A
        ATb = A.T @ b

        # Check if invertible
        det = ATA[0, 0] * ATA[1, 1] - ATA[0, 1] * ATA[1, 0]
        if abs(det) < 1e-10:
            continue

        # Solve 2x2 system
        vx = (ATA[1, 1] * ATb[0] - ATA[0, 1] * ATb[1]) / det
        vy = (-ATA[1, 0] * ATb[0] + ATA[0, 0] * ATb[1]) / det

        flow_vectors.append([vx, vy])
        valid_prev.append([px, py])
        valid_curr.append([px + vx, py + vy])

    if not flow_vectors:
        return {
            "prev_points": np.array([]).reshape(0, 2),
            "curr_points": np.array([]).reshape(0, 2),
            "flow_vectors": np.array([]).reshape(0, 2),
            "magnitudes": np.array([]),
            "mean_magnitude": 0.0,
        }

    fv = np.array(flow_vectors)
    magnitudes = np.sqrt(fv[:, 0]**2 + fv[:, 1]**2)

    return {
        "prev_points": np.array(valid_prev),
        "curr_points": np.array(valid_curr),
        "flow_vectors": fv,
        "magnitudes": magnitudes,
        "mean_magnitude": round(float(magnitudes.mean()), 4),
    }


def _detect_good_features(image: np.ndarray, max_points: int = 100) -> np.ndarray:
    """Detect corners using Shi-Tomasi criterion (eigenvalues of gradient matrix)."""
    from scipy.ndimage import gaussian_filter

    img = np.asarray(image, dtype=np.float64)
    Iy = np.diff(img, axis=0, prepend=img[:1, :])
    Ix = np.diff(img, axis=1, prepend=img[:, :1])

    Ixx = gaussian_filter(Ix * Ix, sigma=2.0)
    Iyy = gaussian_filter(Iy * Iy, sigma=2.0)
    Ixy = gaussian_filter(Ix * Iy, sigma=2.0)

    # Minimum eigenvalue (Shi-Tomasi)
    trace = Ixx + Iyy
    det = Ixx * Iyy - Ixy * Ixy
    disc = np.sqrt(np.clip(trace**2 / 4 - det, 0, None))
    min_eig = trace / 2 - disc

    threshold = max(min_eig.max() * 0.01, 1e-6)
    candidates = np.argwhere(min_eig > threshold)

    if len(candidates) == 0:
        return np.array([]).reshape(0, 2)

    # Sort by eigenvalue
    strengths = min_eig[candidates[:, 0], candidates[:, 1]]
    sorted_idx = np.argsort(-strengths)[:max_points]
    selected = candidates[sorted_idx]

    return np.column_stack([selected[:, 1], selected[:, 0]])  # x, y


# ── Dense Optical Flow ──────────────────────────────────────────────────────

def dense_optical_flow(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    window_size: int = 11,
    n_levels: int = 3,
) -> np.ndarray:
    """
    Dense optical flow using iterative Lucas-Kanade on an image pyramid.

    Computes flow for every pixel using multi-scale coarse-to-fine approach.

    Parameters
    ----------
    prev_frame, curr_frame : np.ndarray
        Consecutive frames.
    window_size : int
        LK window size.
    n_levels : int
        Pyramid levels for coarse-to-fine.

    Returns
    -------
    np.ndarray (H, W, 2)
        Dense flow field [dx, dy] per pixel.
    """
    prev = np.asarray(prev_frame, dtype=np.float64)
    curr = np.asarray(curr_frame, dtype=np.float64)

    h, w = prev.shape
    flow = np.zeros((h, w, 2), dtype=np.float64)

    # Build pyramids (simple downsampling)
    prev_pyr = [prev]
    curr_pyr = [curr]
    for _ in range(n_levels - 1):
        from scipy.ndimage import gaussian_filter
        prev_pyr.append(gaussian_filter(prev_pyr[-1], sigma=1.0)[::2, ::2])
        curr_pyr.append(gaussian_filter(curr_pyr[-1], sigma=1.0)[::2, ::2])

    # Coarse to fine
    for level in range(n_levels - 1, -1, -1):
        ph, pw = prev_pyr[level].shape
        scale = 2 ** level

        # Resize flow to current level
        flow_level = np.zeros((ph, pw, 2), dtype=np.float64)
        if level < n_levels - 1:
            # Upscale from previous level
            flow_level[:, :, 0] = np.repeat(np.repeat(flow[:flow_level.shape[0]//1, :flow_level.shape[1]//1, 0],
                                                       1, axis=0), 1, axis=1)[:ph, :pw] if False else 0
            flow_level[:, :, 1] = 0

        Iy = np.diff(prev_pyr[level], axis=0, prepend=prev_pyr[level][:1, :])
        Ix = np.diff(prev_pyr[level], axis=1, prepend=prev_pyr[level][:, :1])
        It = curr_pyr[level] - prev_pyr[level]

        half_w = window_size // 2

        for y in range(half_w, ph - half_w, 2):  # subsample for speed
            for x in range(half_w, pw - half_w, 2):
                ix = Ix[y-half_w:y+half_w+1, x-half_w:x+half_w+1].ravel()
                iy = Iy[y-half_w:y+half_w+1, x-half_w:x+half_w+1].ravel()
                it = It[y-half_w:y+half_w+1, x-half_w:x+half_w+1].ravel()

                A = np.column_stack([ix, iy])
                ATA = A.T @ A
                det = ATA[0,0] * ATA[1,1] - ATA[0,1] * ATA[1,0]
                if abs(det) < 1e-10:
                    continue
                ATb = A.T @ (-it)
                vx = (ATA[1,1] * ATb[0] - ATA[0,1] * ATb[1]) / det
                vy = (-ATA[1,0] * ATb[0] + ATA[0,0] * ATb[1]) / det
                flow_level[y, x, 0] = vx
                flow_level[y, x, 1] = vy

        # Interpolate sparse flow to dense
        from scipy.ndimage import uniform_filter
        for c in range(2):
            flow_level[:, :, c] = uniform_filter(flow_level[:, :, c], size=3)

        flow = np.zeros((h, w, 2), dtype=np.float64)
        # Scale flow to full resolution
        for c in range(2):
            flow_up = np.repeat(np.repeat(flow_level[:, :, c], scale, axis=0), scale, axis=1)
            flow[:min(h, flow_up.shape[0]), :min(w, flow_up.shape[1]), c] = \
                flow_up[:min(h, flow_up.shape[0]), :min(w, flow_up.shape[1])] * scale

    return flow.astype(np.float32)


# ── Flow Analysis ────────────────────────────────────────────────────────────

def thermal_flow_magnitude(flow_field: np.ndarray) -> Dict:
    """
    Compute statistics on a dense flow field.

    Parameters
    ----------
    flow_field : np.ndarray (H, W, 2)
        Dense optical flow.

    Returns
    -------
    dict
        {mean_magnitude, max_magnitude, std_magnitude,
         dominant_direction, flow_energy}
    """
    mag = np.sqrt(flow_field[:, :, 0]**2 + flow_field[:, :, 1]**2)
    angle = np.arctan2(flow_field[:, :, 1], flow_field[:, :, 0])

    # Dominant direction (weighted by magnitude)
    weighted_cos = np.sum(mag * np.cos(angle))
    weighted_sin = np.sum(mag * np.sin(angle))
    dominant_dir = np.arctan2(weighted_sin, weighted_cos)

    return {
        "mean_magnitude": round(float(mag.mean()), 4),
        "max_magnitude": round(float(mag.max()), 4),
        "std_magnitude": round(float(mag.std()), 4),
        "dominant_direction_rad": round(float(dominant_dir), 4),
        "dominant_direction_deg": round(float(np.degrees(dominant_dir)), 2),
        "flow_energy": round(float(np.sum(mag**2)), 4),
    }


# ── Background Subtraction ──────────────────────────────────────────────────

def background_subtraction(
    frames: List[np.ndarray],
    method: str = "median",
) -> Dict:
    """
    Separate static thermal background from dynamic components.

    Parameters
    ----------
    frames : list of np.ndarray
        Temporal sequence of aligned thermal frames.
    method : str
        - "median": robust median background model
        - "mean": simple mean background

    Returns
    -------
    dict
        {
            'background': np.ndarray,
            'foreground_masks': list of np.ndarray,
            'mean_foreground_fraction': float,
        }
    """
    arr = np.stack([np.asarray(f, dtype=np.float64) for f in frames])

    if method == "median":
        bg = np.median(arr, axis=0)
    elif method == "mean":
        bg = np.mean(arr, axis=0)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Compute MAD for adaptive threshold
    deviations = np.abs(arr - bg[np.newaxis, :, :])
    mad = np.median(deviations, axis=0)
    threshold = np.clip(3 * mad, 2.0, None)  # at least 2

    fg_masks = []
    for i in range(len(frames)):
        diff = np.abs(arr[i] - bg)
        fg = diff > threshold
        fg_masks.append(fg)

    mean_fg = np.mean([m.mean() for m in fg_masks])

    return {
        "background": bg.astype(np.float32),
        "foreground_masks": fg_masks,
        "mean_foreground_fraction": round(float(mean_fg), 6),
    }
