"""
thermaltools.registration
=========================
Image registration and change detection for thermal temporal comparison.

Uses OpenCV (already installed as a transitive dependency via ultralytics)
for feature detection, matching, and homography estimation. Falls back to
pure-NumPy template matching for rigid translation estimation when OpenCV
features don't produce enough matches (common in low-contrast thermal data).

Audit Round 2 Fix
-----------------
Previous implementation reimplemented Harris, BRIEF, and RANSAC from scratch
in NumPy. This was slower, less numerically stable, and missing edge cases
(degenerate RANSAC configurations, subpixel refinement). Now uses
cv2.goodFeaturesToTrack, cv2.findHomography, cv2.warpPerspective — decades
of engineering behind each.

Provides:
  - Feature extraction (Shi-Tomasi corners via cv2)
  - Feature matching (cv2.BFMatcher)
  - Homography estimation (cv2.findHomography with RANSAC)
  - NCC template matching (cv2.matchTemplate)
  - Change detection (subtract registered → threshold → CCA)
"""

import numpy as np
from typing import Optional, Tuple, Dict

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# ── Feature Extraction ───────────────────────────────────────────────────────

def extract_features(
    image: np.ndarray,
    max_features: int = 500,
) -> Dict:
    """
    Extract features from a thermal image for registration.

    Uses ORB (Oriented FAST and Rotated BRIEF) via OpenCV.

    Parameters
    ----------
    image : np.ndarray
        Grayscale thermal image.
    max_features : int
        Maximum number of features to detect.

    Returns
    -------
    dict
        {'keypoints': list of cv2.KeyPoint, 'descriptors': np.ndarray}

    Raises
    ------
    RuntimeError
        If OpenCV is not available.
    """
    if not _HAS_CV2:
        raise RuntimeError(
            "OpenCV is required for feature-based registration. "
            "Install with: pip install opencv-python"
        )

    img = np.asarray(image, dtype=np.float64)
    img_u8 = ((img - img.min()) / max(img.max() - img.min(), 1e-6) * 255).astype(np.uint8)

    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = orb.detectAndCompute(img_u8, None)

    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)

    return {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "n_features": len(keypoints),
    }


# ── Feature Matching ─────────────────────────────────────────────────────────

def match_features(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_thresh: float = 0.75,
) -> list:
    """
    Match feature descriptors between two images using Lowe's ratio test.

    Parameters
    ----------
    desc1, desc2 : np.ndarray
        Binary descriptor arrays from extract_features().
    ratio_thresh : float
        Lowe's ratio test threshold.

    Returns
    -------
    list of cv2.DMatch
        Good matches after ratio test filtering.
    """
    if not _HAS_CV2:
        raise RuntimeError("OpenCV required for feature matching.")

    if len(desc1) < 2 or len(desc2) < 2:
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(desc1, desc2, k=2)

    good = []
    for m_pair in raw_matches:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio_thresh * n.distance:
                good.append(m)

    return good


# ── Image Registration Pipeline ─────────────────────────────────────────────

def register_images(
    reference: np.ndarray,
    target: np.ndarray,
    method: str = "feature",
) -> Tuple[np.ndarray, Dict]:
    """
    Register target image to reference image.

    Parameters
    ----------
    reference : np.ndarray
        Reference thermal image (the baseline).
    target : np.ndarray
        Target image to align to reference.
    method : str
        "feature" for ORB+homography (handles rotation/scale),
        "template" for NCC template matching (rigid translation only).

    Returns
    -------
    tuple(np.ndarray, dict)
        (aligned_target, metadata)
        metadata includes: homography matrix, number of matches, inlier ratio.
    """
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if method == "template" or not _HAS_CV2:
        # Pure-NumPy NCC template matching (rigid translation only)
        offset, corr = template_match(ref, tgt)
        dy, dx = offset
        h, w = ref.shape[:2]

        aligned = np.zeros_like(ref)
        sy = max(0, dy)
        sx = max(0, dx)
        ey = min(h, h + dy)
        ex = min(w, w + dx)
        tsy = max(0, -dy)
        tsx = max(0, -dx)

        copy_h = ey - sy
        copy_w = ex - sx
        if copy_h > 0 and copy_w > 0:
            aligned[sy:sy+copy_h, sx:sx+copy_w] = tgt[tsy:tsy+copy_h, tsx:tsx+copy_w]

        return aligned, {
            "method": "template_ncc",
            "translation": (dx, dy),
            "correlation": float(corr),
        }

    # Feature-based registration via OpenCV
    feat_ref = extract_features(ref)
    feat_tgt = extract_features(tgt)

    if feat_ref["n_features"] < 4 or feat_tgt["n_features"] < 4:
        import logging
        logging.getLogger(__name__).warning(
            f"Feature-based registration falling back to template matching: "
            f"ref has {feat_ref['n_features']} features, target has {feat_tgt['n_features']} "
            f"(need >=4). Low-contrast thermal images often produce too few ORB features."
        )
        return register_images(reference, target, method="template")

    matches = match_features(feat_ref["descriptors"], feat_tgt["descriptors"])

    if len(matches) < 4:
        import logging
        logging.getLogger(__name__).warning(
            f"Only {len(matches)} feature matches found (need >=4). "
            f"Falling back to template matching."
        )
        return register_images(reference, target, method="template")

    # Extract matched point coordinates
    src_pts = np.float32([feat_tgt["keypoints"][m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([feat_ref["keypoints"][m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Estimate homography with RANSAC (OpenCV's battle-tested implementation)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

    if H is None:
        return register_images(reference, target, method="template")

    inlier_count = int(mask.sum()) if mask is not None else 0
    inlier_ratio = inlier_count / max(len(matches), 1)

    # Warp target to align with reference
    h, w = ref.shape[:2]
    aligned = cv2.warpPerspective(
        tgt.astype(np.float32), H, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return aligned.astype(np.float64), {
        "method": "feature_homography",
        "homography": H.tolist(),
        "n_matches": len(matches),
        "n_inliers": inlier_count,
        "inlier_ratio": round(inlier_ratio, 4),
    }


# ── Template Matching ────────────────────────────────────────────────────────

def template_match(
    reference: np.ndarray,
    target: np.ndarray,
) -> Tuple[Tuple[int, int], float]:
    """
    Normalized Cross-Correlation (NCC) template matching.

    Finds the translation offset between two thermal images.
    More reliable than feature-based for low-contrast thermal data.
    Uses OpenCV's matchTemplate when available, pure NumPy FFT fallback otherwise.

    Parameters
    ----------
    reference : np.ndarray
        Reference image.
    target : np.ndarray
        Target image to match.

    Returns
    -------
    tuple((dy, dx), correlation)
        Translation offset and peak correlation value.
    """
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if _HAS_CV2:
        ref_f32 = ref.astype(np.float32)
        tgt_f32 = tgt.astype(np.float32)

        # Use smaller as template
        if ref.size <= tgt.size:
            result = cv2.matchTemplate(tgt_f32, ref_f32, cv2.TM_CCORR_NORMED)
        else:
            result = cv2.matchTemplate(ref_f32, tgt_f32, cv2.TM_CCORR_NORMED)

        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        dx, dy = max_loc  # cv2 returns (x, y)
        return (int(dy), int(dx)), float(max_val)

    # Pure-NumPy fallback: FFT-based cross-correlation
    ref_norm = (ref - ref.mean()) / max(ref.std(), 1e-6)
    tgt_norm = (tgt - tgt.mean()) / max(tgt.std(), 1e-6)

    # Pad to same size if needed
    max_h = max(ref.shape[0], tgt.shape[0])
    max_w = max(ref.shape[1], tgt.shape[1])

    ref_padded = np.zeros((max_h * 2, max_w * 2))
    tgt_padded = np.zeros((max_h * 2, max_w * 2))
    ref_padded[:ref.shape[0], :ref.shape[1]] = ref_norm
    tgt_padded[:tgt.shape[0], :tgt.shape[1]] = tgt_norm

    # Cross-correlate via FFT
    F_ref = np.fft.fft2(ref_padded)
    F_tgt = np.fft.fft2(tgt_padded)
    cross = np.fft.ifft2(F_ref * np.conj(F_tgt))
    cross_real = np.real(cross)

    peak_idx = np.unravel_index(np.argmax(cross_real), cross_real.shape)
    dy, dx = int(peak_idx[0]), int(peak_idx[1])

    # Wrap around correction
    if dy > max_h:
        dy -= max_h * 2
    if dx > max_w:
        dx -= max_w * 2

    correlation = cross_real[peak_idx] / (ref_padded.size)
    return (dy, dx), float(correlation)


# ── Change Detection ─────────────────────────────────────────────────────────

def change_detection(
    registered_ref: np.ndarray,
    current: np.ndarray,
    threshold: float = 5.0,
    min_area: int = 20,
) -> Dict:
    """
    Detect changes between registered thermal images.

    After alignment, subtracts baseline from current and identifies
    regions with significant temperature changes.

    Parameters
    ----------
    registered_ref : np.ndarray
        Reference image (already registered/aligned).
    current : np.ndarray
        Current inspection image.
    threshold : float
        Minimum change magnitude to flag as significant.
        **Units match the input arrays**: if inputs are calibrated
        temperature maps (°C), threshold is in °C (5.0 = 5°C change).
        If inputs are normalized 0-1 arrays, use a proportionally
        smaller threshold (e.g. 0.05). Default 5.0 assumes temperature
        data in °C.
    min_area : int
        Minimum blob area in pixels.

    Returns
    -------
    dict
        {
            'diff_map': np.ndarray,
            'change_mask': np.ndarray,
            'n_regions': int,
            'regions': list of dicts with area/centroid/mean_change,
            'mean_change': float,
            'max_increase': float,
            'max_decrease': float,
        }
    """
    ref = np.asarray(registered_ref, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)

    # Compute difference map
    diff = cur - ref
    change_mask = np.abs(diff) > threshold

    # Connected components analysis
    from thermaltools.morphology import detect_blobs
    blobs = detect_blobs(change_mask.astype(np.uint8), min_area=min_area)

    regions = []
    for blob in blobs:
        # Extract mean change in the blob's bounding box region
        x, y, bw, bh = blob["bbox"]
        region_diff = diff[y:y+bh, x:x+bw]
        region_mask = change_mask[y:y+bh, x:x+bw]
        if region_mask.sum() > 0:
            mean_change = float(region_diff[region_mask].mean())
        else:
            mean_change = 0.0

        regions.append({
            "area": blob["area"],
            "centroid": blob["centroid"],
            "mean_change": round(mean_change, 2),
            "bbox": blob["bbox"],
        })

    return {
        "diff_map": diff.astype(np.float32),
        "change_mask": change_mask.astype(np.uint8),
        "n_regions": len(regions),
        "regions": regions,
        "mean_change": round(float(diff.mean()), 2),
        "max_increase": round(float(diff.max()), 2),
        "max_decrease": round(float(diff.min()), 2),
    }
