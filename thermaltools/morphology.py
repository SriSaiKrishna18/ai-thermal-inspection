"""
thermaltools.morphology
=======================
Morphological operations for thermal anomaly mask processing.

Provides:
  - Structuring element generation (disk, cross, rectangle)
  - Erosion, dilation, opening, closing
  - Morphological gradient (edge detection)
  - Top-hat and bottom-hat transforms
  - Blob detection and analysis
  - Mask cleanup pipeline

Thermal-specific relevance:
  After thresholding or U-Net segmentation, anomaly masks are noisy:
  isolated hot pixels, gaps inside anomaly regions, ragged boundaries.
  Morphological operations clean these masks into actionable alert zones.
  Opening removes noise, closing fills gaps, dilation defines safety margins.
"""

import numpy as np
from typing import Tuple, List, Optional


# ── Structuring Elements ──────────────────────────────────────────────────────

def disk_element(radius: int) -> np.ndarray:
    """
    Create a disk-shaped structuring element.

    Parameters
    ----------
    radius : int
        Radius of the disk.

    Returns
    -------
    np.ndarray
        Binary array of shape (2*radius+1, 2*radius+1).
    """
    size = 2 * radius + 1
    Y, X = np.ogrid[:size, :size]
    dist = np.sqrt((X - radius) ** 2 + (Y - radius) ** 2)
    return (dist <= radius).astype(np.uint8)


def cross_element(size: int) -> np.ndarray:
    """Create a cross-shaped structuring element."""
    elem = np.zeros((size, size), dtype=np.uint8)
    center = size // 2
    elem[center, :] = 1
    elem[:, center] = 1
    return elem


def rect_element(height: int, width: int) -> np.ndarray:
    """Create a rectangular structuring element."""
    return np.ones((height, width), dtype=np.uint8)


# ── Core Morphological Operations ─────────────────────────────────────────────

def _pad_image(image: np.ndarray, pad: int) -> np.ndarray:
    """Pad binary image for morphological operations."""
    return np.pad(image.astype(np.float64), pad,
                  mode='constant', constant_values=0)


def erode(mask: np.ndarray,
          structuring_element: Optional[np.ndarray] = None,
          iterations: int = 1) -> np.ndarray:
    """
    Morphological erosion — shrinks foreground regions.

    Removes small isolated pixels and thin protrusions from anomaly masks.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask (bool or 0/1).
    structuring_element : np.ndarray, optional
        Custom SE. Default: 3x3 cross.
    iterations : int
        Number of times to apply erosion.

    Returns
    -------
    np.ndarray
        Eroded binary mask (bool).
    """
    if structuring_element is None:
        structuring_element = cross_element(3)

    se = structuring_element.astype(bool)
    result = mask.astype(bool).copy()
    sh, sw = se.shape
    ph, pw = sh // 2, sw // 2

    for _ in range(iterations):
        padded = _pad_image(result, max(ph, pw))
        output = np.zeros_like(result, dtype=bool)

        for i in range(result.shape[0]):
            for j in range(result.shape[1]):
                region = padded[i:i + sh, j:j + sw]
                output[i, j] = np.all(region[se])

        result = output

    return result


def dilate(mask: np.ndarray,
           structuring_element: Optional[np.ndarray] = None,
           iterations: int = 1) -> np.ndarray:
    """
    Morphological dilation — expands foreground regions.

    Grows anomaly masks to define safety margins around hot zones.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.
    structuring_element : np.ndarray, optional
        Custom SE. Default: 3x3 cross.
    iterations : int
        Number of times to apply dilation.

    Returns
    -------
    np.ndarray
        Dilated binary mask (bool).
    """
    if structuring_element is None:
        structuring_element = cross_element(3)

    se = structuring_element.astype(bool)
    result = mask.astype(bool).copy()
    sh, sw = se.shape
    ph, pw = sh // 2, sw // 2

    for _ in range(iterations):
        padded = _pad_image(result, max(ph, pw))
        output = np.zeros_like(result, dtype=bool)

        for i in range(result.shape[0]):
            for j in range(result.shape[1]):
                region = padded[i:i + sh, j:j + sw]
                output[i, j] = np.any(region[se])

        result = output

    return result


def opening(mask: np.ndarray,
            structuring_element: Optional[np.ndarray] = None,
            iterations: int = 1) -> np.ndarray:
    """
    Morphological opening = erosion followed by dilation.

    Removes small noise pixels while preserving the overall shape
    of real anomaly regions. The primary noise-cleaning operation.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.
    structuring_element : np.ndarray, optional
        Structuring element.
    iterations : int
        Repetitions.

    Returns
    -------
    np.ndarray
        Opened mask (bool).
    """
    result = erode(mask, structuring_element, iterations)
    result = dilate(result, structuring_element, iterations)
    return result


def closing(mask: np.ndarray,
            structuring_element: Optional[np.ndarray] = None,
            iterations: int = 1) -> np.ndarray:
    """
    Morphological closing = dilation followed by erosion.

    Fills small gaps and holes inside anomaly regions.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.
    structuring_element : np.ndarray, optional
        Structuring element.
    iterations : int
        Repetitions.

    Returns
    -------
    np.ndarray
        Closed mask (bool).
    """
    result = dilate(mask, structuring_element, iterations)
    result = erode(result, structuring_element, iterations)
    return result


def morphological_gradient(mask: np.ndarray,
                           structuring_element: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Morphological gradient = dilation - erosion.

    Extracts the boundary of anomaly regions. Useful for
    highlighting the edges of temperature transition zones.

    Returns
    -------
    np.ndarray
        Gradient mask (bool) — the boundary pixels.
    """
    dilated = dilate(mask, structuring_element)
    eroded = erode(mask, structuring_element)
    return dilated & ~eroded


def tophat(image: np.ndarray,
           structuring_element: Optional[np.ndarray] = None) -> np.ndarray:
    """
    White top-hat transform = image - opening(image).

    Extracts small bright features (hot spots) from the background.
    Particularly useful for detecting small thermal anomalies
    on a slowly varying thermal background.

    Parameters
    ----------
    image : np.ndarray
        Grayscale thermal image (float).
    structuring_element : np.ndarray, optional
        Structuring element. Default: 5x5 disk.

    Returns
    -------
    np.ndarray
        Top-hat result (float) — small bright features.
    """
    if structuring_element is None:
        structuring_element = disk_element(2)

    se = structuring_element.astype(bool)
    sh, sw = se.shape
    pad = max(sh, sw) // 2

    img = image.astype(np.float64)
    padded = np.pad(img, pad, mode='reflect')

    # Grayscale erosion
    eroded = np.full_like(img, np.inf)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i + sh, j:j + sw]
            eroded[i, j] = np.min(region[se])

    # Grayscale dilation of eroded
    padded_e = np.pad(eroded, pad, mode='reflect')
    opened = np.full_like(img, -np.inf)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded_e[i:i + sh, j:j + sw]
            opened[i, j] = np.max(region[se])

    return (img - opened).astype(np.float32)


def bottomhat(image: np.ndarray,
              structuring_element: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Black bottom-hat transform = closing(image) - image.

    Extracts small dark features from bright surroundings.

    Returns
    -------
    np.ndarray
        Bottom-hat result — small dark features.
    """
    if structuring_element is None:
        structuring_element = disk_element(2)

    se = structuring_element.astype(bool)
    sh, sw = se.shape
    pad = max(sh, sw) // 2

    img = image.astype(np.float64)
    padded = np.pad(img, pad, mode='reflect')

    # Grayscale dilation
    dilated = np.full_like(img, -np.inf)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i + sh, j:j + sw]
            dilated[i, j] = np.max(region[se])

    # Grayscale erosion of dilated
    padded_d = np.pad(dilated, pad, mode='reflect')
    closed = np.full_like(img, np.inf)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded_d[i:i + sh, j:j + sw]
            closed[i, j] = np.min(region[se])

    return (closed - img).astype(np.float32)


# ── Blob Detection ────────────────────────────────────────────────────────────

def detect_blobs(mask: np.ndarray,
                 min_area: int = 10,
                 max_area: int = 0) -> List[dict]:
    """
    Detect and analyze blobs (connected regions) in a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask (bool or 0/1).
    min_area : int
        Minimum blob area in pixels.
    max_area : int
        Maximum blob area (0 = no limit).

    Returns
    -------
    list[dict]
        List of blob descriptors with keys:
        label, area, centroid, bbox, circularity, aspect_ratio.
    """
    from thermaltools.segmentation import connected_components

    labels, n_components = connected_components(mask)

    blobs = []
    for lbl in range(1, n_components + 1):
        region = labels == lbl
        area = int(np.sum(region))

        if area < min_area:
            continue
        if max_area > 0 and area > max_area:
            continue

        ys, xs = np.where(region)
        centroid = (float(np.mean(ys)), float(np.mean(xs)))
        bbox = (int(ys.min()), int(xs.min()),
                int(ys.max()), int(xs.max()))

        # Bounding box dimensions
        bbox_h = bbox[2] - bbox[0] + 1
        bbox_w = bbox[3] - bbox[1] + 1

        # Perimeter (count boundary pixels)
        perimeter = 0
        for i in range(len(ys)):
            y, x = ys[i], xs[i]
            if (y == 0 or y == mask.shape[0] - 1 or
                    x == 0 or x == mask.shape[1] - 1):
                perimeter += 1
                continue
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                if not mask[y + dy, x + dx]:
                    perimeter += 1
                    break

        # Circularity = 4π * area / perimeter²
        circularity = (4 * np.pi * area / (perimeter ** 2 + 1e-8)
                       if perimeter > 0 else 0.0)

        # Aspect ratio
        aspect_ratio = float(bbox_w) / float(bbox_h) if bbox_h > 0 else 1.0

        blobs.append({
            'label': int(lbl),
            'area': area,
            'centroid': centroid,
            'bbox': bbox,
            'perimeter': int(perimeter),
            'circularity': float(np.clip(circularity, 0, 1)),
            'aspect_ratio': float(aspect_ratio),
        })

    return sorted(blobs, key=lambda b: b['area'], reverse=True)


# ── Mask Cleanup Pipeline ─────────────────────────────────────────────────────

def cleanup_mask(mask: np.ndarray,
                 min_blob_area: int = 20,
                 close_radius: int = 3,
                 open_radius: int = 2,
                 dilate_radius: int = 0) -> np.ndarray:
    """
    Complete mask cleanup pipeline for thermal anomaly detection.

    Steps:
      1. Closing — fill small gaps inside anomalies
      2. Opening — remove noise pixels
      3. Remove blobs below minimum area
      4. Optional dilation — grow alert zones

    Parameters
    ----------
    mask : np.ndarray
        Raw binary mask from thresholding or segmentation.
    min_blob_area : int
        Remove blobs smaller than this.
    close_radius : int
        Radius for closing operation.
    open_radius : int
        Radius for opening operation.
    dilate_radius : int
        Optional dilation radius for safety margins.

    Returns
    -------
    np.ndarray
        Cleaned binary mask (bool).
    """
    result = mask.astype(bool).copy()

    # Step 1: Close gaps
    if close_radius > 0:
        se = disk_element(close_radius)
        result = closing(result, se)

    # Step 2: Remove noise
    if open_radius > 0:
        se = disk_element(open_radius)
        result = opening(result, se)

    # Step 3: Remove small blobs
    if min_blob_area > 0:
        from thermaltools.segmentation import connected_components
        labels, n = connected_components(result)
        for lbl in range(1, n + 1):
            if np.sum(labels == lbl) < min_blob_area:
                result[labels == lbl] = False

    # Step 4: Dilate for safety margins
    if dilate_radius > 0:
        se = disk_element(dilate_radius)
        result = dilate(result, se)

    return result


# ── Advanced Morphological Operations ─────────────────────────────────────────
# Added to address audit: "Morphological Operations Are Incomplete"

def hit_or_miss(
    mask: np.ndarray,
    hit_se: np.ndarray,
    miss_se: np.ndarray,
) -> np.ndarray:
    """
    Hit-or-miss transform for pattern/shape detection.

    Detects specific configurations in binary images. The hit SE must
    match foreground, the miss SE must match background simultaneously.

    Thermal application: detecting specific thermal patterns like
    corner defects, junction points, or characteristic anomaly shapes.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.
    hit_se : np.ndarray
        Structuring element that must match foreground (1=must match, 0=don't care).
    miss_se : np.ndarray
        Structuring element that must match background (1=must be background, 0=don't care).

    Returns
    -------
    np.ndarray
        Binary mask where True = pattern detected.
    """
    bin_mask = mask.astype(bool)
    inv_mask = ~bin_mask

    eroded_hit = erode(bin_mask, hit_se)
    eroded_miss = erode(inv_mask, miss_se)

    return eroded_hit & eroded_miss


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """
    Morphological skeletonization — reduce regions to 1-pixel-wide skeleton.

    Iteratively thins the foreground by removing boundary pixels that
    don't disconnect the region, producing the topological skeleton.

    Thermal application: extracting the centerline of elongated thermal
    anomalies (pipe leaks, cable runs, winding trajectories).

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.

    Returns
    -------
    np.ndarray
        Skeleton (bool) — 1-pixel-wide connected structure.
    """
    img = mask.astype(bool).copy()
    skeleton = np.zeros_like(img, dtype=bool)
    se = disk_element(1)  # 3x3 disk

    prev_count = img.sum() + 1
    while img.sum() > 0 and img.sum() < prev_count:
        prev_count = img.sum()
        eroded = erode(img, se)
        opened = opening(img, se)

        # Pixels that would be removed by opening but not erosion
        temp = img & ~opened
        skeleton = skeleton | temp
        img = eroded

    # Include any remaining pixels
    skeleton = skeleton | img

    return skeleton


def geodesic_dilation(
    marker: np.ndarray,
    mask: np.ndarray,
    iterations: int = -1,
) -> np.ndarray:
    """
    Geodesic dilation: dilate marker constrained by mask.

    Grows the marker region but never exceeds the mask boundary.
    When iterated to convergence, produces morphological reconstruction.

    Parameters
    ----------
    marker : np.ndarray
        Seed/marker binary mask (must be subset of mask).
    mask : np.ndarray
        Constraint mask — geodesic dilation cannot exceed this.
    iterations : int
        Number of geodesic dilation steps. -1 = iterate to convergence.

    Returns
    -------
    np.ndarray
        Geodesically dilated marker (bool).
    """
    result = marker.astype(bool) & mask.astype(bool)
    se = cross_element(3)
    max_iter = iterations if iterations > 0 else 10000

    for i in range(max_iter):
        prev = result.copy()
        result = dilate(result, se) & mask.astype(bool)
        if np.array_equal(result, prev):
            break

    return result


def morphological_reconstruction(
    marker: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Morphological reconstruction by dilation.

    Extracts connected components of mask that are "marked" by
    at least one pixel in the marker. Useful for extracting complete
    objects that are partially identified.

    Thermal application: given a seed of known hot spots, reconstruct
    the full extent of all connected anomaly regions.

    Parameters
    ----------
    marker : np.ndarray
        Seed mask (must be subset of mask foreground).
    mask : np.ndarray
        Full mask containing complete objects.

    Returns
    -------
    np.ndarray
        Reconstructed mask (bool).
    """
    return geodesic_dilation(marker, mask, iterations=-1)
