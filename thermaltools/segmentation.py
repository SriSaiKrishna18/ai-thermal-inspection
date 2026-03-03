"""
thermaltools.segmentation
=========================
Classical segmentation methods for thermal infrared images.

Provides:
  - Otsu's method on temperature histograms
  - Multi-level (multi-Otsu) thresholding
  - Adaptive thresholding for varying backgrounds
  - Region growing from seed points (thermal hotspots)
  - Watershed segmentation on temperature gradients
  - Connected component analysis and labeling

Thermal-specific relevance:
  Temperature histograms of thermal images are often multi-modal:
  background, normal equipment, and hot anomalies each form distinct peaks.
  Classical segmentation methods partition these regions without requiring
  training data, making them complementary to deep learning approaches.
"""

import numpy as np
from typing import Optional, Tuple, List
import warnings


def otsu_threshold(image: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Apply Otsu's method to find the optimal binary threshold.

    Maximizes between-class variance to separate thermals into
    'background' and 'foreground' (potential anomaly) regions.

    Parameters
    ----------
    image : np.ndarray
        Grayscale thermal image (float or uint8).

    Returns
    -------
    Tuple[float, np.ndarray]
        (threshold_value, binary_mask) — mask is True where pixel > threshold.
    """
    img = image.astype(np.float64)
    # Quantize to 256 bins for histogram
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-8:
        return float(mn), np.zeros_like(image, dtype=bool)

    # Normalize to 0-255
    normalized = ((img - mn) / (mx - mn) * 255).astype(np.uint8)

    # Compute histogram
    hist = np.zeros(256, dtype=np.float64)
    for v in normalized.ravel():
        hist[v] += 1
    hist = hist / hist.sum()

    # Otsu's criterion
    best_thresh = 0
    best_variance = -1

    cumsum = np.cumsum(hist)
    cumsum_vals = np.cumsum(hist * np.arange(256))
    total_mean = cumsum_vals[-1]

    for t in range(256):
        w0 = cumsum[t]
        w1 = 1.0 - w0
        if w0 < 1e-10 or w1 < 1e-10:
            continue

        mean0 = cumsum_vals[t] / w0
        mean1 = (total_mean - cumsum_vals[t]) / w1

        variance = w0 * w1 * (mean0 - mean1) ** 2

        if variance > best_variance:
            best_variance = variance
            best_thresh = t

    # Convert back to original scale
    threshold = mn + (best_thresh / 255.0) * (mx - mn)
    mask = image > threshold

    return float(threshold), mask


def multi_otsu(image: np.ndarray,
               n_classes: int = 3) -> Tuple[list, np.ndarray]:
    """
    Multi-level Otsu thresholding for N-class segmentation.

    Useful for separating thermal images into background, normal,
    and anomalous temperature regions.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    n_classes : int
        Number of classes (2-4). Default 3 = background/normal/hot.

    Returns
    -------
    Tuple[list, np.ndarray]
        (thresholds, label_map) — thresholds is a list of n_classes-1 values,
        label_map has values 0..n_classes-1.
    """
    if n_classes < 2 or n_classes > 4:
        raise ValueError("n_classes must be 2, 3, or 4")

    if n_classes == 2:
        thresh, mask = otsu_threshold(image)
        labels = mask.astype(np.int32)
        return [thresh], labels

    img = image.astype(np.float64)
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-8:
        return [float(mn)], np.zeros_like(image, dtype=np.int32)

    normalized = ((img - mn) / (mx - mn) * 255).astype(np.uint8)

    hist = np.zeros(256, dtype=np.float64)
    for v in normalized.ravel():
        hist[v] += 1
    hist = hist / hist.sum()

    # Brute-force search for optimal thresholds
    best_variance = -1
    best_thresholds = [85, 170] if n_classes == 3 else [64, 128, 192]

    step = 4  # Search with step for speed
    if n_classes == 3:
        for t1 in range(1, 255, step):
            for t2 in range(t1 + 1, 256, step):
                w = [hist[:t1].sum(), hist[t1:t2].sum(), hist[t2:].sum()]
                if any(wi < 1e-10 for wi in w):
                    continue
                vals = np.arange(256).astype(np.float64)
                means = [
                    (hist[:t1] * vals[:t1]).sum() / w[0],
                    (hist[t1:t2] * vals[t1:t2]).sum() / w[1],
                    (hist[t2:] * vals[t2:]).sum() / w[2],
                ]
                total_mean = sum(w[i] * means[i] for i in range(3))
                variance = sum(w[i] * (means[i] - total_mean) ** 2
                               for i in range(3))
                if variance > best_variance:
                    best_variance = variance
                    best_thresholds = [t1, t2]
    else:  # n_classes == 4
        for t1 in range(1, 254, step * 2):
            for t2 in range(t1 + 1, 255, step * 2):
                for t3 in range(t2 + 1, 256, step * 2):
                    w = [hist[:t1].sum(), hist[t1:t2].sum(),
                         hist[t2:t3].sum(), hist[t3:].sum()]
                    if any(wi < 1e-10 for wi in w):
                        continue
                    vals = np.arange(256).astype(np.float64)
                    means = [
                        (hist[:t1] * vals[:t1]).sum() / w[0],
                        (hist[t1:t2] * vals[t1:t2]).sum() / w[1],
                        (hist[t2:t3] * vals[t2:t3]).sum() / w[2],
                        (hist[t3:] * vals[t3:]).sum() / w[3],
                    ]
                    total_mean = sum(w[i] * means[i] for i in range(4))
                    variance = sum(w[i] * (means[i] - total_mean) ** 2
                                   for i in range(4))
                    if variance > best_variance:
                        best_variance = variance
                        best_thresholds = [t1, t2, t3]

    # Convert thresholds to original scale
    thresholds = [mn + (t / 255.0) * (mx - mn) for t in best_thresholds]

    # Create label map
    labels = np.zeros_like(image, dtype=np.int32)
    for i, t in enumerate(thresholds):
        labels[image > t] = i + 1

    return thresholds, labels


def adaptive_threshold(image: np.ndarray,
                       block_size: int = 51,
                       c_offset: float = 5.0,
                       method: str = "mean") -> np.ndarray:
    """
    Adaptive thresholding for thermal images with varying backgrounds.

    Unlike global Otsu, adapts the threshold locally — important for
    thermal scenes with temperature gradients across the field of view.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    block_size : int
        Size of the local neighborhood (must be odd).
    c_offset : float
        Constant subtracted from local mean/median.
    method : str
        'mean' or 'median' for local statistic.

    Returns
    -------
    np.ndarray
        Binary mask (bool).
    """
    if block_size % 2 == 0:
        block_size += 1

    # Clamp block_size to image dimensions
    h, w = image.shape
    block_size = min(block_size, min(h, w) if min(h, w) % 2 == 1
                     else min(h, w) - 1)
    if block_size < 3:
        block_size = 3

    img = image.astype(np.float64)

    if method == "mean":
        from scipy.ndimage import uniform_filter
        local_mean = uniform_filter(img, size=block_size, mode='reflect')
    elif method == "median":
        from scipy.ndimage import median_filter
        local_mean = median_filter(img, size=block_size)
    else:
        raise ValueError(f"Unknown method: {method}")

    return img > (local_mean + c_offset)


def region_growing(image: np.ndarray,
                   seeds: Optional[List[Tuple[int, int]]] = None,
                   threshold: float = 5.0,
                   max_region_size: int = 0) -> np.ndarray:
    """
    Region growing segmentation from seed points.

    Starts from hot spots and grows regions by adding neighboring pixels
    within a temperature threshold. Ideal for segmenting individual
    thermal anomalies.

    Parameters
    ----------
    image : np.ndarray
        Temperature map or normalized thermal image.
    seeds : list of (row, col) tuples
        Starting points. If None, auto-detects as top 5% hottest pixels.
    threshold : float
        Maximum temperature difference to include a neighbor.
    max_region_size : int
        Maximum pixels per region (0 = no limit).

    Returns
    -------
    np.ndarray
        Label map — 0 = background, 1..N = grown regions.
    """
    img = image.astype(np.float64)
    h, w = img.shape
    labels = np.zeros((h, w), dtype=np.int32)
    visited = np.zeros((h, w), dtype=bool)

    # Auto-detect seeds: local maxima in top 5%
    if seeds is None:
        p95 = np.percentile(img, 95)
        hot_mask = img >= p95
        # Find local maxima in hot regions
        seeds = []
        ys, xs = np.where(hot_mask)
        if len(ys) > 0:
            # Subsample to get distinct seeds
            for i in range(0, len(ys), max(1, len(ys) // 20)):
                seeds.append((int(ys[i]), int(xs[i])))

    if not seeds:
        return labels

    # 4-connectivity neighbors
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    max_size = max_region_size if max_region_size > 0 else h * w

    for region_id, (sy, sx) in enumerate(seeds, start=1):
        if visited[sy, sx]:
            continue

        queue = [(sy, sx)]
        visited[sy, sx] = True
        seed_val = img[sy, sx]
        region_size = 0

        while queue and region_size < max_size:
            cy, cx = queue.pop(0)
            labels[cy, cx] = region_id
            region_size += 1

            for dy, dx in neighbors:
                ny, nx = cy + dy, cx + dx
                if (0 <= ny < h and 0 <= nx < w
                        and not visited[ny, nx]
                        and abs(img[ny, nx] - seed_val) <= threshold):
                    visited[ny, nx] = True
                    queue.append((ny, nx))

    return labels


def watershed_thermal(image: np.ndarray,
                      markers: Optional[np.ndarray] = None,
                      gradient_weight: float = 1.0) -> np.ndarray:
    """
    Watershed segmentation on temperature gradient magnitude.

    Uses the gradient of the thermal image as the "topographic surface"
    and floods from markers to segment distinct thermal regions.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    markers : np.ndarray, optional
        Pre-computed marker labels. If None, auto-generates from
        thresholded hot and cold regions.
    gradient_weight : float
        Scale factor for gradient computation.

    Returns
    -------
    np.ndarray
        Segmented label map (int32). -1 = watershed boundary.
    """
    img = image.astype(np.float64)

    # Compute gradient magnitude
    gy = np.diff(img, axis=0, prepend=img[:1, :])
    gx = np.diff(img, axis=1, prepend=img[:, :1])
    gradient = np.sqrt(gx ** 2 + gy ** 2) * gradient_weight

    # Quantize gradient for integer watershed
    grad_norm = gradient / (gradient.max() + 1e-8)
    grad_int = (grad_norm * 65535).astype(np.int64)

    # Auto-generate markers if not provided
    if markers is None:
        # Markers from temperature extremes
        p20 = np.percentile(img, 20)
        p80 = np.percentile(img, 80)
        markers = np.zeros_like(img, dtype=np.int32)
        markers[img <= p20] = 1  # Cold background
        markers[img >= p80] = 2  # Hot foreground

    # Simple watershed via flooding
    # (Simplified implementation — production would use scipy/skimage)
    labels = markers.copy()
    h, w = img.shape
    changed = True
    iterations = 0

    while changed and iterations < 100:
        changed = False
        iterations += 1
        new_labels = labels.copy()

        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if labels[i, j] != 0:
                    continue

                # Check neighbors
                neighbor_labels = set()
                min_grad = float('inf')
                best_label = 0

                for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ni, nj = i + di, j + dj
                    if labels[ni, nj] > 0:
                        neighbor_labels.add(labels[ni, nj])
                        g = grad_int[ni, nj]
                        if g < min_grad:
                            min_grad = g
                            best_label = labels[ni, nj]

                if len(neighbor_labels) == 1:
                    new_labels[i, j] = best_label
                    changed = True
                elif len(neighbor_labels) > 1:
                    new_labels[i, j] = -1  # Watershed line

        labels = new_labels

    return labels


def connected_components(mask: np.ndarray,
                         connectivity: int = 4) -> Tuple[np.ndarray, int]:
    """
    Label connected components in a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask (bool or 0/1).
    connectivity : int
        4 or 8 connectivity.

    Returns
    -------
    Tuple[np.ndarray, int]
        (label_map, n_components) — labels are 1..N, background is 0.
    """
    binary = mask.astype(bool)
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current_label = 0

    if connectivity == 4:
        neighbors = [(-1, 0), (0, -1)]
    else:
        neighbors = [(-1, -1), (-1, 0), (-1, 1), (0, -1)]

    # First pass — assign labels using union-find
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(h):
        for j in range(w):
            if not binary[i, j]:
                continue

            neighbor_labels = []
            for di, dj in neighbors:
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w and labels[ni, nj] > 0:
                    neighbor_labels.append(labels[ni, nj])

            if not neighbor_labels:
                current_label += 1
                labels[i, j] = current_label
                parent[current_label] = current_label
            else:
                min_label = min(neighbor_labels)
                labels[i, j] = min_label
                for nl in neighbor_labels:
                    union(nl, min_label)

    # Second pass — resolve equivalences
    label_map = {}
    next_label = 0
    for i in range(h):
        for j in range(w):
            if labels[i, j] > 0:
                root = find(labels[i, j])
                if root not in label_map:
                    next_label += 1
                    label_map[root] = next_label
                labels[i, j] = label_map[root]

    return labels, next_label


def component_stats(image: np.ndarray,
                    label_map: np.ndarray) -> List[dict]:
    """
    Compute statistics for each labeled component.

    Parameters
    ----------
    image : np.ndarray
        Original thermal image (temperature values).
    label_map : np.ndarray
        Labels from connected_components or watershed.

    Returns
    -------
    list[dict]
        Per-component stats: area, centroid, mean/max/min temp, bbox.
    """
    unique_labels = sorted(set(label_map.ravel()) - {0, -1})
    stats = []

    for lbl in unique_labels:
        mask = label_map == lbl
        ys, xs = np.where(mask)

        if len(ys) == 0:
            continue

        region_pixels = image[mask]
        stats.append({
            'label': int(lbl),
            'area': int(len(ys)),
            'centroid': (float(np.mean(ys)), float(np.mean(xs))),
            'bbox': (int(ys.min()), int(xs.min()),
                     int(ys.max()), int(xs.max())),
            'mean_temp': float(np.mean(region_pixels)),
            'max_temp': float(np.max(region_pixels)),
            'min_temp': float(np.min(region_pixels)),
            'std_temp': float(np.std(region_pixels)),
        })

    return stats


# ── Advanced Segmentation Methods ────────────────────────────────────────────
# Added to address audit: "Segmentation Is One-Dimensional"

def mean_shift_segmentation(
    image: np.ndarray,
    spatial_radius: float = 10.0,
    range_radius: float = 5.0,
    min_size: int = 50,
) -> np.ndarray:
    """
    Mean-shift segmentation — groups pixels by spatial location AND
    temperature value simultaneously.

    Unlike Otsu (intensity-only), mean-shift naturally handles multi-modal
    temperature distributions and doesn't require specifying the number
    of classes.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    spatial_radius : float
        Spatial kernel bandwidth (pixels).
    range_radius : float
        Temperature range bandwidth.
    min_size : int
        Minimum segment size in pixels.

    Returns
    -------
    np.ndarray
        Label map (int32).
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape

    # Build feature vectors: [y, x, temperature]
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    features = np.stack([ys / spatial_radius, xs / spatial_radius,
                         img / range_radius], axis=-1).reshape(-1, 3)

    # Simplified mean-shift: iterate until convergence
    shifted = features.copy()
    for _ in range(20):  # max iterations
        new_shifted = np.zeros_like(shifted)
        for i in range(len(shifted)):
            dists = np.sum((shifted - shifted[i])**2, axis=1)
            weights = np.exp(-dists / 2)
            weights[dists > 9] = 0  # 3-sigma cutoff
            total_w = weights.sum()
            if total_w > 1e-10:
                new_shifted[i] = (weights[:, np.newaxis] * shifted).sum(axis=0) / total_w
            else:
                new_shifted[i] = shifted[i]

        # Check convergence
        if np.max(np.abs(new_shifted - shifted)) < 0.01:
            break
        shifted = new_shifted

    # Cluster converged points
    labels = np.full(len(shifted), -1, dtype=np.int32)
    current_label = 0
    for i in range(len(shifted)):
        if labels[i] >= 0:
            continue
        dists = np.sum((shifted - shifted[i])**2, axis=1)
        cluster = dists < 1.0
        labels[cluster & (labels < 0)] = current_label
        current_label += 1

    label_map = labels.reshape(h, w)

    # Merge small segments
    for lbl in range(current_label):
        if (label_map == lbl).sum() < min_size:
            mask = label_map == lbl
            ys_m, xs_m = np.where(mask)
            if len(ys_m) > 0:
                # Assign to nearest large neighbor
                cy, cx = ys_m.mean(), xs_m.mean()
                best_lbl = lbl
                best_dist = float('inf')
                for other in range(current_label):
                    if other == lbl or (label_map == other).sum() < min_size:
                        continue
                    ots_y, ots_x = np.where(label_map == other)
                    d = np.sqrt((ots_y.mean() - cy)**2 + (ots_x.mean() - cx)**2)
                    if d < best_dist:
                        best_dist = d
                        best_lbl = other
                label_map[mask] = best_lbl

    return label_map


def active_contours(
    image: np.ndarray,
    initial_contour: Optional[np.ndarray] = None,
    alpha: float = 0.01,
    beta: float = 0.1,
    gamma: float = 0.01,
    iterations: int = 100,
) -> np.ndarray:
    """
    Active contours (snakes) for anomaly boundary evolution.

    Evolves a contour by minimizing an energy functional balancing:
    - Internal energy: smoothness (alpha) and rigidity (beta)
    - External energy: gradient magnitude (draws contour to edges)

    Physically meaningful for thermal images: the contour tracks the
    boundary between anomalous and normal temperature regions.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    initial_contour : np.ndarray (N, 2), optional
        Initial contour points [x, y]. If None, starts as ellipse.
    alpha : float
        Elasticity (smoothness weight).
    beta : float
        Rigidity (curvature weight).
    gamma : float
        Step size for external force.
    iterations : int
        Number of evolution iterations.

    Returns
    -------
    np.ndarray (N, 2)
        Final contour points [x, y].
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape

    # Compute external energy landscape and force field.
    # Standard active contour approach (Kass et al. 1988):
    # 1. Compute edge potential: P = -|∇I|²
    # 2. Smooth P with large sigma to extend capture range (GVF-like)
    # 3. Force = -∇P (pushes contour toward high-gradient regions)
    from scipy.ndimage import gaussian_filter

    # Edge potential from smoothed image (avoid noise sensitivity)
    img_smooth = gaussian_filter(img, sigma=1.0)
    gy = np.diff(img_smooth, axis=0, prepend=img_smooth[:1, :])
    gx = np.diff(img_smooth, axis=1, prepend=img_smooth[:, :1])
    edge_potential = -(gx**2 + gy**2)

    # Smooth the potential to extend capture range
    capture_sigma = max(5.0, min(h, w) * 0.15)
    edge_smooth = gaussian_filter(edge_potential, sigma=capture_sigma)

    # Force = -∇(edge_potential) → pushes toward edges
    fy = -np.diff(edge_smooth, axis=0, prepend=edge_smooth[:1, :])
    fx = -np.diff(edge_smooth, axis=1, prepend=edge_smooth[:, :1])

    # Normalize force so gamma directly controls step size in pixels
    max_force = max(np.abs(fx).max(), np.abs(fy).max(), 1e-10)
    fx = fx / max_force
    fy = fy / max_force

    # Default contour: ellipse centered on image
    if initial_contour is None:
        N = 100
        t = np.linspace(0, 2 * np.pi, N, endpoint=False)
        cx, cy = w / 2, h / 2
        rx, ry = w * 0.3, h * 0.3
        initial_contour = np.column_stack([
            cx + rx * np.cos(t),
            cy + ry * np.sin(t),
        ])

    contour = initial_contour.astype(np.float64).copy()
    N = len(contour)

    for _ in range(iterations):
        # Internal forces
        new_contour = contour.copy()
        for i in range(N):
            prev_i = (i - 1) % N
            next_i = (i + 1) % N

            # Elasticity force (first derivative)
            elastic = alpha * (contour[prev_i] + contour[next_i] - 2 * contour[i])

            # Rigidity force (second derivative)
            prev2 = (i - 2) % N
            next2 = (i + 2) % N
            rigid = -beta * (contour[prev2] - 4*contour[prev_i] + 6*contour[i]
                            - 4*contour[next_i] + contour[next2])

            # External force (gradient)
            px = int(np.clip(contour[i, 0], 0, w - 1))
            py = int(np.clip(contour[i, 1], 0, h - 1))
            ext = gamma * np.array([fx[py, px], fy[py, px]])

            new_contour[i] = contour[i] + elastic + rigid + ext

        # Clamp to image bounds
        new_contour[:, 0] = np.clip(new_contour[:, 0], 1, w - 2)
        new_contour[:, 1] = np.clip(new_contour[:, 1], 1, h - 2)

        contour = new_contour

    return contour.astype(np.float32)


def slic_superpixels(
    image: np.ndarray,
    n_segments: int = 100,
    compactness: float = 10.0,
    iterations: int = 10,
) -> np.ndarray:
    """
    SLIC superpixel over-segmentation.

    Groups pixels into locally coherent superpixels based on both
    spatial proximity and temperature similarity. This is a segmentation
    building block, not graph cuts (correctly named per review).

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    n_segments : int
        Approximate number of superpixels.
    compactness : float
        Balances spatial vs. intensity proximity.
        Higher = more compact (square-ish) superpixels.
    iterations : int
        K-means iterations.

    Returns
    -------
    np.ndarray
        Superpixel label map (int32).
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape

    # Grid spacing
    S = int(np.sqrt(h * w / max(n_segments, 1)))
    S = max(S, 2)

    # Initialize cluster centers on grid
    centers = []
    for y in range(S // 2, h, S):
        for x in range(S // 2, w, S):
            centers.append([y, x, img[y, x]])
    centers = np.array(centers, dtype=np.float64)
    n_centers = len(centers)

    labels = np.full((h, w), -1, dtype=np.int32)
    distances = np.full((h, w), np.inf, dtype=np.float64)

    for _ in range(iterations):
        # Assignment
        for k, (cy, cx, cval) in enumerate(centers):
            # Search window
            y_lo = max(0, int(cy - 2 * S))
            y_hi = min(h, int(cy + 2 * S))
            x_lo = max(0, int(cx - 2 * S))
            x_hi = min(w, int(cx + 2 * S))

            for y in range(y_lo, y_hi):
                for x in range(x_lo, x_hi):
                    d_spatial = ((y - cy) / S) ** 2 + ((x - cx) / S) ** 2
                    d_color = ((img[y, x] - cval) / max(compactness, 1e-10)) ** 2
                    d = d_spatial + d_color

                    if d < distances[y, x]:
                        distances[y, x] = d
                        labels[y, x] = k

        # Update centers
        for k in range(n_centers):
            mask = labels == k
            if mask.any():
                ys, xs = np.where(mask)
                centers[k] = [ys.mean(), xs.mean(), img[mask].mean()]

        distances[:] = np.inf

    return labels


def gmm_segmentation(
    image: np.ndarray,
    n_components: int = 3,
    n_iterations: int = 30,
) -> Tuple[np.ndarray, dict]:
    """
    Gaussian Mixture Model segmentation on temperature histogram.

    Fits GMM to temperature values, classifying each pixel to its
    most likely Gaussian component. Naturally handles multi-modal
    distributions (multiple equipment at different temperatures).

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    n_components : int
        Number of Gaussian components.
    n_iterations : int
        EM algorithm iterations.

    Returns
    -------
    tuple(np.ndarray, dict)
        (label_map, gmm_params)
        gmm_params: {means, stds, weights} for each component.
    """
    img = np.asarray(image, dtype=np.float64)
    data = img.ravel()
    N = len(data)

    # Initialize with K-means-like strategy
    sorted_data = np.sort(data)
    step = N // n_components
    means = np.array([sorted_data[i * step + step // 2] for i in range(n_components)])
    stds = np.full(n_components, data.std() / n_components)
    weights = np.ones(n_components) / n_components

    for _ in range(n_iterations):
        # E-step: compute responsibilities
        resp = np.zeros((N, n_components), dtype=np.float64)
        for k in range(n_components):
            resp[:, k] = weights[k] * _gaussian_pdf(data, means[k], stds[k])

        total = resp.sum(axis=1, keepdims=True)
        total = np.clip(total, 1e-300, None)
        resp = resp / total

        # M-step
        Nk = resp.sum(axis=0)
        for k in range(n_components):
            if Nk[k] < 1:
                continue
            weights[k] = Nk[k] / N
            means[k] = (resp[:, k] * data).sum() / Nk[k]
            stds[k] = max(np.sqrt((resp[:, k] * (data - means[k])**2).sum() / Nk[k]), 1e-6)

    # Assign labels
    resp = np.zeros((N, n_components), dtype=np.float64)
    for k in range(n_components):
        resp[:, k] = weights[k] * _gaussian_pdf(data, means[k], stds[k])
    labels = np.argmax(resp, axis=1).reshape(img.shape).astype(np.int32)

    # Sort components by mean temperature
    order = np.argsort(means)
    relabel = np.zeros(n_components, dtype=np.int32)
    for new, old in enumerate(order):
        relabel[old] = new
    labels = relabel[labels]
    means = means[order]
    stds = stds[order]
    weights = weights[order]

    params = {
        "means": means.tolist(),
        "stds": stds.tolist(),
        "weights": weights.tolist(),
        "n_components": n_components,
    }

    return labels, params


def _gaussian_pdf(x, mu, sigma):
    """Gaussian probability density."""
    return np.exp(-0.5 * ((x - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))


def emissivity_corrected_threshold(
    image: np.ndarray,
    emissivity: 'Union[float, np.ndarray]' = 0.95,
    ambient_temp: float = 25.0,
) -> Tuple[float, np.ndarray]:
    """
    Otsu threshold after per-pixel emissivity correction.

    When emissivity is a scalar, this applies uniform correction — which
    is mathematically equivalent to Otsu on the original with a shifted
    threshold. The function becomes useful when emissivity is a per-pixel
    map (np.ndarray of same shape as image), where different materials
    at the same actual temperature produce different apparent temperatures.

    Parameters
    ----------
    image : np.ndarray
        Thermal image (raw or calibrated).
    emissivity : float or np.ndarray
        Surface emissivity (0-1). Scalar for uniform correction, or
        ndarray (same shape as image) for per-pixel material-specific
        correction. The per-pixel case is where this function provides
        real value over plain Otsu.
    ambient_temp : float
        Ambient/reflected temperature.

    Returns
    -------
    tuple(float, np.ndarray)
        (threshold, binary_mask).
    """
    img = np.asarray(image, dtype=np.float64)

    # Build emissivity map
    if isinstance(emissivity, np.ndarray):
        eps = np.clip(emissivity.astype(np.float64), 0.01, 1.0)
    else:
        eps = np.full_like(img, max(min(float(emissivity), 1.0), 0.01))

    # Correct for emissivity: T_object ≈ (T_apparent - (1-ε)*T_ambient) / ε
    corrected = (img - (1.0 - eps) * ambient_temp) / eps

    return otsu_threshold(corrected)

