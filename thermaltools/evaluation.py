"""
thermaltools.evaluation
=======================
Quantitative evaluation metrics for thermal image processing.

Provides:
  - Image quality: PSNR, SSIM
  - Segmentation: Dice coefficient, IoU (Jaccard), precision, recall, F1
  - Detection: mAP computation helpers
  - Enhancement quality: contrast improvement ratio, entropy

Thermal-specific relevance:
  Every IP operation (denoising, enhancement, segmentation) must be
  quantified to demonstrate measurable improvement. PSNR/SSIM measure
  denoising quality, Dice/IoU measure segmentation accuracy, and
  contrast metrics measure enhancement effectiveness.
"""

import numpy as np
from typing import Optional, Tuple, List


# ── Image Quality Metrics ─────────────────────────────────────────────────────

def psnr(original: np.ndarray,
         processed: np.ndarray,
         max_val: Optional[float] = None) -> float:
    """
    Peak Signal-to-Noise Ratio between original and processed images.

    Higher PSNR = better quality / less distortion.
    Typical values: 20-30 dB (acceptable), 30-40 dB (good), >40 dB (excellent).

    Parameters
    ----------
    original : np.ndarray
        Reference image (ground truth or clean).
    processed : np.ndarray
        Processed/reconstructed image.
    max_val : float, optional
        Maximum pixel value. Auto-detected if None.

    Returns
    -------
    float
        PSNR in decibels (dB). Returns inf if images are identical.
    """
    orig = original.astype(np.float64)
    proc = processed.astype(np.float64)

    if max_val is None:
        if np.issubdtype(original.dtype, np.integer):
            max_val = 255.0
        else:
            max_val = max(orig.max(), proc.max())
            if max_val <= 1.0:
                max_val = 1.0

    mse = np.mean((orig - proc) ** 2)
    if mse < 1e-10:
        return float('inf')

    return float(10.0 * np.log10(max_val ** 2 / mse))


def ssim(original: np.ndarray,
         processed: np.ndarray,
         window_size: int = 11,
         k1: float = 0.01,
         k2: float = 0.03,
         max_val: Optional[float] = None) -> float:
    """
    Structural Similarity Index Measure (SSIM).

    Measures perceptual similarity considering luminance, contrast,
    and structure. More meaningful than PSNR for thermal images.

    Parameters
    ----------
    original : np.ndarray
        Reference image.
    processed : np.ndarray
        Processed image.
    window_size : int
        Local window size (odd number).
    k1, k2 : float
        Stability constants.
    max_val : float, optional
        Maximum pixel value.

    Returns
    -------
    float
        SSIM value in [0, 1]. 1 = identical structure.
    """
    orig = original.astype(np.float64)
    proc = processed.astype(np.float64)

    if max_val is None:
        if np.issubdtype(original.dtype, np.integer):
            max_val = 255.0
        else:
            max_val = max(orig.max(), proc.max())
            if max_val <= 1.0:
                max_val = 1.0

    c1 = (k1 * max_val) ** 2
    c2 = (k2 * max_val) ** 2

    # Compute local statistics using uniform window
    half = window_size // 2
    h, w = orig.shape[:2]

    # Pad images
    orig_pad = np.pad(orig, half, mode='reflect')
    proc_pad = np.pad(proc, half, mode='reflect')

    ssim_map = np.zeros((h, w), dtype=np.float64)

    for i in range(h):
        for j in range(w):
            window_o = orig_pad[i:i + window_size, j:j + window_size]
            window_p = proc_pad[i:i + window_size, j:j + window_size]

            mu_o = np.mean(window_o)
            mu_p = np.mean(window_p)
            sigma_o2 = np.var(window_o)
            sigma_p2 = np.var(window_p)
            sigma_op = np.mean((window_o - mu_o) * (window_p - mu_p))

            numerator = (2 * mu_o * mu_p + c1) * (2 * sigma_op + c2)
            denominator = (mu_o ** 2 + mu_p ** 2 + c1) * (sigma_o2 + sigma_p2 + c2)

            ssim_map[i, j] = numerator / denominator

    return float(np.mean(ssim_map))


def ssim_map(original: np.ndarray,
             processed: np.ndarray,
             window_size: int = 11) -> np.ndarray:
    """
    Compute the local SSIM map for visualization.

    Returns per-pixel SSIM showing where quality degrades.

    Returns
    -------
    np.ndarray
        SSIM map in [0, 1]. Lower values = more distortion.
    """
    orig = original.astype(np.float64)
    proc = processed.astype(np.float64)
    max_val = max(orig.max(), proc.max())
    if max_val <= 1.0:
        max_val = 1.0

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    half = window_size // 2
    h, w = orig.shape[:2]

    orig_pad = np.pad(orig, half, mode='reflect')
    proc_pad = np.pad(proc, half, mode='reflect')
    result = np.zeros((h, w), dtype=np.float64)

    for i in range(h):
        for j in range(w):
            wo = orig_pad[i:i + window_size, j:j + window_size]
            wp = proc_pad[i:i + window_size, j:j + window_size]

            mu_o, mu_p = np.mean(wo), np.mean(wp)
            sig_o2, sig_p2 = np.var(wo), np.var(wp)
            sig_op = np.mean((wo - mu_o) * (wp - mu_p))

            num = (2 * mu_o * mu_p + c1) * (2 * sig_op + c2)
            den = (mu_o ** 2 + mu_p ** 2 + c1) * (sig_o2 + sig_p2 + c2)
            result[i, j] = num / den

    return result.astype(np.float32)


# ── Segmentation Metrics ──────────────────────────────────────────────────────

def dice_coefficient(prediction: np.ndarray,
                     ground_truth: np.ndarray) -> float:
    """
    Dice coefficient (F1 for binary segmentation).

    Dice = 2 * |P ∩ G| / (|P| + |G|)

    Parameters
    ----------
    prediction : np.ndarray
        Predicted binary mask.
    ground_truth : np.ndarray
        Ground truth binary mask.

    Returns
    -------
    float
        Dice score in [0, 1]. 1 = perfect overlap.
    """
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    intersection = np.sum(pred & gt)
    total = np.sum(pred) + np.sum(gt)

    if total == 0:
        return 1.0  # Both empty = perfect

    return float(2.0 * intersection / total)


def iou(prediction: np.ndarray,
        ground_truth: np.ndarray) -> float:
    """
    Intersection over Union (Jaccard Index).

    IoU = |P ∩ G| / |P ∪ G|

    Returns
    -------
    float
        IoU score in [0, 1].
    """
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    intersection = np.sum(pred & gt)
    union = np.sum(pred | gt)

    if union == 0:
        return 1.0

    return float(intersection / union)


def pixel_precision(prediction: np.ndarray,
                    ground_truth: np.ndarray) -> float:
    """
    Pixel-wise precision = TP / (TP + FP).

    How many predicted anomaly pixels are actually anomalous.
    """
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)

    if tp + fp == 0:
        return 1.0

    return float(tp / (tp + fp))


def pixel_recall(prediction: np.ndarray,
                 ground_truth: np.ndarray) -> float:
    """
    Pixel-wise recall = TP / (TP + FN).

    How many actual anomaly pixels are detected.
    """
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    tp = np.sum(pred & gt)
    fn = np.sum(~pred & gt)

    if tp + fn == 0:
        return 1.0

    return float(tp / (tp + fn))


def pixel_f1(prediction: np.ndarray,
             ground_truth: np.ndarray) -> float:
    """
    Pixel-wise F1 score = 2 * precision * recall / (precision + recall).
    """
    p = pixel_precision(prediction, ground_truth)
    r = pixel_recall(prediction, ground_truth)

    if p + r < 1e-10:
        return 0.0

    return float(2.0 * p * r / (p + r))


def confusion_matrix_binary(prediction: np.ndarray,
                            ground_truth: np.ndarray) -> dict:
    """
    Compute binary confusion matrix for segmentation masks.

    Returns
    -------
    dict
        {tp, fp, fn, tn, precision, recall, f1, dice, iou, accuracy}
    """
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & ~gt))
    fn = int(np.sum(~pred & gt))
    tn = int(np.sum(~pred & ~gt))

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'dice': float(dice_coefficient(prediction, ground_truth)),
        'iou': float(iou(prediction, ground_truth)),
        'accuracy': float(accuracy),
    }


# ── Enhancement Quality Metrics ──────────────────────────────────────────────

def contrast_improvement_ratio(original: np.ndarray,
                               enhanced: np.ndarray) -> float:
    """
    Contrast Improvement Ratio (CIR).

    Measures the change in standard deviation (proxy for contrast).

    Returns
    -------
    float
        CIR > 1 means contrast improved.
    """
    std_orig = np.std(original.astype(np.float64))
    std_enh = np.std(enhanced.astype(np.float64))

    if std_orig < 1e-10:
        return float('inf') if std_enh > 0 else 1.0

    return float(std_enh / std_orig)


def image_entropy(image: np.ndarray, n_bins: int = 256) -> float:
    """
    Shannon entropy of the image histogram.

    Higher entropy = more information content.
    Enhancement should increase entropy (more distinct temperature levels).

    Parameters
    ----------
    image : np.ndarray
        Grayscale image.
    n_bins : int
        Number of histogram bins.

    Returns
    -------
    float
        Entropy in bits.
    """
    img = image.astype(np.float64)
    mn, mx = img.min(), img.max()

    if mx - mn < 1e-10:
        return 0.0

    normalized = ((img - mn) / (mx - mn) * (n_bins - 1)).astype(int)
    hist = np.bincount(normalized.ravel(), minlength=n_bins)
    hist = hist.astype(np.float64)
    hist = hist / hist.sum()

    # Shannon entropy
    entropy = 0.0
    for p in hist:
        if p > 0:
            entropy -= p * np.log2(p)

    return float(entropy)


def gradient_magnitude_mean(image: np.ndarray) -> float:
    """
    Mean gradient magnitude — measures edge sharpness.

    Higher values = sharper edges (better enhancement).
    """
    img = image.astype(np.float64)
    gy = np.diff(img, axis=0, prepend=img[:1, :])
    gx = np.diff(img, axis=1, prepend=img[:, :1])
    grad = np.sqrt(gx ** 2 + gy ** 2)
    return float(np.mean(grad))


def evaluate_denoising(original: np.ndarray,
                       noisy: np.ndarray,
                       denoised: np.ndarray) -> dict:
    """
    Complete evaluation of a denoising operation.

    Parameters
    ----------
    original : np.ndarray
        Clean reference image.
    noisy : np.ndarray
        Image with noise.
    denoised : np.ndarray
        Result of denoising.

    Returns
    -------
    dict
        Metrics including PSNR, SSIM, CIR for both noisy and denoised,
        showing improvement.
    """
    return {
        'noisy': {
            'psnr': psnr(original, noisy),
            'ssim': ssim(original, noisy, window_size=7),
            'entropy': image_entropy(noisy),
        },
        'denoised': {
            'psnr': psnr(original, denoised),
            'ssim': ssim(original, denoised, window_size=7),
            'entropy': image_entropy(denoised),
        },
        'improvement': {
            'psnr_gain': psnr(original, denoised) - psnr(original, noisy),
            'ssim_gain': ssim(original, denoised, window_size=7) - ssim(original, noisy, window_size=7),
        },
    }


def evaluate_segmentation(prediction: np.ndarray,
                          ground_truth: np.ndarray) -> dict:
    """
    Complete evaluation of a segmentation result.

    Parameters
    ----------
    prediction : np.ndarray
        Predicted binary mask.
    ground_truth : np.ndarray
        Ground truth binary mask.

    Returns
    -------
    dict
        All segmentation metrics.
    """
    return confusion_matrix_binary(prediction, ground_truth)


def evaluate_enhancement(original: np.ndarray,
                         enhanced: np.ndarray) -> dict:
    """
    Evaluate an enhancement operation (CLAHE, normalization, etc.).

    Returns
    -------
    dict
        CIR, entropy change, gradient magnitude change.
    """
    return {
        'original': {
            'entropy': image_entropy(original),
            'contrast': float(np.std(original.astype(np.float64))),
            'gradient_mean': gradient_magnitude_mean(original),
        },
        'enhanced': {
            'entropy': image_entropy(enhanced),
            'contrast': float(np.std(enhanced.astype(np.float64))),
            'gradient_mean': gradient_magnitude_mean(enhanced),
        },
        'cir': contrast_improvement_ratio(original, enhanced),
        'entropy_gain': image_entropy(enhanced) - image_entropy(original),
    }


# ── Advanced Evaluation Metrics ──────────────────────────────────────────────
# Added to address audit: extend evaluation module

def hu_moments(mask: np.ndarray) -> np.ndarray:
    """
    Compute 7 Hu invariant moments for shape characterization.

    Hu moments are rotation-, scale-, and translation-invariant
    descriptors of binary shapes. Useful for comparing anomaly
    shapes across inspections.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask of a region.

    Returns
    -------
    np.ndarray (7,)
        Seven Hu moments (log-transformed for numerical stability).
    """
    binary = mask.astype(np.float64)
    h, w = binary.shape

    # Compute raw moments
    ys, xs = np.where(binary > 0)
    if len(ys) == 0:
        return np.zeros(7)

    m00 = float(len(ys))
    m10 = float(xs.sum())
    m01 = float(ys.sum())

    # Centroid
    cx = m10 / m00
    cy = m01 / m00

    # Central moments
    dx = xs - cx
    dy = ys - cy

    mu20 = np.sum(dx**2) / m00
    mu02 = np.sum(dy**2) / m00
    mu11 = np.sum(dx * dy) / m00
    mu30 = np.sum(dx**3) / m00
    mu03 = np.sum(dy**3) / m00
    mu21 = np.sum(dx**2 * dy) / m00
    mu12 = np.sum(dx * dy**2) / m00

    # Normalized central moments
    def eta(p, q, mu_pq):
        gamma = (p + q) / 2 + 1
        return mu_pq / (m00**gamma) if m00 > 0 else 0

    n20 = eta(2, 0, mu20)
    n02 = eta(0, 2, mu02)
    n11 = eta(1, 1, mu11)
    n30 = eta(3, 0, mu30)
    n03 = eta(0, 3, mu03)
    n21 = eta(2, 1, mu21)
    n12 = eta(1, 2, mu12)

    # 7 Hu moments
    h1 = n20 + n02
    h2 = (n20 - n02)**2 + 4*n11**2
    h3 = (n30 - 3*n12)**2 + (3*n21 - n03)**2
    h4 = (n30 + n12)**2 + (n21 + n03)**2
    h5 = ((n30 - 3*n12)*(n30 + n12)*((n30 + n12)**2 - 3*(n21 + n03)**2) +
          (3*n21 - n03)*(n21 + n03)*(3*(n30 + n12)**2 - (n21 + n03)**2))
    h6 = ((n20 - n02)*((n30 + n12)**2 - (n21 + n03)**2) +
          4*n11*(n30 + n12)*(n21 + n03))
    h7 = ((3*n21 - n03)*(n30 + n12)*((n30 + n12)**2 - 3*(n21 + n03)**2) -
          (n30 - 3*n12)*(n21 + n03)*(3*(n30 + n12)**2 - (n21 + n03)**2))

    moments = np.array([h1, h2, h3, h4, h5, h6, h7])

    # Log transform for numerical stability.
    # Clamp |moment| to minimum 1e-30 to avoid log(0) = -inf.
    # Truly-zero moments produce -300.0 as a sentinel value.
    abs_moments = np.abs(moments)
    abs_moments = np.maximum(abs_moments, 1e-30)
    log_moments = -np.sign(moments) * np.log10(abs_moments)

    return log_moments


def shape_descriptors(mask: np.ndarray) -> dict:
    """
    Compute shape descriptors for a binary region.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.

    Returns
    -------
    dict
        {area, perimeter, eccentricity, solidity, extent,
         compactness, equivalent_diameter}
    """
    binary = mask.astype(bool)
    ys, xs = np.where(binary)

    if len(ys) == 0:
        return {
            "area": 0, "perimeter": 0, "eccentricity": 0,
            "solidity": 0, "extent": 0, "compactness": 0,
            "equivalent_diameter": 0,
        }

    area = len(ys)

    # Perimeter (boundary pixels)
    h, w = binary.shape
    perimeter = 0
    for i in range(len(ys)):
        y, x = ys[i], xs[i]
        if y == 0 or y == h-1 or x == 0 or x == w-1:
            perimeter += 1
        else:
            for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                if not binary[y+dy, x+dx]:
                    perimeter += 1
                    break

    # Bounding box
    y_min, y_max = ys.min(), ys.max()
    x_min, x_max = xs.min(), xs.max()
    bbox_area = max((y_max - y_min + 1) * (x_max - x_min + 1), 1)

    # Eccentricity from second moments
    cx = xs.mean()
    cy = ys.mean()
    dx = xs - cx
    dy = ys - cy
    mu20 = np.sum(dx**2) / area
    mu02 = np.sum(dy**2) / area
    mu11 = np.sum(dx * dy) / area

    trace = mu20 + mu02
    det = mu20 * mu02 - mu11**2
    disc = max(trace**2 / 4 - det, 0)
    lam1 = trace / 2 + np.sqrt(disc)
    lam2 = max(trace / 2 - np.sqrt(disc), 1e-10)
    eccentricity = np.sqrt(1 - lam2 / max(lam1, 1e-10))

    # Compactness = 4π × area / perimeter²
    compactness = 4 * np.pi * area / max(perimeter**2, 1)

    # Equivalent diameter
    eq_diameter = np.sqrt(4 * area / np.pi)

    # Solidity = area / convex_area (approximate)
    # Simple approximation: convex hull area ≈ bbox_area * some factor
    solidity = area / bbox_area

    return {
        "area": area,
        "perimeter": perimeter,
        "eccentricity": round(float(eccentricity), 6),
        "solidity": round(float(solidity), 6),
        "extent": round(float(area / bbox_area), 6),
        "compactness": round(float(compactness), 6),
        "equivalent_diameter": round(float(eq_diameter), 2),
    }


def blob_thermal_stats(
    image: np.ndarray,
    mask: np.ndarray,
    baseline_temp: float = 25.0,
) -> dict:
    """
    Comprehensive thermal statistics for a blob/region.

    Parameters
    ----------
    image : np.ndarray
        Thermal image (temperature values or pixel intensities).
    mask : np.ndarray
        Binary mask of the region.
    baseline_temp : float
        Baseline/ambient temperature for delta-T calculation.

    Returns
    -------
    dict
        {mean_temp, max_temp, min_temp, std_temp, delta_t_max,
         delta_t_mean, gradient_max, hot_spot_fraction, centroid}
    """
    region = image[mask.astype(bool)]
    if len(region) == 0:
        return {k: 0.0 for k in [
            "mean_temp", "max_temp", "min_temp", "std_temp",
            "delta_t_max", "delta_t_mean", "gradient_max",
            "hot_spot_fraction",
        ]}

    ys, xs = np.where(mask.astype(bool))

    # Gradient within region
    img = image.astype(np.float64)
    gy = np.diff(img, axis=0, prepend=img[:1, :])
    gx = np.diff(img, axis=1, prepend=img[:, :1])
    grad = np.sqrt(gx**2 + gy**2)
    grad_region = grad[mask.astype(bool)]

    # Hot spot fraction (pixels > 90th percentile of region)
    p90 = np.percentile(region, 90)
    hot_fraction = float((region > p90).mean())

    return {
        "mean_temp": round(float(region.mean()), 2),
        "max_temp": round(float(region.max()), 2),
        "min_temp": round(float(region.min()), 2),
        "std_temp": round(float(region.std()), 4),
        "delta_t_max": round(float(region.max() - baseline_temp), 2),
        "delta_t_mean": round(float(region.mean() - baseline_temp), 2),
        "gradient_max": round(float(grad_region.max()), 4),
        "hot_spot_fraction": round(hot_fraction, 4),
        "centroid": (round(float(ys.mean()), 1), round(float(xs.mean()), 1)),
    }


def differential_histogram(
    image1: np.ndarray,
    image2: np.ndarray,
    n_bins: int = 100,
) -> dict:
    """
    Compute differential histogram between two images.

    Quantifies how the temperature distribution has changed between
    two inspections. Useful for trend analysis.

    Parameters
    ----------
    image1, image2 : np.ndarray
        Two thermal images to compare.
    n_bins : int
        Number of histogram bins.

    Returns
    -------
    dict
        {bins, hist1, hist2, difference, histogram_distance,
         mean_shift, distribution_change_score}
    """
    img1 = image1.astype(np.float64).ravel()
    img2 = image2.astype(np.float64).ravel()

    # Common range
    lo = min(img1.min(), img2.min())
    hi = max(img1.max(), img2.max())

    bins = np.linspace(lo, hi, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    h1, _ = np.histogram(img1, bins=bins, density=True)
    h2, _ = np.histogram(img2, bins=bins, density=True)

    diff = h2 - h1

    # Earth Mover's Distance (1D Wasserstein) approximation
    cum_diff = np.cumsum(diff) * (bins[1] - bins[0])
    emd = float(np.sum(np.abs(cum_diff)))

    # Mean shift
    mean_shift = float(img2.mean() - img1.mean())

    # Distribution change score (Bhattacharyya distance)
    bc = np.sum(np.sqrt(np.clip(h1, 0, None) * np.clip(h2, 0, None))) * (bins[1] - bins[0])
    bhattacharyya = -np.log(max(bc, 1e-10))

    return {
        "bins": centers.tolist(),
        "hist1": h1.tolist(),
        "hist2": h2.tolist(),
        "difference": diff.tolist(),
        "histogram_distance_emd": round(emd, 4),
        "mean_shift": round(mean_shift, 4),
        "bhattacharyya_distance": round(float(bhattacharyya), 4),
    }


def gmm_histogram_fit(
    image: np.ndarray,
    n_components: int = 3,
    n_iterations: int = 30,
) -> dict:
    """
    Fit a Gaussian Mixture Model to the image histogram.

    Models the temperature distribution as a mixture of Gaussians.
    Each component corresponds to a temperature population
    (background, equipment, anomaly).

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    n_components : int
        Number of Gaussian components.
    n_iterations : int
        EM iterations.

    Returns
    -------
    dict
        {means, stds, weights, bic, aic}
    """
    data = image.astype(np.float64).ravel()
    N = len(data)

    # Initialize
    sorted_data = np.sort(data)
    step = N // n_components
    means = np.array([sorted_data[i * step + step // 2] for i in range(n_components)])
    stds = np.full(n_components, data.std() / n_components)
    weights = np.ones(n_components) / n_components

    log_likelihood = 0.0

    for _ in range(n_iterations):
        # E-step
        resp = np.zeros((N, n_components))
        for k in range(n_components):
            resp[:, k] = weights[k] * np.exp(-0.5 * ((data - means[k]) / stds[k])**2) / (stds[k] * np.sqrt(2 * np.pi))

        total = resp.sum(axis=1, keepdims=True)
        total = np.clip(total, 1e-300, None)
        resp /= total

        # M-step
        Nk = resp.sum(axis=0)
        for k in range(n_components):
            if Nk[k] < 1:
                continue
            weights[k] = Nk[k] / N
            means[k] = (resp[:, k] * data).sum() / Nk[k]
            stds[k] = max(np.sqrt((resp[:, k] * (data - means[k])**2).sum() / Nk[k]), 1e-6)

        # Log-likelihood
        ll = np.sum(np.log(total.ravel()))
        log_likelihood = float(ll)

    # Model selection criteria
    n_params = 3 * n_components - 1
    bic = -2 * log_likelihood + n_params * np.log(N)
    aic = -2 * log_likelihood + 2 * n_params

    order = np.argsort(means)
    return {
        "means": [round(float(means[i]), 2) for i in order],
        "stds": [round(float(stds[i]), 4) for i in order],
        "weights": [round(float(weights[i]), 4) for i in order],
        "bic": round(float(bic), 2),
        "aic": round(float(aic), 2),
        "log_likelihood": round(log_likelihood, 2),
    }
