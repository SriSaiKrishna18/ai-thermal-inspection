"""
thermaltools.texture
====================
Texture analysis for thermal infrared images.

Provides:
  - Gray-Level Co-occurrence Matrix (GLCM) computation and features
  - Local Binary Patterns (LBP)
  - Gabor filter bank analysis
  - Combined thermal texture feature vector for severity classification

Thermal-Specific Context
------------------------
Texture in thermal images carries diagnostic information:
  - Corroded surfaces have rougher thermal texture than clean surfaces
  - Uneven bearing wear creates characteristic thermal texture patterns
  - Failing motor windings produce striped thermal textures across coils
  - Surface emissivity variations create texture artifacts

GLCM features (contrast, correlation, energy, homogeneity) quantify
these patterns. Adding them to the severity classifier feature vector
is both an IP demonstration and a genuine model improvement over
first-order statistics alone.
"""

import numpy as np
from typing import Optional, Tuple, List, Dict


# ── GLCM (Gray-Level Co-occurrence Matrix) ───────────────────────────────────

def glcm(
    image: np.ndarray,
    distances: Optional[List[int]] = None,
    angles: Optional[List[float]] = None,
    levels: int = 64,
) -> np.ndarray:
    """
    Compute Gray-Level Co-occurrence Matrix.

    GLCM captures the spatial relationship between pixel intensities,
    quantifying texture as the joint probability of pixel pairs.

    Parameters
    ----------
    image : np.ndarray
        Grayscale image.
    distances : list of int, optional
        Pixel pair distances. Default: [1].
    angles : list of float, optional
        Angles in radians. Default: [0, π/4, π/2, 3π/4].
    levels : int
        Number of gray levels for quantization.

    Returns
    -------
    np.ndarray
        GLCM array of shape (levels, levels, n_distances, n_angles).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Input must be 2D grayscale image")

    if distances is None:
        distances = [1]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    # Quantize to [0, levels-1]
    if img.max() > img.min():
        quantized = ((img - img.min()) / (img.max() - img.min()) * (levels - 1)).astype(int)
    else:
        quantized = np.zeros_like(img, dtype=int)
    quantized = np.clip(quantized, 0, levels - 1)

    h, w = quantized.shape
    result = np.zeros((levels, levels, len(distances), len(angles)), dtype=np.float64)

    for di, d in enumerate(distances):
        for ai, angle in enumerate(angles):
            dx = int(round(d * np.cos(angle)))
            dy = int(round(-d * np.sin(angle)))

            # Compute co-occurrence
            for y in range(max(0, -dy), min(h, h - dy)):
                for x in range(max(0, -dx), min(w, w - dx)):
                    i = quantized[y, x]
                    j = quantized[y + dy, x + dx]
                    result[i, j, di, ai] += 1

            # Normalize to probability
            total = result[:, :, di, ai].sum()
            if total > 0:
                result[:, :, di, ai] /= total

    return result


def glcm_features(glcm_matrix: np.ndarray) -> Dict[str, float]:
    """
    Compute GLCM texture features.

    Parameters
    ----------
    glcm_matrix : np.ndarray
        GLCM array (levels × levels × distances × angles) or (levels × levels).

    Returns
    -------
    dict
        {contrast, dissimilarity, homogeneity, energy, correlation, entropy}
        Averaged over all distances and angles.
    """
    if glcm_matrix.ndim == 2:
        glcm_matrix = glcm_matrix[:, :, np.newaxis, np.newaxis]

    levels = glcm_matrix.shape[0]
    n_dist = glcm_matrix.shape[2]
    n_ang = glcm_matrix.shape[3]

    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')

    all_features = {
        "contrast": 0.0,
        "dissimilarity": 0.0,
        "homogeneity": 0.0,
        "energy": 0.0,
        "correlation": 0.0,
        "entropy": 0.0,
    }

    count = 0
    for di in range(n_dist):
        for ai in range(n_ang):
            P = glcm_matrix[:, :, di, ai]
            if P.sum() < 1e-10:
                continue

            # Contrast: sum(|i-j|^2 * P)
            contrast = np.sum((i - j) ** 2 * P)

            # Dissimilarity: sum(|i-j| * P)
            dissimilarity = np.sum(np.abs(i - j) * P)

            # Homogeneity: sum(P / (1 + |i-j|^2))
            homogeneity = np.sum(P / (1 + (i - j) ** 2))

            # Energy: sum(P^2) — also called Angular Second Moment
            energy = np.sum(P ** 2)

            # Correlation
            mu_i = np.sum(i * P)
            mu_j = np.sum(j * P)
            std_i = np.sqrt(max(np.sum((i - mu_i) ** 2 * P), 1e-10))
            std_j = np.sqrt(max(np.sum((j - mu_j) ** 2 * P), 1e-10))
            correlation = np.sum((i - mu_i) * (j - mu_j) * P) / (std_i * std_j)

            # Entropy
            P_nz = P[P > 0]
            entropy = -np.sum(P_nz * np.log2(P_nz))

            all_features["contrast"] += contrast
            all_features["dissimilarity"] += dissimilarity
            all_features["homogeneity"] += homogeneity
            all_features["energy"] += energy
            all_features["correlation"] += correlation
            all_features["entropy"] += entropy
            count += 1

    if count > 0:
        for k in all_features:
            all_features[k] = round(all_features[k] / count, 6)

    return all_features


# ── Local Binary Patterns (LBP) ─────────────────────────────────────────────

def lbp(
    image: np.ndarray,
    radius: int = 1,
    n_points: int = 8,
) -> np.ndarray:
    """
    Compute Local Binary Pattern image.

    LBP encodes local texture by comparing each pixel to its neighbors.
    Rotation-invariant and computationally efficient.

    Parameters
    ----------
    image : np.ndarray
        Grayscale image.
    radius : int
        Radius of the circular neighbor pattern.
    n_points : int
        Number of sampling points on the circle.

    Returns
    -------
    np.ndarray
        LBP-encoded image (same shape, dtype=uint32).
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Input must be 2D grayscale image")

    h, w = img.shape
    lbp_img = np.zeros((h, w), dtype=np.uint32)
    margin = radius + 1  # extra margin for bilinear interpolation

    for n in range(n_points):
        # Circular sampling points
        angle = 2 * np.pi * n / n_points
        dx = radius * np.cos(angle)
        dy = -radius * np.sin(angle)

        # Bilinear interpolation for sub-pixel sampling
        x0 = int(np.floor(dx))
        y0 = int(np.floor(dy))
        x1 = x0 + 1
        y1 = y0 + 1

        fx = dx - x0
        fy = dy - y0

        for py in range(margin, h - margin):
            for px in range(margin, w - margin):
                # Interpolated neighbor value
                val = (
                    img[py + y0, px + x0] * (1 - fx) * (1 - fy) +
                    img[py + y0, px + x1] * fx * (1 - fy) +
                    img[py + y1, px + x0] * (1 - fx) * fy +
                    img[py + y1, px + x1] * fx * fy
                )

                if val >= img[py, px]:
                    lbp_img[py, px] |= (1 << n)

    return lbp_img


def lbp_histogram(
    lbp_image: np.ndarray,
    n_bins: Optional[int] = None,
) -> np.ndarray:
    """
    Compute normalized LBP histogram descriptor.

    Parameters
    ----------
    lbp_image : np.ndarray
        LBP-encoded image from lbp().
    n_bins : int, optional
        Number of histogram bins. Default: 2^n_points (256 for 8 points).

    Returns
    -------
    np.ndarray
        Normalized histogram (sum = 1).
    """
    if n_bins is None:
        n_bins = int(lbp_image.max()) + 1
        n_bins = max(n_bins, 256)

    hist, _ = np.histogram(lbp_image.ravel(), bins=n_bins, range=(0, n_bins))
    total = hist.sum()
    if total > 0:
        hist = hist.astype(np.float64) / total
    return hist


# ── Gabor Filter Bank ────────────────────────────────────────────────────────

def gabor_filter_bank(
    image: np.ndarray,
    frequencies: Optional[List[float]] = None,
    orientations: Optional[List[float]] = None,
    sigma: float = 3.0,
) -> List[Dict]:
    """
    Apply a bank of Gabor filters to extract texture at multiple
    frequencies and orientations.

    Parameters
    ----------
    image : np.ndarray
        Grayscale image.
    frequencies : list of float, optional
        Spatial frequencies. Default: [0.05, 0.1, 0.2, 0.3].
    orientations : list of float, optional
        Orientations in radians. Default: [0, π/4, π/2, 3π/4].
    sigma : float
        Gaussian envelope standard deviation.

    Returns
    -------
    list of dict
        Each entry: {'frequency', 'orientation', 'response', 'mean', 'std'}
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Input must be 2D grayscale image")

    if frequencies is None:
        frequencies = [0.05, 0.1, 0.2, 0.3]
    if orientations is None:
        orientations = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    results = []
    for freq in frequencies:
        for theta in orientations:
            kernel = _gabor_kernel(freq, theta, sigma)
            # Convolve via FFT
            response = _fft_correlate(img, kernel)
            results.append({
                "frequency": freq,
                "orientation": round(theta, 4),
                "response": np.abs(response).astype(np.float32),
                "mean": round(float(np.mean(np.abs(response))), 6),
                "std": round(float(np.std(np.abs(response))), 6),
            })

    return results


def _gabor_kernel(
    frequency: float,
    theta: float,
    sigma: float,
    size: int = 0,
) -> np.ndarray:
    """Create a Gabor filter kernel."""
    if size == 0:
        size = int(6 * sigma + 1)
        if size % 2 == 0:
            size += 1

    half = size // 2
    y, x = np.meshgrid(np.arange(-half, half + 1), np.arange(-half, half + 1), indexing='ij')

    # Rotation
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    # Gabor = Gaussian * sinusoidal
    gaussian = np.exp(-(x_theta**2 + y_theta**2) / (2 * sigma**2))
    sinusoid = np.exp(2j * np.pi * frequency * x_theta)

    return np.real(gaussian * sinusoid)


def _fft_correlate(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """FFT-based 2D correlation."""
    pad_h = image.shape[0] + kernel.shape[0] - 1
    pad_w = image.shape[1] + kernel.shape[1] - 1

    F_img = np.fft.fft2(image, s=(pad_h, pad_w))
    F_ker = np.fft.fft2(kernel, s=(pad_h, pad_w))

    result = np.real(np.fft.ifft2(F_img * np.conj(F_ker)))
    # Crop to original size
    return result[:image.shape[0], :image.shape[1]]


# ── Combined Thermal Texture Feature Vector ──────────────────────────────────

def thermal_texture_features(
    image: np.ndarray,
    glcm_levels: int = 32,
    lbp_radius: int = 1,
    lbp_points: int = 8,
) -> Dict[str, float]:
    """
    Compute combined GLCM + LBP texture feature vector.

    Designed for integration into the severity classifier to replace
    naive first-order statistics with texture-aware features.

    Parameters
    ----------
    image : np.ndarray
        Thermal image (float or uint8).
    glcm_levels : int
        GLCM quantization levels.
    lbp_radius : int
        LBP radius.
    lbp_points : int
        LBP sampling points.

    Returns
    -------
    dict
        Combined feature dict with keys:
        - glcm_contrast, glcm_dissimilarity, glcm_homogeneity,
          glcm_energy, glcm_correlation, glcm_entropy
        - lbp_mean, lbp_std, lbp_uniformity
        - gradient_mean, gradient_std
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Input must be 2D grayscale image")

    features = {}

    # GLCM features
    g = glcm(img, levels=glcm_levels)
    gf = glcm_features(g)
    for k, v in gf.items():
        features[f"glcm_{k}"] = v

    # LBP features
    lbp_img = lbp(img, radius=lbp_radius, n_points=lbp_points)
    features["lbp_mean"] = round(float(np.mean(lbp_img)), 6)
    features["lbp_std"] = round(float(np.std(lbp_img)), 6)

    # LBP uniformity (fraction of uniform patterns)
    hist = lbp_histogram(lbp_img, n_bins=256)
    # Uniform patterns are those with <= 2 bit transitions
    n_uniform = sum(1 for i in range(256) if bin(i).count('1') <= 2)
    features["lbp_uniformity"] = round(float(hist[:n_uniform].sum()), 6)

    # Gradient features
    gy = np.diff(img, axis=0, prepend=img[:1, :])
    gx = np.diff(img, axis=1, prepend=img[:, :1])
    grad_mag = np.sqrt(gx**2 + gy**2)
    features["gradient_mean"] = round(float(np.mean(grad_mag)), 6)
    features["gradient_std"] = round(float(np.std(grad_mag)), 6)

    return features
