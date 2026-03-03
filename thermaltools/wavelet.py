"""
thermaltools.wavelet
====================
Multi-scale analysis for thermal infrared images.

Provides:
  - 2D Discrete Wavelet Transform (DWT) decomposition and reconstruction
  - Wavelet denoising via BayesShrink / VisuShrink
  - Gaussian and Laplacian image pyramids
  - Multi-scale anomaly detection via detail coefficient analysis

Thermal-Specific Context
------------------------
Thermal images contain signals at multiple spatial scales:
  - Low frequency: ambient temperature field, slow gradients
  - Mid frequency: component boundaries, anomaly signatures
  - High frequency: sensor noise, fine texture

Wavelet decomposition naturally separates these, enabling:
  - Better denoising than spatial-only methods (respects multi-scale structure)
  - Anomaly detection at specific scales (bearing = fine, motor winding = coarse)
  - Background subtraction via approximation coefficient removal
"""

import numpy as np
from typing import Optional, Tuple, List


# ── 2D Discrete Wavelet Transform ────────────────────────────────────────────

def _haar_filters():
    """Return Haar wavelet low-pass and high-pass filters."""
    lo = np.array([1, 1]) / np.sqrt(2)
    hi = np.array([1, -1]) / np.sqrt(2)
    return lo, hi


def _db2_filters():
    """Return Daubechies-2 wavelet filters."""
    c = np.sqrt(3)
    lo = np.array([1 + c, 3 + c, 3 - c, 1 - c]) / (4 * np.sqrt(2))
    hi = np.array([1 - c, -(3 - c), 3 + c, -(1 + c)]) / (4 * np.sqrt(2))
    return lo, hi


def _get_filters(wavelet: str = "haar"):
    """Get wavelet filter pair by name."""
    wavelets = {
        "haar": _haar_filters,
        "db1": _haar_filters,
        "db2": _db2_filters,
    }
    if wavelet not in wavelets:
        raise ValueError(f"Supported wavelets: {list(wavelets.keys())}")
    return wavelets[wavelet]()


def _convolve_downsample(signal: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Convolve 1D and downsample by 2."""
    n = len(signal)
    f = len(filt)
    padded = np.pad(signal, (f - 1, f - 1), mode='reflect')
    out = np.convolve(padded, filt, mode='valid')
    # Downsample by 2
    return out[::2][:((n + 1) // 2)]


def _upsample_convolve(signal: np.ndarray, filt: np.ndarray, target_len: int) -> np.ndarray:
    """Upsample by 2 and convolve."""
    upsampled = np.zeros(len(signal) * 2, dtype=np.float64)
    upsampled[::2] = signal
    f = len(filt)
    padded = np.pad(upsampled, (f - 1, f - 1), mode='reflect')
    out = np.convolve(padded, filt, mode='valid')
    return out[:target_len]


def wavelet_decompose(
    image: np.ndarray,
    wavelet: str = "haar",
    levels: int = 3,
) -> list:
    """
    2D Discrete Wavelet Transform decomposition.

    Decomposes a thermal image into approximation and detail coefficients
    at multiple resolution levels.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale thermal image.
    wavelet : str
        Wavelet family: 'haar' (db1), 'db2'.
    levels : int
        Number of decomposition levels (1-5).

    Returns
    -------
    list
        [cA_n, (cH_n, cV_n, cD_n), ..., (cH_1, cV_1, cD_1)]
        where:
        - cA_n: approximation at level n (coarsest)
        - cH: horizontal detail (vertical edges)
        - cV: vertical detail (horizontal edges)
        - cD: diagonal detail
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Input must be 2D grayscale image")

    lo, hi = _get_filters(wavelet)
    coeffs = []
    current = img

    for _ in range(levels):
        h, w = current.shape

        # Apply filters along rows
        rows_lo = np.zeros((h, (w + 1) // 2), dtype=np.float64)
        rows_hi = np.zeros((h, (w + 1) // 2), dtype=np.float64)
        for i in range(h):
            rows_lo[i] = _convolve_downsample(current[i], lo)
            rows_hi[i] = _convolve_downsample(current[i], hi)

        h2 = (h + 1) // 2
        w2 = rows_lo.shape[1]

        # Apply filters along columns
        cA = np.zeros((h2, w2), dtype=np.float64)
        cH = np.zeros((h2, w2), dtype=np.float64)
        cV = np.zeros((h2, w2), dtype=np.float64)
        cD = np.zeros((h2, w2), dtype=np.float64)

        for j in range(w2):
            cA[:, j] = _convolve_downsample(rows_lo[:, j], lo)
            cH[:, j] = _convolve_downsample(rows_lo[:, j], hi)
            cV[:, j] = _convolve_downsample(rows_hi[:, j], lo)
            cD[:, j] = _convolve_downsample(rows_hi[:, j], hi)

        coeffs.append((cH, cV, cD))
        current = cA

    coeffs.reverse()
    return [current] + coeffs


def wavelet_reconstruct(
    coeffs: list,
    wavelet: str = "haar",
) -> np.ndarray:
    """
    Inverse 2D Discrete Wavelet Transform.

    Parameters
    ----------
    coeffs : list
        Wavelet coefficients from wavelet_decompose().
    wavelet : str
        Must match the wavelet used for decomposition.

    Returns
    -------
    np.ndarray
        Reconstructed image.
    """
    lo, hi = _get_filters(wavelet)
    # Reconstruction filters (reversed)
    lo_r = lo[::-1]
    hi_r = hi[::-1]

    current = coeffs[0]  # coarsest approximation

    for cH, cV, cD in coeffs[1:]:
        h2, w2 = cH.shape
        target_h = h2 * 2
        target_w = w2 * 2

        # Reconstruct along columns first
        rows_lo = np.zeros((target_h, w2), dtype=np.float64)
        rows_hi = np.zeros((target_h, w2), dtype=np.float64)

        for j in range(w2):
            rows_lo[:, j] = (_upsample_convolve(current[:, j], lo_r, target_h) +
                            _upsample_convolve(cH[:, j], hi_r, target_h))
            rows_hi[:, j] = (_upsample_convolve(cV[:, j], lo_r, target_h) +
                            _upsample_convolve(cD[:, j], hi_r, target_h))

        # Reconstruct along rows
        current = np.zeros((target_h, target_w), dtype=np.float64)
        for i in range(target_h):
            current[i] = (_upsample_convolve(rows_lo[i], lo_r, target_w) +
                         _upsample_convolve(rows_hi[i], hi_r, target_w))

    return current.astype(np.float32)


def wavelet_denoise(
    image: np.ndarray,
    wavelet: str = "haar",
    levels: int = 3,
    threshold_method: str = "bayes",
    threshold_mode: str = "soft",
) -> np.ndarray:
    """
    Wavelet-based denoising via coefficient shrinkage.

    More principled than spatial NLM because it respects the multi-scale
    structure of the signal. Anomalies in specific frequency bands are
    preserved while noise across all bands is suppressed.

    Parameters
    ----------
    image : np.ndarray
        Noisy thermal image.
    wavelet : str
        Wavelet family.
    levels : int
        Decomposition levels.
    threshold_method : str
        - "visu": VisuShrink (universal threshold = σ√(2 log N))
        - "bayes": BayesShrink (adaptive per-subband)
    threshold_mode : str
        - "soft": soft thresholding (shrinkage)
        - "hard": hard thresholding (kill-or-keep)

    Returns
    -------
    np.ndarray
        Denoised image.
    """
    coeffs = wavelet_decompose(image, wavelet, levels)

    # Estimate noise from finest detail level (HH subband)
    finest_detail = coeffs[-1][2]  # diagonal detail at finest level
    sigma_noise = np.median(np.abs(finest_detail)) / 0.6745

    denoised_coeffs = [coeffs[0]]  # keep approximation untouched

    for level_idx, (cH, cV, cD) in enumerate(coeffs[1:], 1):
        new_details = []
        for detail in [cH, cV, cD]:
            if threshold_method == "visu":
                N = detail.size
                threshold = sigma_noise * np.sqrt(2 * np.log(max(N, 1)))
            elif threshold_method == "bayes":
                sigma_detail = max(np.std(detail), 1e-10)
                sigma_signal = max(np.sqrt(max(sigma_detail**2 - sigma_noise**2, 0)), 1e-10)
                threshold = sigma_noise**2 / sigma_signal
            else:
                raise ValueError(f"Unknown threshold_method: {threshold_method}")

            if threshold_mode == "soft":
                shrunk = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0)
            elif threshold_mode == "hard":
                shrunk = detail * (np.abs(detail) > threshold)
            else:
                raise ValueError(f"Unknown threshold_mode: {threshold_mode}")

            new_details.append(shrunk)

        denoised_coeffs.append(tuple(new_details))

    return wavelet_reconstruct(denoised_coeffs, wavelet)


# ── Image Pyramids ───────────────────────────────────────────────────────────

def gaussian_pyramid(
    image: np.ndarray,
    levels: int = 4,
) -> List[np.ndarray]:
    """
    Build a Gaussian image pyramid.

    Each level is a smoothed and downsampled version of the previous.

    Parameters
    ----------
    image : np.ndarray
        Input thermal image.
    levels : int
        Number of pyramid levels (including original).

    Returns
    -------
    list of np.ndarray
        [original, level1, level2, ...] — each half the size of the previous.
    """
    from scipy.ndimage import gaussian_filter

    img = np.asarray(image, dtype=np.float64)
    pyramid = [img.astype(np.float32)]

    current = img
    for _ in range(levels - 1):
        # Smooth with Gaussian
        smoothed = gaussian_filter(current, sigma=1.0)
        # Downsample by 2
        downsampled = smoothed[::2, ::2]
        pyramid.append(downsampled.astype(np.float32))
        current = downsampled

    return pyramid


def laplacian_pyramid(
    image: np.ndarray,
    levels: int = 4,
) -> List[np.ndarray]:
    """
    Build a Laplacian image pyramid.

    Each level contains the residual (detail) between consecutive
    Gaussian pyramid levels. The coarsest level is the final Gaussian.

    Parameters
    ----------
    image : np.ndarray
        Input thermal image.
    levels : int
        Number of pyramid levels.

    Returns
    -------
    list of np.ndarray
        [detail_0, detail_1, ..., coarsest_approximation]
        Detail images contain spatial frequencies lost at each downsampling.
    """
    from scipy.ndimage import gaussian_filter

    gauss = gaussian_pyramid(image, levels)
    laplacian = []

    for i in range(len(gauss) - 1):
        # Upsample the next level to match current
        upsampled = np.repeat(np.repeat(gauss[i + 1], 2, axis=0), 2, axis=1)
        # Crop to match (in case of odd dimensions)
        h, w = gauss[i].shape
        upsampled = upsampled[:h, :w]
        # Smooth the upsampled
        upsampled = gaussian_filter(upsampled.astype(np.float64), sigma=1.0)
        # Residual = current - upsampled(next)
        residual = gauss[i].astype(np.float64) - upsampled
        laplacian.append(residual.astype(np.float32))

    # Coarsest level is just the Gaussian
    laplacian.append(gauss[-1])
    return laplacian


# ── Multi-Scale Anomaly Detection ────────────────────────────────────────────

def multiscale_anomaly_detect(
    image: np.ndarray,
    wavelet: str = "haar",
    levels: int = 3,
    threshold_sigma: float = 3.0,
) -> dict:
    """
    Detect thermal anomalies at multiple spatial scales.

    Anomalies at different scales correspond to different failure modes:
    - Fine scale (level 1): small point defects (loose connections, sparks)
    - Medium scale (level 2): bearing hot spots, component failures
    - Coarse scale (level 3): diffuse heating (motor winding degradation)

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    wavelet : str
        Wavelet family.
    levels : int
        Decomposition levels.
    threshold_sigma : float
        Number of standard deviations for anomaly detection.

    Returns
    -------
    dict
        {
            'per_level': [
                {
                    'level': int,
                    'scale_description': str,
                    'anomaly_energy': float,
                    'total_energy': float,
                    'anomaly_ratio': float,
                    'has_anomaly': bool,
                },
                ...
            ],
            'overall_anomaly_score': float,  # 0-1
            'dominant_anomaly_scale': int or None,
        }
    """
    coeffs = wavelet_decompose(image, wavelet, levels)

    scale_descriptions = [
        "Fine (point defects, connections)",
        "Medium (component failures, bearings)",
        "Coarse (diffuse heating, winding degradation)",
        "Very coarse (panel-wide thermal patterns)",
        "Global (facility-level gradients)",
    ]

    per_level = []
    for i, (cH, cV, cD) in enumerate(coeffs[1:], 1):
        # Combine detail energies
        detail_energy = np.sqrt(cH**2 + cV**2 + cD**2)
        total_energy = float(np.sum(detail_energy**2))

        # Threshold for anomaly
        mean_e = np.mean(detail_energy)
        std_e = np.std(detail_energy)
        threshold = mean_e + threshold_sigma * std_e

        anomaly_pixels = detail_energy > threshold
        anomaly_energy = float(np.sum(detail_energy[anomaly_pixels]**2))

        ratio = anomaly_energy / max(total_energy, 1e-10)
        has_anomaly = ratio > 0.1  # more than 10% energy in anomalous regions

        desc = scale_descriptions[min(i - 1, len(scale_descriptions) - 1)]

        per_level.append({
            "level": i,
            "scale_description": desc,
            "anomaly_energy": round(anomaly_energy, 4),
            "total_energy": round(total_energy, 4),
            "anomaly_ratio": round(ratio, 4),
            "has_anomaly": has_anomaly,
        })

    # Overall score
    ratios = [p["anomaly_ratio"] for p in per_level]
    overall = max(ratios) if ratios else 0.0

    dominant = None
    if ratios:
        max_idx = np.argmax(ratios)
        if ratios[max_idx] > 0.1:
            dominant = per_level[max_idx]["level"]

    return {
        "per_level": per_level,
        "overall_anomaly_score": round(overall, 4),
        "dominant_anomaly_scale": dominant,
    }
