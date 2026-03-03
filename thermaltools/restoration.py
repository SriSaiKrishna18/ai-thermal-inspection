"""
thermaltools.restoration
========================
Image restoration for thermal infrared images.

Provides:
  - Wiener deconvolution for thermal bloom (PSF) correction
  - Richardson-Lucy iterative deconvolution
  - Blind PSF estimation from edge profiles
  - Dead pixel inpainting (biharmonic)
  - Multi-frame temporal averaging
  - Kalman filter for temporal noise reduction (requires video frames)

Thermal-Specific Context
------------------------
IR lenses have a measurable point spread function (PSF) causing "bloom" —
a halo of apparent heat spreading outward from hot spots. This makes hot
regions appear larger than they physically are, causing overestimation of
affected area. Deconvolution corrects this artifact.

Dead pixels are sensor elements that always read the same value regardless
of scene temperature. FLIR cameras ship with bad pixel maps; software
inpainting corrects these without hardware NUC.

Note: kalman_denoise requires sequential video frames. When used with
single-image datasets (e.g., FLIR ADAS v2), it is validated on synthetic
sequences only.
"""

import numpy as np
from typing import Optional, Tuple


# ── PSF / Point Spread Function ──────────────────────────────────────────────

def gaussian_psf(size: int = 15, sigma: float = 2.0) -> np.ndarray:
    """
    Generate a Gaussian Point Spread Function.

    Common model for thermal camera lens blur / bloom.

    Parameters
    ----------
    size : int
        Kernel size (odd number).
    sigma : float
        Standard deviation of the Gaussian.

    Returns
    -------
    np.ndarray
        Normalized PSF kernel.
    """
    size = size if size % 2 == 1 else size + 1
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return (kernel / kernel.sum()).astype(np.float64)


def estimate_psf(
    image: np.ndarray,
    method: str = "edge",
    psf_size: int = 15,
) -> np.ndarray:
    """
    Blind PSF estimation from image content.

    Parameters
    ----------
    image : np.ndarray
        Thermal image (grayscale float).
    method : str
        Estimation method:
        - "edge": estimates sigma from average edge width
        - "autocorrelation": estimates from autocorrelation peak width
    psf_size : int
        Size of the output PSF kernel.

    Returns
    -------
    np.ndarray
        Estimated PSF kernel.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Input must be 2D grayscale image")

    if method == "edge":
        # Estimate sigma from Sobel edge width
        # Compute gradient magnitude
        gy = np.diff(img, axis=0, prepend=img[:1, :])
        gx = np.diff(img, axis=1, prepend=img[:, :1])
        grad_mag = np.sqrt(gx**2 + gy**2)

        # Find strong edges (top 5% of gradient)
        threshold = np.percentile(grad_mag, 95)
        strong_edges = grad_mag > threshold

        if strong_edges.sum() < 10:
            # Not enough edges — use default
            return gaussian_psf(psf_size, sigma=2.0)

        # Estimate edge width from gradient profile
        # Average gradient at edge pixels vs neighbors
        edge_vals = grad_mag[strong_edges]
        sigma_est = max(1.0, np.std(edge_vals) / np.mean(edge_vals) * 3.0)
        sigma_est = min(sigma_est, psf_size / 3.0)

    elif method == "autocorrelation":
        # Estimate from autocorrelation width
        f = np.fft.fft2(img)
        ac = np.abs(np.fft.ifft2(f * np.conj(f)))
        ac = np.fft.fftshift(ac)
        ac = ac / ac.max()

        cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
        # Measure width at half-maximum along center row
        row = ac[cy, :]
        half_max = 0.5
        above = np.where(row > half_max)[0]
        if len(above) > 1:
            fwhm = above[-1] - above[0]
            sigma_est = max(1.0, fwhm / (2 * np.sqrt(2 * np.log(2))))
        else:
            sigma_est = 2.0
    else:
        raise ValueError(f"Unknown method: {method}. Use 'edge' or 'autocorrelation'")

    return gaussian_psf(psf_size, sigma=sigma_est)


# ── Deconvolution ────────────────────────────────────────────────────────────

def wiener_deconvolution(
    image: np.ndarray,
    psf: np.ndarray,
    snr: float = 30.0,
) -> np.ndarray:
    """
    Wiener deconvolution for thermal bloom correction.

    Inverts the PSF convolution in the frequency domain with noise
    regularization (Wiener filter). Reduces bloom artifacts around
    hot spots without amplifying noise.

    Parameters
    ----------
    image : np.ndarray
        Blurred thermal image.
    psf : np.ndarray
        Estimated point spread function.
    snr : float
        Signal-to-noise ratio estimate. Higher = more aggressive
        deconvolution (less smoothing). Typical: 10-50.

    Returns
    -------
    np.ndarray
        Deconvolved image (same shape as input).
    """
    img = np.asarray(image, dtype=np.float64)
    psf_padded = np.zeros_like(img)
    py, px = psf.shape
    psf_padded[:py, :px] = psf
    # Center the PSF
    psf_padded = np.roll(psf_padded, -(py // 2), axis=0)
    psf_padded = np.roll(psf_padded, -(px // 2), axis=1)

    H = np.fft.fft2(psf_padded)
    G = np.fft.fft2(img)

    # Wiener filter: H* / (|H|^2 + 1/SNR)
    H_conj = np.conj(H)
    nsr = 1.0 / max(snr, 1e-10)
    W = H_conj / (np.abs(H)**2 + nsr)

    result = np.real(np.fft.ifft2(G * W))
    return result.astype(np.float32)


def richardson_lucy(
    image: np.ndarray,
    psf: np.ndarray,
    iterations: int = 15,
    clip: bool = True,
) -> np.ndarray:
    """
    Richardson-Lucy iterative deconvolution.

    Non-linear, positivity-preserving deconvolution algorithm.
    Particularly well-suited for Poisson noise (common in photon-
    counting IR sensors) and avoids ringing artifacts.

    Parameters
    ----------
    image : np.ndarray
        Blurred thermal image (must be positive).
    psf : np.ndarray
        Point spread function.
    iterations : int
        Number of RL iterations (10-50 typical).
    clip : bool
        If True, clip output to input range.

    Returns
    -------
    np.ndarray
        Deconvolved image (same shape).
    """
    img = np.asarray(image, dtype=np.float64)
    img = np.clip(img, 1e-10, None)  # RL requires positive values
    psf = np.asarray(psf, dtype=np.float64)
    psf = psf / psf.sum()

    # PSF and its transpose (flipped)
    psf_mirror = psf[::-1, ::-1]

    estimate = img.copy()

    for _ in range(iterations):
        # Convolve estimate with PSF (using FFT for speed)
        est_padded = np.zeros_like(img)
        conv = _fft_convolve2d(estimate, psf, img.shape)
        conv = np.clip(conv, 1e-10, None)

        ratio = img / conv
        correction = _fft_convolve2d(ratio, psf_mirror, img.shape)
        estimate = estimate * correction
        estimate = np.clip(estimate, 1e-10, None)

    if clip:
        estimate = np.clip(estimate, img.min(), img.max())

    return estimate.astype(np.float32)


def _fft_convolve2d(a: np.ndarray, b: np.ndarray, shape: tuple) -> np.ndarray:
    """FFT-based 2D convolution helper."""
    fa = np.fft.fft2(a, s=shape)
    # Pad kernel to image size
    b_padded = np.zeros(shape, dtype=np.float64)
    by, bx = b.shape
    b_padded[:by, :bx] = b
    b_padded = np.roll(b_padded, -(by // 2), axis=0)
    b_padded = np.roll(b_padded, -(bx // 2), axis=1)
    fb = np.fft.fft2(b_padded)
    return np.real(np.fft.ifft2(fa * fb))


# ── Inpainting ───────────────────────────────────────────────────────────────

def inpaint_dead_pixels(
    image: np.ndarray,
    dead_pixel_map: np.ndarray,
    method: str = "biharmonic",
    radius: int = 2,
) -> np.ndarray:
    """
    Inpaint dead/defective pixels in a thermal image.

    Dead pixels are sensor elements that always read the same value.
    This function replaces them using interpolation from surrounding pixels.

    Parameters
    ----------
    image : np.ndarray
        Thermal image with dead pixels.
    dead_pixel_map : np.ndarray
        Boolean mask where True = dead pixel.
    method : str
        Inpainting method:
        - "biharmonic": biharmonic spline interpolation (smooth)
        - "mean": replace with local mean
        - "median": replace with local median
    radius : int
        Neighborhood radius for mean/median methods.

    Returns
    -------
    np.ndarray
        Image with dead pixels replaced.
    """
    img = np.asarray(image, dtype=np.float64).copy()
    mask = np.asarray(dead_pixel_map, dtype=bool)

    if not mask.any():
        return img.astype(np.float32)

    if method == "biharmonic":
        # Iterative diffusion-based inpainting
        # Solve Laplace equation: ∇²u = 0 at dead pixel locations
        result = img.copy()
        for _ in range(50):  # iterations for convergence
            # Average of 4 neighbors (Laplace kernel)
            padded = np.pad(result, 1, mode='edge')
            neighbors = (
                padded[:-2, 1:-1] +  # up
                padded[2:, 1:-1] +   # down
                padded[1:-1, :-2] +  # left
                padded[1:-1, 2:]     # right
            ) / 4.0
            result[mask] = neighbors[mask]
        return result.astype(np.float32)

    elif method == "mean":
        from scipy.ndimage import uniform_filter
        local_mean = uniform_filter(img, size=2 * radius + 1)
        img[mask] = local_mean[mask]
        return img.astype(np.float32)

    elif method == "median":
        from scipy.ndimage import median_filter
        local_median = median_filter(img, size=2 * radius + 1)
        img[mask] = local_median[mask]
        return img.astype(np.float32)

    else:
        raise ValueError(f"Unknown method: {method}")


def detect_dead_pixels(
    image: np.ndarray,
    threshold_std: float = 5.0,
    temp_min: float = -80.0,
    temp_max: float = 500.0,
) -> np.ndarray:
    """
    Automatically detect dead/stuck pixels in a thermal image.

    Uses a two-pass approach:
    1. Physical plausibility: any value outside [temp_min, temp_max]
       is flagged immediately (no industrial equipment reaches 500C
       or goes below -80C).
    2. Local outlier detection: uses MEDIAN filter (not mean) to avoid
       the problem where extreme outliers inflate their own local stats.
       Deviation is measured as |pixel - local_median| / local_MAD,
       where MAD (median absolute deviation) is robust to outliers.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    threshold_std : float
        Number of robust standard deviations to consider a pixel dead.
    temp_min : float
        Minimum physically plausible temperature (C). Default -80.
    temp_max : float
        Maximum physically plausible temperature (C). Default 500.

    Returns
    -------
    np.ndarray
        Boolean mask where True = suspected dead pixel.
    """
    from scipy.ndimage import median_filter

    img = np.asarray(image, dtype=np.float64)

    # Pass 1: Physical plausibility check
    implausible = (img > temp_max) | (img < temp_min)

    # Pass 2: Local outlier detection with median (robust to outliers)
    local_median = median_filter(img, size=5)
    abs_deviation = np.abs(img - local_median)
    # MAD = median absolute deviation (robust sigma estimate)
    local_mad = median_filter(abs_deviation, size=5)
    local_mad = np.clip(local_mad, 1e-10, None)
    # Deviation in robust standard deviations (MAD * 1.4826 ~ sigma)
    robust_deviation = abs_deviation / (local_mad * 1.4826)

    statistical_outlier = robust_deviation > threshold_std

    return implausible | statistical_outlier


# ── Temporal Noise Reduction ─────────────────────────────────────────────────

def temporal_average(
    frames: list,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Multi-frame temporal averaging for noise reduction.

    Averages multiple frames of the same scene to reduce temporal
    noise (NETD). Optionally uses exponential weighting to favor
    more recent frames.

    Parameters
    ----------
    frames : list of np.ndarray
        Sequence of aligned thermal frames (same shape).
    weights : np.ndarray, optional
        Per-frame weights. If None, uniform averaging.

    Returns
    -------
    np.ndarray
        Averaged frame with reduced noise.
    """
    if not frames:
        raise ValueError("At least one frame required")

    frames_arr = np.stack([np.asarray(f, dtype=np.float64) for f in frames])

    if weights is None:
        return np.mean(frames_arr, axis=0).astype(np.float32)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        weighted = np.einsum('i,ijk->jk', w, frames_arr)
        return weighted.astype(np.float32)


def kalman_denoise(
    frames: list,
    process_noise: float = 0.01,
    measurement_noise: float = 0.1,
) -> list:
    """
    Kalman filter for per-pixel temporal noise reduction.

    Models each pixel's temperature as a state with process noise
    and measurement noise. Produces smoothed temperature estimates
    by optimally combining predictions with observations.

    NOTE: Requires sequential video frames. Validated on synthetic
    sequences when used with single-image datasets.

    Parameters
    ----------
    frames : list of np.ndarray
        Temporal sequence of thermal frames (aligned, same shape).
    process_noise : float
        Expected temperature change per frame (Q parameter).
    measurement_noise : float
        Sensor noise variance (R parameter).

    Returns
    -------
    list of np.ndarray
        Kalman-filtered frame sequence.
    """
    if len(frames) < 2:
        return [np.asarray(f, dtype=np.float32) for f in frames]

    shape = frames[0].shape
    # State: per-pixel temperature estimate
    x = np.asarray(frames[0], dtype=np.float64)
    # Error covariance
    P = np.ones(shape, dtype=np.float64) * measurement_noise

    Q = process_noise  # process noise
    R = measurement_noise  # measurement noise

    filtered = [x.astype(np.float32)]

    for frame in frames[1:]:
        z = np.asarray(frame, dtype=np.float64)

        # Predict
        x_pred = x  # constant model: temperature doesn't change
        P_pred = P + Q

        # Update
        K = P_pred / (P_pred + R)  # Kalman gain
        x = x_pred + K * (z - x_pred)
        P = (1 - K) * P_pred

        filtered.append(x.astype(np.float32))

    return filtered
