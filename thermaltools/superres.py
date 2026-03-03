"""
thermaltools.superres
=====================
Super-resolution methods for thermal infrared images.

Provides:
  - Bicubic interpolation (baseline)
  - Fourier-domain interpolation (sinc interpolation via spectral zero-padding)
  - Iterative Back-Projection (IBP) super-resolution

Naming Note (Audit Round 2)
--------------------------
``fourier_interpolation()`` was previously named ``fft_super_resolution()``.
Renamed because spectral zero-padding is exact sinc interpolation — it does
NOT recover spatial frequencies beyond the Nyquist limit of the input.
True super-resolution implies recovering absent frequencies, which this
method does not do. The old name is retained as a deprecated alias.

Thermal-Specific Context
------------------------
Thermal cameras have significantly lower resolution than visible cameras
(160×120 to 640×512 typical). Super-resolution is particularly valuable
for thermal inspection where sub-pixel temperature detail is needed to
localize defects precisely.

Unlike deep learning SR (requires training data), these classical methods
work with any thermal image and provide mathematically principled upscaling.
"""

import numpy as np
from typing import Optional


def bicubic_upscale(
    image: np.ndarray,
    scale_factor: int = 2,
) -> np.ndarray:
    """
    Bicubic interpolation super-resolution (baseline).

    Provides smooth upscaling that preserves thermal gradients
    better than nearest-neighbor or bilinear interpolation.

    Parameters
    ----------
    image : np.ndarray
        Input thermal image.
    scale_factor : int
        Upscaling factor (2, 3, or 4).

    Returns
    -------
    np.ndarray
        Upscaled image (H×scale, W×scale).
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    new_h, new_w = h * scale_factor, w * scale_factor

    # Create output grid
    result = np.zeros((new_h, new_w), dtype=np.float64)

    for y_out in range(new_h):
        for x_out in range(new_w):
            # Map back to input coordinates
            y_in = y_out / scale_factor
            x_in = x_out / scale_factor

            y0 = int(np.floor(y_in))
            x0 = int(np.floor(x_in))

            fy = y_in - y0
            fx = x_in - x0

            val = 0.0
            for j in range(-1, 3):
                for i in range(-1, 3):
                    yi = np.clip(y0 + j, 0, h - 1)
                    xi = np.clip(x0 + i, 0, w - 1)
                    val += img[yi, xi] * _cubic_weight(j - fy) * _cubic_weight(i - fx)

            result[y_out, x_out] = val

    return result.astype(np.float32)


def _cubic_weight(t: float, a: float = -0.5) -> float:
    """Mitchell-Netravali bicubic kernel."""
    t = abs(t)
    if t <= 1:
        return (a + 2) * t**3 - (a + 3) * t**2 + 1
    elif t <= 2:
        return a * t**3 - 5*a * t**2 + 8*a * t - 4*a
    return 0.0


def fourier_interpolation(
    image: np.ndarray,
    scale_factor: int = 2,
) -> np.ndarray:
    """
    Fourier-domain exact interpolation via spectral zero-padding.

    This is Shannon-Whittaker sinc interpolation implemented in the
    frequency domain. It preserves all existing frequency content and
    adds no artifacts, but does NOT recover spatial frequencies beyond
    the Nyquist limit of the original image.

    This is NOT super-resolution — it does not add new information.
    It is mathematically equivalent to ideal sinc interpolation, which
    bicubic interpolation approximates. The advantage over bicubic is
    exactness: no kernel approximation error.

    Parameters
    ----------
    image : np.ndarray
        Input thermal image.
    scale_factor : int
        Upscaling factor.

    Returns
    -------
    np.ndarray
        Upscaled image (same information, more pixels).
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    new_h, new_w = h * scale_factor, w * scale_factor

    # Forward FFT
    F = np.fft.fftshift(np.fft.fft2(img))

    # Create zero-padded spectrum
    F_padded = np.zeros((new_h, new_w), dtype=complex)

    # Place original spectrum in center
    y_offset = (new_h - h) // 2
    x_offset = (new_w - w) // 2
    F_padded[y_offset:y_offset + h, x_offset:x_offset + w] = F

    # Inverse FFT with scaling
    result = np.real(np.fft.ifft2(np.fft.ifftshift(F_padded)))
    result *= scale_factor ** 2  # Energy normalization

    return result.astype(np.float32)


# Deprecated alias — kept for backwards compatibility
fft_super_resolution = fourier_interpolation


def iterative_back_projection(
    image: np.ndarray,
    scale_factor: int = 2,
    iterations: int = 20,
    blur_sigma: float = 1.0,
) -> np.ndarray:
    """
    Iterative Back-Projection (IBP) super-resolution.

    Starts with a bicubic upscaled estimate, then iteratively:
    1. Simulates the downsampling process (blur + decimate)
    2. Computes the residual error vs. the original low-res image
    3. Back-projects the error to refine the high-res estimate

    Converges to a high-res image whose downsampled version matches
    the original low-res image perfectly.

    Parameters
    ----------
    image : np.ndarray
        Input low-resolution thermal image.
    scale_factor : int
        Upscaling factor.
    iterations : int
        Number of IBP iterations. 10-30 is typical.
    blur_sigma : float
        Sigma for the degradation model blur kernel.

    Returns
    -------
    np.ndarray
        Super-resolved image.
    """
    from scipy.ndimage import gaussian_filter

    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    new_h, new_w = h * scale_factor, w * scale_factor

    # Initial estimate: FFT-based upscale (better starting point than bicubic)
    estimate = fourier_interpolation(img, scale_factor).astype(np.float64)

    for _ in range(iterations):
        # Simulate degradation: blur + downsample
        blurred = gaussian_filter(estimate, sigma=blur_sigma)
        downsampled = blurred[::scale_factor, ::scale_factor]

        # Compute residual in low-res space
        residual = img - downsampled[:h, :w]

        # Back-project residual to high-res (upsample and blur)
        residual_hr = np.zeros((new_h, new_w), dtype=np.float64)
        residual_hr[::scale_factor, ::scale_factor][:h, :w] = residual
        residual_hr = gaussian_filter(residual_hr, sigma=blur_sigma) * scale_factor**2

        # Update estimate
        estimate += residual_hr

    return estimate.astype(np.float32)


def evaluate_super_resolution(
    original_hr: np.ndarray,
    super_resolved: np.ndarray,
) -> dict:
    """
    Evaluate super-resolution quality.

    Parameters
    ----------
    original_hr : np.ndarray
        Ground truth high-resolution image.
    super_resolved : np.ndarray
        Super-resolved result.

    Returns
    -------
    dict
        {psnr, gradient_ratio, edge_density_ratio}
    """
    from thermaltools.evaluation import psnr as eval_psnr

    # Crop to matching size
    h = min(original_hr.shape[0], super_resolved.shape[0])
    w = min(original_hr.shape[1], super_resolved.shape[1])
    ref = original_hr[:h, :w].astype(np.float64)
    sr = super_resolved[:h, :w].astype(np.float64)

    # PSNR
    p = eval_psnr(ref, sr)

    # Gradient preservation ratio
    gy_ref = np.diff(ref, axis=0, prepend=ref[:1, :])
    gx_ref = np.diff(ref, axis=1, prepend=ref[:, :1])
    grad_ref = np.sqrt(gx_ref**2 + gy_ref**2)

    gy_sr = np.diff(sr, axis=0, prepend=sr[:1, :])
    gx_sr = np.diff(sr, axis=1, prepend=sr[:, :1])
    grad_sr = np.sqrt(gx_sr**2 + gy_sr**2)

    grad_ratio = float(grad_sr.mean() / max(grad_ref.mean(), 1e-10))

    # Edge density ratio
    edge_ref = (grad_ref > np.percentile(grad_ref, 90)).mean()
    edge_sr = (grad_sr > np.percentile(grad_sr, 90)).mean()
    edge_ratio = float(edge_sr / max(edge_ref, 1e-10))

    return {
        "psnr": round(p, 2),
        "gradient_ratio": round(grad_ratio, 4),
        "edge_density_ratio": round(edge_ratio, 4),
    }
