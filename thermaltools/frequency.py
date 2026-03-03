"""
thermaltools.frequency
======================
Frequency domain analysis for thermal infrared images.

Provides:
  - 2D FFT power spectrum computation and visualization
  - Fixed-pattern noise (FPN) detection in frequency domain
  - Notch filtering to remove structured noise
  - Band-pass filtering for multi-scale thermal analysis
  - Spectral energy distribution analysis

Thermal-specific relevance:
  Thermal cameras exhibit fixed-pattern noise (FPN) from non-uniform
  detector response. This appears as vertical/horizontal stripes in the
  spatial domain and as distinct peaks along axes in the frequency domain.
  FFT-based analysis and filtering is the standard approach to characterize
  and remove FPN without destroying real thermal features.
"""

import numpy as np
from typing import Optional, Tuple


def compute_fft(image: np.ndarray) -> np.ndarray:
    """
    Compute the 2D FFT of a thermal image, shifted so DC is at center.

    Parameters
    ----------
    image : np.ndarray
        Grayscale thermal image (HxW), float or uint8.

    Returns
    -------
    np.ndarray
        Complex-valued 2D FFT with DC at center (same shape as input).
    """
    img = image.astype(np.float64)
    return np.fft.fftshift(np.fft.fft2(img))


def compute_power_spectrum(image: np.ndarray,
                           log_scale: bool = True) -> np.ndarray:
    """
    Compute the power spectrum (magnitude squared) of a thermal image.

    Parameters
    ----------
    image : np.ndarray
        Grayscale thermal image.
    log_scale : bool
        If True, return log(1 + |F|^2) for better visualization.

    Returns
    -------
    np.ndarray
        Power spectrum, same shape as input. Normalized to [0, 1].
    """
    fft = compute_fft(image)
    magnitude = np.abs(fft) ** 2

    if log_scale:
        magnitude = np.log1p(magnitude)

    # Normalize to [0, 1]
    mn, mx = magnitude.min(), magnitude.max()
    if mx - mn > 0:
        magnitude = (magnitude - mn) / (mx - mn)

    return magnitude.astype(np.float32)


def compute_magnitude_spectrum(image: np.ndarray,
                                log_scale: bool = True) -> np.ndarray:
    """
    Compute the magnitude spectrum |F(u,v)| of a thermal image.

    Parameters
    ----------
    image : np.ndarray
        Grayscale thermal image.
    log_scale : bool
        If True, return log(1 + |F|) for visualization.

    Returns
    -------
    np.ndarray
        Magnitude spectrum normalized to [0, 1].
    """
    fft = compute_fft(image)
    magnitude = np.abs(fft)

    if log_scale:
        magnitude = np.log1p(magnitude)

    mn, mx = magnitude.min(), magnitude.max()
    if mx - mn > 0:
        magnitude = (magnitude - mn) / (mx - mn)

    return magnitude.astype(np.float32)


def compute_phase_spectrum(image: np.ndarray) -> np.ndarray:
    """
    Compute the phase spectrum angle(F(u,v)) of a thermal image.

    Returns
    -------
    np.ndarray
        Phase angles in radians, range [-pi, pi].
    """
    fft = compute_fft(image)
    return np.angle(fft).astype(np.float32)


def detect_fpn(image: np.ndarray,
               axis: str = "both",
               threshold_sigma: float = 3.0) -> dict:
    """
    Detect fixed-pattern noise (FPN) in the frequency domain.

    FPN manifests as peaks along the horizontal axis (column FPN) or
    vertical axis (row FPN) in the FFT magnitude spectrum.

    Parameters
    ----------
    image : np.ndarray
        Thermal image to analyze.
    axis : str
        Which FPN to detect: 'vertical', 'horizontal', or 'both'.
    threshold_sigma : float
        Number of standard deviations above mean to flag as FPN.

    Returns
    -------
    dict
        {
            'has_fpn': bool,
            'vertical_fpn': bool,        # column striping
            'horizontal_fpn': bool,       # row striping
            'vertical_peaks': list,       # frequencies with FPN
            'horizontal_peaks': list,
            'fpn_strength': float,        # 0-1 severity estimate
        }
    """
    fft = compute_fft(image)
    magnitude = np.abs(fft)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    result = {
        'has_fpn': False,
        'vertical_fpn': False,
        'horizontal_fpn': False,
        'vertical_peaks': [],
        'horizontal_peaks': [],
        'fpn_strength': 0.0,
    }

    # Analyze horizontal axis (row in FFT = vertical FPN / column stripes)
    if axis in ('vertical', 'both'):
        h_profile = magnitude[cy, :]
        # Exclude DC and nearby
        h_profile_nodc = h_profile.copy()
        dc_radius = max(3, w // 50)
        h_profile_nodc[cx - dc_radius:cx + dc_radius] = 0

        mean_h = np.mean(h_profile_nodc[h_profile_nodc > 0])
        std_h = np.std(h_profile_nodc[h_profile_nodc > 0])

        if std_h > 0:
            peaks = np.where(h_profile_nodc > mean_h + threshold_sigma * std_h)[0]
            if len(peaks) > 0:
                result['vertical_fpn'] = True
                result['vertical_peaks'] = peaks.tolist()

    # Analyze vertical axis (column in FFT = horizontal FPN / row stripes)
    if axis in ('horizontal', 'both'):
        v_profile = magnitude[:, cx]
        v_profile_nodc = v_profile.copy()
        dc_radius = max(3, h // 50)
        v_profile_nodc[cy - dc_radius:cy + dc_radius] = 0

        mean_v = np.mean(v_profile_nodc[v_profile_nodc > 0])
        std_v = np.std(v_profile_nodc[v_profile_nodc > 0])

        if std_v > 0:
            peaks = np.where(v_profile_nodc > mean_v + threshold_sigma * std_v)[0]
            if len(peaks) > 0:
                result['horizontal_fpn'] = True
                result['horizontal_peaks'] = peaks.tolist()

    result['has_fpn'] = result['vertical_fpn'] or result['horizontal_fpn']

    # Estimate FPN strength as ratio of axial energy to total energy
    total_energy = np.sum(magnitude ** 2)
    axial_energy = (np.sum(magnitude[cy, :] ** 2) +
                    np.sum(magnitude[:, cx] ** 2))
    if total_energy > 0:
        result['fpn_strength'] = float(np.clip(axial_energy / total_energy, 0, 1))

    return result


def notch_filter(image: np.ndarray,
                 frequencies: list,
                 radius: int = 5,
                 axis: str = "both") -> np.ndarray:
    """
    Apply a notch filter to remove specific frequency components (FPN).

    Parameters
    ----------
    image : np.ndarray
        Input thermal image.
    frequencies : list of int
        Pixel positions in FFT to notch out. If empty, auto-detects FPN.
    radius : int
        Radius of each notch (in frequency pixels).
    axis : str
        'vertical' = notch along horizontal FFT axis,
        'horizontal' = notch along vertical FFT axis,
        'both' = notch along both axes.

    Returns
    -------
    np.ndarray
        Filtered image with FPN removed, same dtype as input.
    """
    original_dtype = image.dtype
    fft = compute_fft(image)
    h, w = fft.shape
    cy, cx = h // 2, w // 2

    # Auto-detect if no frequencies given
    if not frequencies:
        fpn = detect_fpn(image, axis=axis)
        frequencies = fpn.get('vertical_peaks', []) + fpn.get('horizontal_peaks', [])

    # Create notch mask
    mask = np.ones_like(fft, dtype=np.float64)

    for freq in frequencies:
        if axis in ('vertical', 'both'):
            # Notch along horizontal axis of FFT
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dy * dy + dx * dx <= radius * radius:
                        y, x = cy + dy, freq + dx
                        if 0 <= y < h and 0 <= x < w:
                            mask[y, x] = 0.0

        if axis in ('horizontal', 'both'):
            # Notch along vertical axis of FFT
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dy * dy + dx * dx <= radius * radius:
                        y, x = freq + dy, cx + dx
                        if 0 <= y < h and 0 <= x < w:
                            mask[y, x] = 0.0

    # Apply mask and inverse FFT
    filtered_fft = fft * mask
    result = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_fft)))

    if np.issubdtype(original_dtype, np.integer):
        result = np.clip(result, 0, 255).astype(original_dtype)

    return result.astype(np.float32)


def remove_fpn(image: np.ndarray,
               threshold_sigma: float = 3.0,
               notch_radius: int = 5) -> np.ndarray:
    """
    Automatic fixed-pattern noise removal pipeline.

    Detects FPN peaks in the frequency domain and applies notch filtering.

    Parameters
    ----------
    image : np.ndarray
        Thermal image with potential FPN.
    threshold_sigma : float
        Detection sensitivity (lower = more aggressive).
    notch_radius : int
        Size of notch filter in frequency space.

    Returns
    -------
    np.ndarray
        De-striped thermal image.
    """
    fpn_info = detect_fpn(image, threshold_sigma=threshold_sigma)

    if not fpn_info['has_fpn']:
        return image.copy().astype(np.float32)

    all_freqs = fpn_info['vertical_peaks'] + fpn_info['horizontal_peaks']
    return notch_filter(image, all_freqs, radius=notch_radius)


def bandpass_filter(image: np.ndarray,
                    low_cutoff: float = 0.05,
                    high_cutoff: float = 0.5) -> np.ndarray:
    """
    Apply a band-pass filter to isolate specific spatial frequency content.

    Useful for separating coarse temperature gradients (low freq) from
    fine anomaly details (high freq).

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    low_cutoff : float
        Low frequency cutoff as fraction of max frequency (0-1).
    high_cutoff : float
        High frequency cutoff as fraction of max frequency (0-1).

    Returns
    -------
    np.ndarray
        Band-pass filtered image.
    """
    fft = compute_fft(image)
    h, w = fft.shape
    cy, cx = h // 2, w // 2

    # Create distance matrix from center
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2)
    norm_dist = dist / max_dist

    # Gaussian band-pass (smooth transitions)
    sigma = 0.1
    low_pass = np.exp(-0.5 * ((norm_dist - low_cutoff) / sigma) ** 2)
    high_pass = 1 - np.exp(-0.5 * ((norm_dist - high_cutoff) / sigma) ** 2)

    # Simple sharp band-pass
    mask = ((norm_dist >= low_cutoff) & (norm_dist <= high_cutoff)).astype(np.float64)

    filtered = fft * mask
    result = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))
    return result.astype(np.float32)


def lowpass_filter(image: np.ndarray, cutoff: float = 0.3) -> np.ndarray:
    """
    Ideal low-pass filter — retains coarse thermal gradients.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    cutoff : float
        Cutoff frequency as fraction of max (0-1).

    Returns
    -------
    np.ndarray
        Low-frequency component.
    """
    fft = compute_fft(image)
    h, w = fft.shape
    cy, cx = h // 2, w // 2

    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2)

    mask = (dist / max_dist <= cutoff).astype(np.float64)

    filtered = fft * mask
    return np.real(np.fft.ifft2(np.fft.ifftshift(filtered))).astype(np.float32)


def highpass_filter(image: np.ndarray, cutoff: float = 0.1) -> np.ndarray:
    """
    Ideal high-pass filter — isolates sharp thermal boundaries.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    cutoff : float
        Cutoff frequency as fraction of max (0-1).

    Returns
    -------
    np.ndarray
        High-frequency component (edges, fine detail, noise).
    """
    fft = compute_fft(image)
    h, w = fft.shape
    cy, cx = h // 2, w // 2

    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2)

    mask = (dist / max_dist >= cutoff).astype(np.float64)

    filtered = fft * mask
    return np.real(np.fft.ifft2(np.fft.ifftshift(filtered))).astype(np.float32)


def spectral_energy_profile(image: np.ndarray,
                            n_bins: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute radial spectral energy distribution.

    Shows how energy is distributed across spatial frequencies.
    Thermal images typically have most energy at low frequencies
    (smooth temperature gradients); anomalies add mid/high frequency content.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    n_bins : int
        Number of radial frequency bins.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (frequencies, energy) — 1D arrays of length n_bins.
    """
    fft = compute_fft(image)
    magnitude = np.abs(fft) ** 2
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_dist = np.sqrt(cx ** 2 + cy ** 2)
    norm_dist = dist / max_dist

    # Bin edges
    bins = np.linspace(0, 1, n_bins + 1)
    energy = np.zeros(n_bins, dtype=np.float64)
    frequencies = (bins[:-1] + bins[1:]) / 2

    for i in range(n_bins):
        mask = (norm_dist >= bins[i]) & (norm_dist < bins[i + 1])
        if np.any(mask):
            energy[i] = np.mean(magnitude[mask])

    # Normalize
    if energy.max() > 0:
        energy = energy / energy.max()

    return frequencies.astype(np.float32), energy.astype(np.float32)


# ── Advanced Frequency Analysis ──────────────────────────────────────────────
# Added to address audit: extend frequency module

def directional_filter(
    image: np.ndarray,
    angle: float = 0.0,
    bandwidth: float = 15.0,
) -> np.ndarray:
    """
    Directional frequency filter — isolates features at specific orientations.

    Useful for detecting linear thermal features like pipe runs,
    cable trays, or winding patterns that manifest as directional
    energy in the frequency domain.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    angle : float
        Center angle in degrees (0 = horizontal, 90 = vertical).
    bandwidth : float
        Angular bandwidth in degrees.

    Returns
    -------
    np.ndarray
        Filtered image containing only the directional component.
    """
    fft = compute_fft(image)
    h, w = fft.shape
    cy, cx = h // 2, w // 2

    Y, X = np.ogrid[:h, :w]
    theta = np.degrees(np.arctan2(Y - cy, X - cx))

    # Create angular mask (accounting for symmetry)
    angle_diff1 = np.abs(theta - angle)
    angle_diff2 = np.abs(theta - (angle + 180))
    angle_diff3 = np.abs(theta - (angle - 180))
    min_diff = np.minimum(np.minimum(angle_diff1, angle_diff2), angle_diff3)

    mask = np.exp(-0.5 * (min_diff / bandwidth) ** 2)

    # Don't filter DC
    dc_radius = 3
    Y2, X2 = np.ogrid[:h, :w]
    dc_dist = np.sqrt((X2 - cx) ** 2 + (Y2 - cy) ** 2)
    mask[dc_dist < dc_radius] = 1.0

    filtered = fft * mask
    return np.real(np.fft.ifft2(np.fft.ifftshift(filtered))).astype(np.float32)


def adaptive_cutoff_estimation(
    image: np.ndarray,
    energy_threshold: float = 0.95,
    n_bins: int = 100,
) -> dict:
    """
    Data-driven frequency cutoff estimation.

    Instead of using arbitrary cutoff values, estimates the optimal
    cutoff from the spectral energy distribution. The cutoff is the
    frequency at which the cumulative energy reaches the threshold.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    energy_threshold : float
        Fraction of total energy to retain (0-1). Default 0.95 = keep 95%.
    n_bins : int
        Number of radial frequency bins.

    Returns
    -------
    dict
        {
            'cutoff_frequency': float (0-1 normalized),
            'energy_retained': float,
            'spectral_knee': float (frequency where curvature is maximum),
            'noise_floor_frequency': float,
        }
    """
    frequencies, energy = spectral_energy_profile(image, n_bins)

    # Cumulative energy
    cum_energy = np.cumsum(energy)
    total = cum_energy[-1]
    if total < 1e-10:
        return {
            "cutoff_frequency": 1.0,
            "energy_retained": 0.0,
            "spectral_knee": 0.5,
            "noise_floor_frequency": 1.0,
        }

    cum_normalized = cum_energy / total

    # Find cutoff where cumulative energy reaches threshold
    cutoff_idx = np.searchsorted(cum_normalized, energy_threshold)
    cutoff_freq = float(frequencies[min(cutoff_idx, len(frequencies) - 1)])

    # Find spectral knee (maximum curvature)
    if len(energy) > 4:
        # Smooth energy for derivative
        smoothed = np.convolve(energy, np.ones(5) / 5, mode='same')
        # Second derivative
        d2 = np.diff(np.diff(smoothed))
        knee_idx = np.argmax(np.abs(d2)) + 1
        knee_freq = float(frequencies[min(knee_idx, len(frequencies) - 1)])
    else:
        knee_freq = cutoff_freq

    # Noise floor: where energy drops below 1% of peak
    noise_mask = energy < 0.01 * energy.max()
    if noise_mask.any():
        noise_idx = np.argmax(noise_mask)
        noise_freq = float(frequencies[noise_idx])
    else:
        noise_freq = 1.0

    return {
        "cutoff_frequency": round(cutoff_freq, 4),
        "energy_retained": round(float(cum_normalized[min(cutoff_idx, len(cum_normalized) - 1)]), 4),
        "spectral_knee": round(knee_freq, 4),
        "noise_floor_frequency": round(noise_freq, 4),
    }


def gabor_frequency_analysis(
    image: np.ndarray,
    n_orientations: int = 8,
    frequencies: Optional[list] = None,
) -> dict:
    """
    Gabor filter bank frequency analysis.

    Decomposes the image into oriented frequency bands using Gabor filters.
    Delegates to ``thermaltools.texture.gabor_filter_bank()`` for the actual
    Gabor convolution, then aggregates responses into orientation/frequency
    energy profiles.

    Parameters
    ----------
    image : np.ndarray
        Thermal image.
    n_orientations : int
        Number of orientations to sample.
    frequencies : list of float, optional
        Spatial frequencies to analyze. Default: [0.05, 0.1, 0.2, 0.4].

    Returns
    -------
    dict
        {
            'dominant_orientation': float (degrees),
            'dominant_frequency': float,
            'orientation_energy': list,  # energy per orientation
            'frequency_energy': list,    # energy per frequency
            'anisotropy': float,         # 0=isotropic, 1=strongly directional
        }
    """
    if frequencies is None:
        frequencies = [0.05, 0.1, 0.2, 0.4]

    orientations = np.linspace(0, np.pi, n_orientations, endpoint=False)

    # Delegate to texture.gabor_filter_bank for the actual convolution
    from thermaltools.texture import gabor_filter_bank
    responses = gabor_filter_bank(
        image,
        frequencies=frequencies,
        orientations=list(orientations),
    )

    # Build energy matrix from responses
    energy_matrix = np.zeros((len(frequencies), n_orientations))
    for resp in responses:
        fi = frequencies.index(resp["frequency"])
        oi = int(np.argmin(np.abs(orientations - resp["orientation"])))
        energy_matrix[fi, oi] = np.sum(resp["response"].astype(np.float64) ** 2)

    # Aggregate
    orientation_energy = energy_matrix.sum(axis=0)
    frequency_energy = energy_matrix.sum(axis=1)

    # Dominant orientation
    dom_ori_idx = np.argmax(orientation_energy)
    dom_orientation = float(np.degrees(orientations[dom_ori_idx]))

    # Dominant frequency
    dom_freq_idx = np.argmax(frequency_energy)
    dom_frequency = frequencies[dom_freq_idx]

    # Anisotropy: how directional is the energy distribution
    if orientation_energy.sum() > 0:
        norm_energy = orientation_energy / orientation_energy.sum()
        anisotropy = 1.0 - (np.min(norm_energy) / np.max(norm_energy))
    else:
        anisotropy = 0.0

    return {
        "dominant_orientation": round(dom_orientation, 2),
        "dominant_frequency": round(dom_frequency, 4),
        "orientation_energy": [round(float(e), 4) for e in orientation_energy],
        "frequency_energy": [round(float(e), 4) for e in frequency_energy],
        "anisotropy": round(float(anisotropy), 4),
    }
