"""
thermaltools — Standalone thermal & infrared image processing library.

Modules:
    radiometric   : Raw sensor → temperature conversion (Planck's law)
    emissivity    : Material emissivity lookup & per-pixel correction
    preprocessing : Denoising, normalization, CLAHE, augmentations
    colormap      : False-color palette mapping & visualization
    frequency     : FFT analysis, FPN detection, notch/band-pass filtering
    segmentation  : Otsu, adaptive threshold, region growing, watershed, SLIC, GMM
    morphology    : Erosion, dilation, opening, closing, skeletonization, reconstruction
    evaluation    : PSNR, SSIM, Dice, IoU, Hu moments, shape descriptors
    restoration   : Wiener/RL deconvolution, PSF estimation, dead pixel inpainting
    wavelet       : DWT decomposition, pyramids, multi-scale anomaly detection
    registration  : Feature extraction, homography, template matching, change detection
    texture       : GLCM, LBP, Gabor filters, thermal texture features
    motion        : Optical flow, frame differencing, background subtraction
    superres      : Bicubic, FFT, IBP super-resolution
"""

__version__ = "0.3.0"
__author__ = "ThermalGuard AI"

from thermaltools.radiometric import (
    FLIRCalibration,
    raw_to_kelvin,
    raw_to_celsius,
    kelvin_to_celsius,
    kelvin_to_fahrenheit,
    compensate_ambient,
    generate_synthetic_thermal,
    SyntheticSceneConfig,
    extract_flir_raw_thermal,
    auto_calibrate,
    detect_calibration_mode,
)
from thermaltools.emissivity import (
    EmissivityTable,
    get_emissivity,
    correct_emissivity,
    build_emissivity_map,
)
from thermaltools.preprocessing import (
    denoise_thermal,
    normalize,
    apply_clahe,
    augment_thermal,
)
from thermaltools.colormap import (
    ThermalPalette,
    apply_colormap,
    apply_colormap_rgb,
    generate_scale_bar,
    overlay_thermal,
)
from thermaltools.frequency import (
    compute_fft,
    compute_power_spectrum,
    compute_magnitude_spectrum,
    detect_fpn,
    remove_fpn,
    notch_filter,
    bandpass_filter,
    lowpass_filter,
    highpass_filter,
    spectral_energy_profile,
    directional_filter,
    adaptive_cutoff_estimation,
    gabor_frequency_analysis,
)
from thermaltools.segmentation import (
    otsu_threshold,
    multi_otsu,
    adaptive_threshold,
    region_growing,
    watershed_thermal,
    connected_components,
    component_stats,
    mean_shift_segmentation,
    active_contours,
    slic_superpixels,
    gmm_segmentation,
    emissivity_corrected_threshold,
)
from thermaltools.morphology import (
    disk_element,
    cross_element,
    rect_element,
    erode,
    dilate,
    opening,
    closing,
    morphological_gradient,
    tophat,
    bottomhat,
    detect_blobs,
    cleanup_mask,
    hit_or_miss,
    skeletonize,
    geodesic_dilation,
    morphological_reconstruction,
)
from thermaltools.evaluation import (
    psnr,
    ssim,
    ssim_map,
    dice_coefficient,
    iou,
    pixel_precision,
    pixel_recall,
    pixel_f1,
    confusion_matrix_binary,
    contrast_improvement_ratio,
    image_entropy,
    evaluate_denoising,
    evaluate_segmentation,
    evaluate_enhancement,
    hu_moments,
    shape_descriptors,
    blob_thermal_stats,
    differential_histogram,
    gmm_histogram_fit,
)

# New modules — imported separately to avoid import errors if
# optional dependencies (scipy, etc.) are missing
try:
    from thermaltools.restoration import (
        gaussian_psf,
        estimate_psf,
        wiener_deconvolution,
        richardson_lucy,
        inpaint_dead_pixels,
        detect_dead_pixels,
        temporal_average,
        kalman_denoise,
    )
except ImportError:
    pass

try:
    from thermaltools.wavelet import (
        wavelet_decompose,
        wavelet_reconstruct,
        wavelet_denoise,
        gaussian_pyramid,
        laplacian_pyramid,
        multiscale_anomaly_detect,
    )
except ImportError:
    pass

try:
    from thermaltools.registration import (
        extract_features,
        match_features,
        estimate_homography,
        register_images,
        template_match,
        change_detection,
    )
except ImportError:
    pass

try:
    from thermaltools.texture import (
        glcm,
        glcm_features,
        lbp,
        lbp_histogram,
        gabor_filter_bank,
        thermal_texture_features,
    )
except ImportError:
    pass

try:
    from thermaltools.motion import (
        frame_difference,
        lucas_kanade,
        dense_optical_flow,
        thermal_flow_magnitude,
        background_subtraction,
    )
except ImportError:
    pass

try:
    from thermaltools.superres import (
        bicubic_upscale,
        fft_super_resolution,
        iterative_back_projection,
        evaluate_super_resolution,
    )
except ImportError:
    pass
