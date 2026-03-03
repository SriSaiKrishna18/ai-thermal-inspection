"""
Tests for the 4 new thermaltools IP modules:
  - frequency (FFT, FPN, notch filter)
  - segmentation (Otsu, adaptive, region growing, watershed)
  - morphology (erosion, dilation, opening, closing, blobs)
  - evaluation (PSNR, SSIM, Dice, IoU, precision/recall)
"""

import numpy as np
import pytest
from thermaltools import frequency, segmentation, morphology, evaluation


# ── Test Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def thermal_image():
    """Simulated 64x64 thermal image with hot spot."""
    np.random.seed(42)
    img = np.random.rand(64, 64).astype(np.float32) * 50 + 100  # 100-150
    # Add a hot spot in center
    img[25:40, 25:40] = 200 + np.random.rand(15, 15) * 30
    return img


@pytest.fixture
def binary_mask():
    """Simple binary mask with a blob."""
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:45, 20:45] = True
    mask[22:43, 22:43] = True  # solid interior
    return mask


@pytest.fixture
def fpn_image():
    """Thermal image with simulated column-stripe FPN."""
    np.random.seed(42)
    img = np.random.rand(64, 64).astype(np.float32) * 100 + 100
    # Add periodic vertical stripes (column FPN)
    for col in range(0, 64, 4):
        img[:, col] += 30
    return img


# ── Frequency Module Tests ────────────────────────────────────────────────────

class TestFrequency:
    def test_fft_shape(self, thermal_image):
        fft = frequency.compute_fft(thermal_image)
        assert fft.shape == thermal_image.shape
        assert np.iscomplexobj(fft)

    def test_power_spectrum_range(self, thermal_image):
        ps = frequency.compute_power_spectrum(thermal_image, log_scale=True)
        assert ps.shape == thermal_image.shape
        assert ps.min() >= 0 and ps.max() <= 1.0

    def test_magnitude_spectrum(self, thermal_image):
        ms = frequency.compute_magnitude_spectrum(thermal_image)
        assert ms.min() >= 0 and ms.max() <= 1.0

    def test_phase_spectrum(self, thermal_image):
        phase = frequency.compute_phase_spectrum(thermal_image)
        assert phase.shape == thermal_image.shape
        assert phase.min() >= -np.pi and phase.max() <= np.pi

    def test_fpn_detection(self, fpn_image):
        result = frequency.detect_fpn(fpn_image)
        assert isinstance(result, dict)
        assert 'has_fpn' in result
        assert 'fpn_strength' in result
        assert 0 <= result['fpn_strength'] <= 1

    def test_remove_fpn(self, fpn_image):
        cleaned = frequency.remove_fpn(fpn_image)
        assert cleaned.shape == fpn_image.shape

    def test_notch_filter(self, thermal_image):
        filtered = frequency.notch_filter(thermal_image, [10, 20], radius=3)
        assert filtered.shape == thermal_image.shape

    def test_bandpass_filter(self, thermal_image):
        bp = frequency.bandpass_filter(thermal_image, 0.1, 0.5)
        assert bp.shape == thermal_image.shape

    def test_lowpass_highpass(self, thermal_image):
        lp = frequency.lowpass_filter(thermal_image, 0.3)
        hp = frequency.highpass_filter(thermal_image, 0.3)
        assert lp.shape == thermal_image.shape
        assert hp.shape == thermal_image.shape

    def test_spectral_energy_profile(self, thermal_image):
        freqs, energy = frequency.spectral_energy_profile(thermal_image, n_bins=20)
        assert len(freqs) == 20
        assert len(energy) == 20
        assert energy.max() <= 1.0


# ── Segmentation Module Tests ─────────────────────────────────────────────────

class TestSegmentation:
    def test_otsu_threshold(self, thermal_image):
        thresh, mask = segmentation.otsu_threshold(thermal_image)
        assert isinstance(thresh, float)
        assert mask.dtype == bool
        assert mask.shape == thermal_image.shape
        # Hot spot should be above threshold
        assert mask[30, 30]

    def test_multi_otsu_3class(self, thermal_image):
        thresholds, labels = segmentation.multi_otsu(thermal_image, n_classes=3)
        assert len(thresholds) == 2
        assert labels.shape == thermal_image.shape
        assert set(labels.ravel()).issubset({0, 1, 2})

    def test_multi_otsu_2class(self, thermal_image):
        thresholds, labels = segmentation.multi_otsu(thermal_image, n_classes=2)
        assert len(thresholds) == 1

    def test_adaptive_threshold(self, thermal_image):
        mask = segmentation.adaptive_threshold(
            thermal_image, block_size=11, c_offset=5.0
        )
        assert mask.dtype == bool
        assert mask.shape == thermal_image.shape

    def test_region_growing(self, thermal_image):
        labels = segmentation.region_growing(
            thermal_image, seeds=[(30, 30)], threshold=20.0
        )
        assert labels.shape == thermal_image.shape
        assert labels[30, 30] > 0  # Seed should be in a region

    def test_region_growing_auto(self, thermal_image):
        labels = segmentation.region_growing(thermal_image, threshold=15.0)
        assert labels.shape == thermal_image.shape

    def test_connected_components(self, binary_mask):
        labels, n = segmentation.connected_components(binary_mask)
        assert n >= 1
        assert labels.shape == binary_mask.shape

    def test_component_stats(self, thermal_image, binary_mask):
        labels, _ = segmentation.connected_components(binary_mask)
        stats = segmentation.component_stats(thermal_image, labels)
        assert len(stats) >= 1
        assert 'area' in stats[0]
        assert 'mean_temp' in stats[0]

    def test_watershed(self, thermal_image):
        labels = segmentation.watershed_thermal(thermal_image)
        assert labels.shape == thermal_image.shape


# ── Morphology Module Tests ───────────────────────────────────────────────────

class TestMorphology:
    def test_structuring_elements(self):
        disk = morphology.disk_element(3)
        assert disk.shape == (7, 7)
        assert disk[3, 3] == 1

        cross = morphology.cross_element(5)
        assert cross.shape == (5, 5)
        assert cross[2, 0] == 1

        rect = morphology.rect_element(3, 5)
        assert rect.shape == (3, 5)

    def test_erode(self, binary_mask):
        result = morphology.erode(binary_mask)
        assert result.dtype == bool
        # Erosion should shrink the mask
        assert result.sum() <= binary_mask.sum()

    def test_dilate(self, binary_mask):
        result = morphology.dilate(binary_mask)
        assert result.dtype == bool
        # Dilation should grow the mask
        assert result.sum() >= binary_mask.sum()

    def test_opening(self, binary_mask):
        # Add noise
        noisy = binary_mask.copy()
        noisy[5, 5] = True
        noisy[60, 60] = True
        result = morphology.opening(noisy)
        assert result.dtype == bool

    def test_closing(self, binary_mask):
        # Add hole
        holey = binary_mask.copy()
        holey[30, 30] = False
        result = morphology.closing(holey)
        assert result.dtype == bool

    def test_morphological_gradient(self, binary_mask):
        grad = morphology.morphological_gradient(binary_mask)
        assert grad.dtype == bool
        # Gradient should be the boundary
        assert grad.sum() < binary_mask.sum()

    def test_tophat(self, thermal_image):
        result = morphology.tophat(thermal_image)
        assert result.shape == thermal_image.shape

    def test_bottomhat(self, thermal_image):
        result = morphology.bottomhat(thermal_image)
        assert result.shape == thermal_image.shape

    def test_detect_blobs(self, binary_mask):
        blobs = morphology.detect_blobs(binary_mask, min_area=5)
        assert len(blobs) >= 1
        assert 'area' in blobs[0]
        assert 'circularity' in blobs[0]

    def test_cleanup_mask(self, binary_mask):
        # Add noise and holes
        noisy = binary_mask.copy()
        noisy[2, 2] = True
        noisy[30, 30] = False
        cleaned = morphology.cleanup_mask(noisy, min_blob_area=10)
        assert cleaned.dtype == bool


# ── Evaluation Module Tests ───────────────────────────────────────────────────

class TestEvaluation:
    def test_psnr_identical(self, thermal_image):
        p = evaluation.psnr(thermal_image, thermal_image)
        assert p == float('inf')

    def test_psnr_noisy(self, thermal_image):
        noisy = thermal_image + np.random.randn(*thermal_image.shape) * 5
        p = evaluation.psnr(thermal_image, noisy.astype(np.float32))
        assert 20 < p < 50

    def test_ssim_identical(self, thermal_image):
        s = evaluation.ssim(thermal_image, thermal_image, window_size=7)
        assert s > 0.99

    def test_ssim_noisy(self, thermal_image):
        noisy = thermal_image + np.random.randn(*thermal_image.shape) * 20
        s = evaluation.ssim(thermal_image, noisy.astype(np.float32), window_size=7)
        assert 0 < s < 1

    def test_dice_perfect(self, binary_mask):
        d = evaluation.dice_coefficient(binary_mask, binary_mask)
        assert d == 1.0

    def test_dice_partial(self, binary_mask):
        shifted = np.roll(binary_mask, 5, axis=0)
        d = evaluation.dice_coefficient(binary_mask, shifted)
        assert 0 < d < 1

    def test_iou(self, binary_mask):
        j = evaluation.iou(binary_mask, binary_mask)
        assert j == 1.0

    def test_precision_recall(self, binary_mask):
        p = evaluation.pixel_precision(binary_mask, binary_mask)
        r = evaluation.pixel_recall(binary_mask, binary_mask)
        assert p == 1.0
        assert r == 1.0

    def test_confusion_matrix(self, binary_mask):
        shifted = np.roll(binary_mask, 5, axis=0)
        cm = evaluation.confusion_matrix_binary(binary_mask, shifted)
        assert 'tp' in cm
        assert 'precision' in cm
        assert cm['tp'] > 0

    def test_contrast_improvement(self, thermal_image):
        enhanced = thermal_image * 1.5
        cir = evaluation.contrast_improvement_ratio(thermal_image, enhanced)
        assert cir > 1.0

    def test_entropy(self, thermal_image):
        e = evaluation.image_entropy(thermal_image)
        assert e > 0

    def test_evaluate_denoising(self, thermal_image):
        np.random.seed(42)
        noisy = thermal_image + np.random.randn(*thermal_image.shape).astype(np.float32) * 30
        # Gaussian smoothing as "denoising"
        from scipy.ndimage import gaussian_filter
        denoised = gaussian_filter(noisy, sigma=1.5).astype(np.float32)
        result = evaluation.evaluate_denoising(thermal_image, noisy, denoised)
        assert 'improvement' in result
        assert 'psnr_gain' in result['improvement']
        assert result['noisy']['psnr'] > 0
        assert result['denoised']['psnr'] > 0

    def test_evaluate_enhancement(self, thermal_image):
        enhanced = np.clip(thermal_image * 1.5, 0, 255)
        result = evaluation.evaluate_enhancement(thermal_image, enhanced)
        assert 'cir' in result
        assert result['cir'] > 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
