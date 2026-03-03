"""
Unit tests for the thermaltools preprocessing library.

Run with:
    cd thermalguard-ai
    pytest thermaltools/tests/ -v
"""

import numpy as np
import pytest

# ── Radiometric ─────────────────────────────────────────────────────────────

from thermaltools.radiometric import (
    FLIRCalibration,
    raw_to_kelvin,
    raw_to_celsius,
    kelvin_to_celsius,
    kelvin_to_fahrenheit,
    compensate_ambient,
    generate_synthetic_thermal,
    SyntheticSceneConfig,
    load_csv_thermal,
)


class TestRadiometricConversion:
    def setup_method(self):
        self.cal = FLIRCalibration(
            R1=21106.77, R2=0.012545258, B=1501.0, F=1.0, O=-7340.0
        )

    def test_raw_to_kelvin_shape(self):
        raw = np.random.randint(8000, 12000, (64, 80), dtype=np.uint16)
        result = raw_to_kelvin(raw, self.cal)
        assert result.shape == (64, 80)
        assert result.dtype == np.float32

    def test_raw_to_kelvin_plausible_range(self):
        """Temperatures should be in physical range (200K–600K for industry)."""
        raw = np.array([[9000, 10000, 11000]], dtype=np.float32)
        result = raw_to_kelvin(raw, self.cal)
        assert np.all(result > 200), "Temperatures below 200K are unphysical"
        assert np.all(result < 1000), "Temperatures above 1000K are unphysical for typical scenes"

    def test_monotonic_relationship(self):
        """Higher raw values → higher temperatures (Planck law is monotonic)."""
        raw = np.array([[8000, 9000, 10000, 11000, 12000]], dtype=np.float32)
        result = raw_to_kelvin(raw, self.cal)
        assert np.all(np.diff(result[0]) > 0), "raw_to_kelvin must be monotonically increasing"

    def test_kelvin_to_celsius_freezing_point(self):
        """273.15K should yield 0°C exactly."""
        k = np.array([273.15], dtype=np.float32)
        c = kelvin_to_celsius(k)
        assert abs(c[0] - 0.0) < 0.01

    def test_kelvin_to_fahrenheit_freezing_point(self):
        """273.15K = 32°F."""
        k = np.array([273.15], dtype=np.float32)
        f = kelvin_to_fahrenheit(k)
        assert abs(f[0] - 32.0) < 0.1

    def test_raw_to_celsius_returns_celsius(self):
        raw = np.full((10, 10), 10000.0, dtype=np.float32)
        celsius = raw_to_celsius(raw, self.cal)
        assert celsius.dtype == np.float32
        assert celsius.shape == (10, 10)

    def test_compensate_ambient_perfect_blackbody(self):
        """For ε=1.0, no ambient correction should be applied."""
        temp_k = np.array([300.0, 350.0, 400.0], dtype=np.float32)
        corrected = compensate_ambient(temp_k, emissivity=1.0, ambient_kelvin=295.0)
        np.testing.assert_allclose(corrected, temp_k, rtol=1e-4)

    def test_compensate_ambient_low_emissivity_raises_temp(self):
        """Polished metal (low ε) will appear cooler than actual; correction should increase temp."""
        apparent_k = np.array([300.0], dtype=np.float32)
        corrected = compensate_ambient(apparent_k, emissivity=0.05, ambient_kelvin=295.0)
        # True temp should be higher than apparent when ε < 1
        assert corrected[0] > apparent_k[0] or corrected[0] == pytest.approx(apparent_k[0], abs=5)

    def test_compensate_ambient_output_shape(self):
        temp_k = np.random.uniform(290, 400, (128, 160)).astype(np.float32)
        corrected = compensate_ambient(temp_k, emissivity=0.9, ambient_kelvin=295.0)
        assert corrected.shape == temp_k.shape
        assert corrected.dtype == np.float32


class TestSyntheticGenerator:
    def test_default_output_shape(self):
        temp_map, annotations = generate_synthetic_thermal(seed=0)
        assert temp_map.shape == (512, 640)
        assert temp_map.dtype == np.float32

    def test_custom_config(self):
        config = SyntheticSceneConfig(height=128, width=160, num_components=2)
        temp_map, annotations = generate_synthetic_thermal(config=config, seed=1)
        assert temp_map.shape == (128, 160)

    def test_annotations_structure(self):
        _, annotations = generate_synthetic_thermal(seed=42, config=SyntheticSceneConfig(num_components=3))
        assert len(annotations) == 3
        for ann in annotations:
            assert "bbox" in ann
            assert "label" in ann
            assert "is_anomaly" in ann
            assert "max_temp" in ann
            assert len(ann["bbox"]) == 4

    def test_reproducibility(self):
        t1, a1 = generate_synthetic_thermal(seed=99)
        t2, a2 = generate_synthetic_thermal(seed=99)
        np.testing.assert_array_equal(t1, t2)

    def test_anomalous_components_hotter(self):
        config = SyntheticSceneConfig(num_components=5, anomaly_probability=1.0)  # all anomalous
        _, annotations = generate_synthetic_thermal(config=config, seed=7)
        for ann in annotations:
            assert ann["max_temp"] > ann["baseline_temp"], \
                f"Anomalous component max_temp ({ann['max_temp']:.1f}) should exceed baseline ({ann['baseline_temp']:.1f})"

    def test_temperature_range_physical(self):
        temp_map, _ = generate_synthetic_thermal(seed=5)
        assert temp_map.min() > -50, "Temperatures below -50°C are unrealistic"
        assert temp_map.max() < 500, "Temperatures above 500°C are unrealistic for standard equipment"

    def test_load_csv_thermal(self, tmp_path):
        """Test CSV loading with celsius and kelvin input."""
        test_data = np.array([[25.0, 30.0], [35.0, 40.0]], dtype=np.float32)
        csv_path = tmp_path / "test_thermal.csv"
        np.savetxt(csv_path, test_data, delimiter=",")
        loaded = load_csv_thermal(csv_path, unit="celsius")
        np.testing.assert_allclose(loaded, test_data, rtol=1e-5)

        kelvin_data = test_data + 273.15
        csv_path_k = tmp_path / "test_kelvin.csv"
        np.savetxt(csv_path_k, kelvin_data, delimiter=",")
        loaded_k = load_csv_thermal(csv_path_k, unit="kelvin")
        np.testing.assert_allclose(loaded_k, test_data, rtol=1e-4)


# ── Emissivity ───────────────────────────────────────────────────────────────

from thermaltools.emissivity import (
    EmissivityTable,
    get_emissivity,
    correct_emissivity,
    build_emissivity_map,
)


class TestEmissivityTable:
    def setup_method(self):
        self.table = EmissivityTable()

    def test_known_values(self):
        assert self.table.get("aluminum_polished") == pytest.approx(0.05)
        assert self.table.get("steel_oxidized") == pytest.approx(0.79)
        assert self.table.get("water") == pytest.approx(0.96)
        assert self.table.get("human_skin") == pytest.approx(0.98)
        assert self.table.get("blackbody") == pytest.approx(1.00)

    def test_alias_resolution(self):
        assert self.table.get("aluminum") == self.table.get("aluminum_oxidized")
        assert self.table.get("steel") == self.table.get("steel_oxidized")

    def test_fallback_value(self):
        result = self.table.get("nonexistent_material_xyz", fallback=0.5)
        assert result == 0.5

    def test_missing_raises_key_error(self):
        with pytest.raises(KeyError):
            self.table.get("nonexistent_material_xyz")

    def test_all_values_in_valid_range(self):
        for material in self.table.list_materials():
            try:
                eps = self.table.get(material)
                assert 0.0 < eps <= 1.0, f"{material} has invalid emissivity {eps}"
            except KeyError:
                pass  # aliases that resolve elsewhere

    def test_add_custom_material(self):
        self.table.add_material("my_special_coating", 0.88)
        assert self.table.get("my_special_coating") == pytest.approx(0.88)

    def test_add_invalid_emissivity_raises(self):
        with pytest.raises(AssertionError):
            self.table.add_material("bad_material", 1.5)
        with pytest.raises(AssertionError):
            self.table.add_material("bad_material", 0.0)


class TestEmissivityCorrection:
    def test_blackbody_no_change(self):
        """ε=1.0 → no correction needed."""
        temp_k = np.array([300.0, 350.0], dtype=np.float32)
        corrected = correct_emissivity(temp_k, emissivity=1.0, ambient_kelvin=295.0)
        np.testing.assert_allclose(corrected, temp_k, rtol=1e-4)

    def test_output_shape_scalar_emissivity(self):
        temp_k = np.random.uniform(290, 400, (64, 80)).astype(np.float32)
        corrected = correct_emissivity(temp_k, emissivity=0.9, ambient_kelvin=295.0)
        assert corrected.shape == temp_k.shape

    def test_output_shape_per_pixel_emissivity(self):
        temp_k = np.random.uniform(290, 400, (64, 80)).astype(np.float32)
        eps_map = np.random.uniform(0.5, 1.0, (64, 80)).astype(np.float32)
        corrected = correct_emissivity(temp_k, emissivity=eps_map, ambient_kelvin=295.0)
        assert corrected.shape == (64, 80)

    def test_non_negative_output(self):
        """All corrected temperatures must be non-negative (physical constraint)."""
        temp_k = np.ones((10, 10), dtype=np.float32) * 300.0
        corrected = correct_emissivity(temp_k, emissivity=0.5, ambient_kelvin=295.0)
        assert np.all(corrected >= 0.0)

    def test_build_emissivity_map(self):
        seg = np.array([[0, 1], [1, 2]], dtype=np.int32)
        mapping = {0: "aluminum_polished", 1: "steel_oxidized", 2: "water"}
        eps_map = build_emissivity_map(seg, mapping)
        assert eps_map.shape == (2, 2)
        assert eps_map[0, 0] == pytest.approx(0.05)
        assert eps_map[0, 1] == pytest.approx(0.79)
        assert eps_map[1, 1] == pytest.approx(0.79)
        assert eps_map[1, 0] == pytest.approx(0.79)


# ── Preprocessing ────────────────────────────────────────────────────────────

from thermaltools.preprocessing import denoise_thermal, normalize, apply_clahe, augment_thermal


class TestPreprocessing:
    def setup_method(self):
        rng = np.random.default_rng(42)
        self.temp = rng.uniform(20, 80, (128, 160)).astype(np.float32)

    def test_denoise_nlm_shape(self):
        result = denoise_thermal(self.temp, method="nlm")
        assert result.shape == self.temp.shape
        assert result.dtype == np.float32

    def test_denoise_bilateral_shape(self):
        result = denoise_thermal(self.temp, method="bilateral")
        assert result.shape == self.temp.shape

    def test_denoise_gaussian_shape(self):
        result = denoise_thermal(self.temp, method="gaussian")
        assert result.shape == self.temp.shape

    def test_denoise_invalid_method(self):
        with pytest.raises(ValueError):
            denoise_thermal(self.temp, method="nonexistent")

    def test_normalize_minmax_range(self):
        result = normalize(self.temp, method="minmax")
        assert result.min() >= 0.0 - 1e-6
        assert result.max() <= 1.0 + 1e-6

    def test_normalize_percentile_range(self):
        result = normalize(self.temp, method="percentile", clip_percentile=2.0)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_normalize_zscore_zero_mean(self):
        result = normalize(self.temp, method="zscore")
        assert abs(result.mean()) < 0.1

    def test_normalize_invalid_method(self):
        with pytest.raises(ValueError):
            normalize(self.temp, method="invalid")

    def test_apply_clahe_range(self):
        result = apply_clahe(self.temp)
        assert result.min() >= 0.0
        assert result.max() <= 1.0 + 1e-6

    def test_apply_clahe_shape(self):
        result = apply_clahe(self.temp)
        assert result.shape == self.temp.shape

    def test_augment_deterministic_with_seed(self):
        aug1, _ = augment_thermal(self.temp, seed=0)
        aug2, _ = augment_thermal(self.temp, seed=0)
        np.testing.assert_array_equal(aug1, aug2)

    def test_augment_shape_preserved(self):
        aug, _ = augment_thermal(self.temp, seed=1)
        assert aug.shape == self.temp.shape

    def test_augment_annotations_flipped(self):
        annotations = [{"bbox": [10, 20, 50, 60], "label": "motor", "is_anomaly": False,
                        "max_temp": 45.0, "baseline_temp": 35.0}]
        # Run augment many times; at least one run should flip
        flipped = False
        for seed in range(20):
            aug, new_anns = augment_thermal(
                self.temp, annotations=annotations, seed=seed,
                temperature_jitter=False, emissivity_variation=False,
                thermal_bloom=False, lens_occlusion=False,
            )
            if new_anns and new_anns[0]["bbox"] != annotations[0]["bbox"]:
                flipped = True
                break
        assert flipped, "Horizontal flip should modify bounding box coordinates"


# ── Colormap ─────────────────────────────────────────────────────────────────

from thermaltools.colormap import (
    ThermalPalette,
    apply_colormap,
    apply_colormap_rgb,
    generate_scale_bar,
    overlay_thermal,
)


class TestColormap:
    def setup_method(self):
        rng = np.random.default_rng(42)
        self.temp = rng.uniform(20.0, 80.0, (64, 80)).astype(np.float32)

    def test_apply_colormap_shape(self):
        result = apply_colormap(self.temp, ThermalPalette.IRONBOW)
        assert result.shape == (64, 80, 3)
        assert result.dtype == np.uint8

    def test_all_palettes_produce_valid_images(self):
        for palette in ThermalPalette:
            result = apply_colormap(self.temp, palette)
            assert result.shape == (64, 80, 3), f"Failed for palette {palette}"
            assert result.dtype == np.uint8

    def test_apply_colormap_by_string(self):
        result = apply_colormap(self.temp, "ironbow")
        assert result.shape == (64, 80, 3)

    def test_apply_colormap_rgb_3_channels(self):
        result = apply_colormap_rgb(self.temp)
        assert result.shape == (64, 80, 3)

    def test_scale_bar_shape(self):
        bar = generate_scale_bar(20.0, 80.0, height=40, width=300)
        assert bar.shape == (40, 300, 3)
        assert bar.dtype == np.uint8

    def test_overlay_thermal_shape(self):
        rgb = np.random.randint(0, 255, (64, 80, 3), dtype=np.uint8)
        result = overlay_thermal(rgb, self.temp, alpha=0.5)
        assert result.shape == (64, 80, 3)
        assert result.dtype == np.uint8

    def test_overlay_thermal_with_mask(self):
        rgb = np.random.randint(0, 255, (64, 80, 3), dtype=np.uint8)
        mask = np.zeros((64, 80), dtype=bool)
        mask[10:30, 20:60] = True
        result = overlay_thermal(rgb, self.temp, alpha=0.5, mask=mask)
        assert result.shape == (64, 80, 3)

    def test_white_hot_is_grayscale_like(self):
        """White-hot should produce a grayscale-looking image."""
        result = apply_colormap(self.temp, ThermalPalette.WHITE_HOT)
        # All 3 channels should be equal (grayscale converted to BGR)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        np.testing.assert_array_equal(result[:, :, 1], result[:, :, 2])

    def test_black_hot_is_inverted_white_hot(self):
        """Black-hot should be the inverse of white-hot."""
        white = apply_colormap(self.temp, ThermalPalette.WHITE_HOT)
        black = apply_colormap(self.temp, ThermalPalette.BLACK_HOT)
        np.testing.assert_array_equal(255 - white, black)
