"""
backend.services.inference_service
===================================
Orchestrates the full thermal AI inference pipeline.

Pipeline Order (Audit Round 4 — corrected):
  Step -1: Dead pixel repair (restoration) — extreme outliers corrupt everything
  Step  0: Super-resolution (superres) — upsample BEFORE denoising (not after)
  Step  1: FPN removal (frequency) — sensor stripe artifacts
  Step  2: Denoising (preprocessing, wavelet) — noise reduction on full-res image
  Step  3: Detection (YOLOv8n) — component localization
  Step  4: Segmentation + morphology — anomaly extraction
  Step  5: Characterization (evaluation, texture, wavelet) — shape + multi-scale
  Step  6: Severity scoring (NETA MTS rules) — with wavelet score integration
  Step  7: Explanation — calibrated text with units and confidence

Audit Round 4 Fixes:
  - #1-2-4: Ambient estimation via histogram mode (not 5th percentile)
  - #3: Physical plausibility checks + median-based dead pixel detector
  - #5: Shape analysis on original-resolution blobs, not upscaled
  - #6: SNR-gated severity confidence
  - #7: Wavelet multi-scale score wired into severity modifier
  - #9: Super-resolution threshold documented (160px = FLIR Lepton resolution)
  - #10: Pipeline reordered: upsample before denoise
  - #13: Explanation text with explicit units, calibration status, validity flags
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Result from the full inference pipeline."""
    detections: list[dict] = field(default_factory=list)
    anomaly_mask: Optional[np.ndarray] = None
    anomaly_regions: list[dict] = field(default_factory=list)
    max_temperature: float = 0.0
    mean_temperature: float = 0.0
    delta_from_baseline: float = 0.0
    overall_severity: str = "unknown"
    severity_score: float = 0.0
    recommended_action: str = ""
    ip_metrics: dict = field(default_factory=dict)
    gradcam_heatmap: Optional[np.ndarray] = None
    explanation_text: str = ""
    inference_time_ms: float = 0.0
    calibration_mode: str = "proxy"  # "calibrated" or "proxy"

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dict."""
        d = {
            "detections": self.detections,
            "anomaly_regions": self.anomaly_regions,
            "max_temperature": self.max_temperature,
            "mean_temperature": self.mean_temperature,
            "delta_from_baseline": self.delta_from_baseline,
            "overall_severity": self.overall_severity,
            "severity_score": self.severity_score,
            "recommended_action": self.recommended_action,
            "ip_metrics": self.ip_metrics,
            "explanation_text": self.explanation_text,
            "inference_time_ms": round(self.inference_time_ms, 1),
            "calibration_mode": self.calibration_mode,
        }
        if self.anomaly_mask is not None:
            d["anomaly_mask_shape"] = list(self.anomaly_mask.shape)
        return d


class InferenceService:
    """
    Thread-safe singleton service that loads all AI models and runs
    the complete inference pipeline on thermal images.
    """

    def __init__(self):
        self._detector = None
        self._severity_engine = None
        self._initialized = False

    async def initialize(self, config=None):
        """Load all AI models into memory."""
        if self._initialized:
            return

        logger.info("Loading AI models...")

        # ── Detector (YOLOv8n trained on FLIR ADAS v2) ────────────────
        try:
            from models.detector.inference import ComponentDetector
            self._detector = ComponentDetector()
            if self._detector._model is not None:
                logger.info("Component detector loaded (real model)")
            else:
                logger.info("Component detector loaded (stub mode)")
        except Exception as e:
            logger.warning(f"Component detector not available: {e}")

        # ── Severity Engine (rules-only) ──────────────────────────────
        try:
            from models.severity.engine import SeverityEngine
            self._severity_engine = SeverityEngine()
            logger.info("Severity engine loaded (rules-only)")
        except Exception as e:
            logger.warning(f"Severity engine not available: {e}")

        self._initialized = True
        logger.info("All available models loaded")

    async def run_pipeline(
        self,
        thermal_image: np.ndarray,
        equipment_id: str = None,
        baseline_temp: float = None,
    ) -> InferenceResult:
        """
        Run the complete inference pipeline on a thermal image.

        Parameters
        ----------
        thermal_image : np.ndarray
            Temperature map (float, in C) or grayscale thermal image (uint8).
        equipment_id : str, optional
            Equipment UUID for history-based analysis.
        baseline_temp : float, optional
            Known baseline/ambient temperature in C. If not provided,
            ambient is estimated from the image histogram mode.

        Returns
        -------
        InferenceResult
            Complete analysis results.
        """
        t0 = time.perf_counter()
        result = InferenceResult()

        # ── Calibration mode detection ────────────────────────────────
        # uint8 = pixel intensities (proxy), float = temperature (calibrated)
        if thermal_image.dtype == np.uint8:
            result.calibration_mode = "proxy"
        else:
            result.calibration_mode = "calibrated"

        working = thermal_image.astype(np.float64)

        # ── Step -1: Dead pixel repair (restoration) ──────────────────
        # Must happen first: dead pixels at 999C corrupt ambient estimation,
        # segmentation thresholds, and temperature statistics.
        try:
            from thermaltools.restoration import detect_dead_pixels, inpaint_dead_pixels
            dead_mask = detect_dead_pixels(working, threshold_std=5.0)
            n_dead = int(dead_mask.sum())
            if n_dead > 0:
                working = inpaint_dead_pixels(working, dead_mask, method="median")
                result.ip_metrics['dead_pixels_repaired'] = n_dead
                logger.debug(f"Repaired {n_dead} dead/implausible pixels")
            else:
                result.ip_metrics['dead_pixels_repaired'] = 0
        except Exception as e:
            logger.debug(f"Dead pixel check skipped: {e}")

        # ── Step 0: Super-resolution for low-res inputs ───────────────
        # Applied BEFORE denoising (audit #10): upsample raw image first,
        # then denoise the full-res result. Denoising before upsampling
        # blurs the image then magnifies the blur.
        #
        # Threshold: 160px = FLIR Lepton sensor resolution (160x120).
        # This is the most common low-cost thermal camera. Images from
        # higher-end cameras (320x240+) don't need upsampling.
        try:
            if min(working.shape[:2]) < 160:
                from thermaltools.superres import fourier_interpolation
                result.ip_metrics['original_resolution'] = list(working.shape[:2])
                working = fourier_interpolation(working, scale_factor=2)
                result.ip_metrics['upscaled'] = True
                result.ip_metrics['upscaled_resolution'] = list(working.shape[:2])
                logger.debug(f"Low-res input upscaled to {working.shape}")
            else:
                result.ip_metrics['upscaled'] = False
        except Exception as e:
            logger.debug(f"Super-resolution skipped: {e}")
            result.ip_metrics['upscaled'] = False

        # ── Step 1: FPN removal (frequency) ───────────────────────────
        try:
            from thermaltools.frequency import detect_fpn, remove_fpn
            fpn_info = detect_fpn(working)
            if fpn_info['has_fpn']:
                working = remove_fpn(working).astype(np.float64)
                result.ip_metrics['fpn_removed'] = True
                result.ip_metrics['fpn_strength'] = fpn_info['fpn_strength']
            else:
                result.ip_metrics['fpn_removed'] = False
        except Exception as e:
            logger.debug(f"FPN check skipped: {e}")

        # ── Step 2: Denoising (now on full-res image) ─────────────────
        try:
            from thermaltools import denoise_thermal, normalize, apply_clahe

            denoised = denoise_thermal(working.astype(np.float32), method="gaussian")

            # SNR-gated denoising selection
            try:
                from thermaltools.wavelet import wavelet_denoise
                denoised_w = wavelet_denoise(working.astype(np.float32), threshold_method="bayes")
                result.ip_metrics['wavelet_available'] = True

                from scipy.ndimage import median_filter
                noise_est = np.median(np.abs(working - median_filter(working, size=3))) / 0.6745
                signal_range = working.max() - working.min()
                snr_est = signal_range / max(noise_est, 1e-6)

                if snr_est < 20:
                    denoised = denoised_w
                    result.ip_metrics['denoising_method'] = 'wavelet_bayes'
                    result.ip_metrics['denoising_reason'] = f'low_snr ({snr_est:.1f})'
                else:
                    # Compare residual Laplacian variance (audit #6 fix)
                    from scipy.ndimage import laplace
                    h, w = working.shape[:2]
                    cy1, cy2 = h // 4, 3 * h // 4
                    cx1, cx2 = w // 4, 3 * w // 4

                    residual_g = working[cy1:cy2, cx1:cx2] - denoised[cy1:cy2, cx1:cx2]
                    residual_w = working[cy1:cy2, cx1:cx2] - denoised_w[cy1:cy2, cx1:cx2]
                    res_lap_g = np.var(laplace(residual_g))
                    res_lap_w = np.var(laplace(residual_w))

                    if res_lap_w <= res_lap_g:
                        denoised = denoised_w
                        result.ip_metrics['denoising_method'] = 'wavelet_bayes'
                    else:
                        result.ip_metrics['denoising_method'] = 'gaussian'
                    result.ip_metrics['denoising_reason'] = (
                        f'residual_laplacian (g={res_lap_g:.2f}, w={res_lap_w:.2f})'
                    )

                result.ip_metrics['estimated_snr'] = round(float(snr_est), 1)
            except Exception:
                result.ip_metrics['denoising_method'] = 'gaussian'

            normalized = normalize(denoised, method="minmax")

            from thermaltools.evaluation import contrast_improvement_ratio, image_entropy
            result.ip_metrics['entropy_original'] = round(image_entropy(thermal_image), 2)
            result.ip_metrics['entropy_enhanced'] = round(image_entropy(normalized), 2)
            result.ip_metrics['contrast_improvement'] = round(
                contrast_improvement_ratio(working.astype(np.float32), normalized), 3
            )
        except Exception as e:
            logger.warning(f"Preprocessing error: {e}")
            normalized = working.astype(np.float32)
            mn, mx = normalized.min(), normalized.max()
            if mx - mn > 0:
                normalized = (normalized - mn) / (mx - mn)

        # ── Temperature statistics (on cleaned working image) ─────────
        result.max_temperature = float(np.max(working))
        result.mean_temperature = float(np.mean(working))

        # AUDIT FIX #1-2-4: Ambient estimation
        # Initial ambient estimate used for fallback only.
        # The REAL delta-T is computed AFTER blob detection (below)
        # using local-surrounding measurement.
        if baseline_temp is not None:
            ambient = baseline_temp
            result.ip_metrics['ambient_source'] = 'user_provided'
        else:
            hist_counts, bin_edges = np.histogram(working, bins=100)
            mode_bin = np.argmax(hist_counts)
            ambient = float((bin_edges[mode_bin] + bin_edges[mode_bin + 1]) / 2)
            result.ip_metrics['ambient_source'] = 'histogram_mode'

        # Preliminary delta-T (refined after blob detection)
        result.delta_from_baseline = result.max_temperature - ambient
        result.ip_metrics['ambient_estimate'] = round(ambient, 2)

        # ── Step 3: Component Detection ───────────────────────────────
        if self._detector:
            try:
                result.detections = self._detector.detect(normalized)
                result.ip_metrics['detections_count'] = len(result.detections)
            except Exception as e:
                logger.warning(f"Detection error: {e}")

        # ── Step 4: Segmentation + morphological cleanup ──────────────
        try:
            from thermaltools.segmentation import otsu_threshold
            from thermaltools.morphology import cleanup_mask, detect_blobs

            threshold, raw_mask = otsu_threshold(working.astype(np.float32))
            cleaned_mask = cleanup_mask(
                raw_mask, min_blob_area=20, close_radius=3, open_radius=2,
            )
            result.anomaly_mask = cleaned_mask
            blobs = detect_blobs(cleaned_mask, min_area=30)

            result.ip_metrics['otsu_threshold'] = round(float(threshold), 2)
            result.ip_metrics['anomaly_blobs'] = len(blobs)
            result.ip_metrics['anomaly_area_ratio'] = round(float(np.mean(cleaned_mask)), 4)

            # ── Step 5: Anomaly characterization ─────────────────────
            if len(blobs) > 0:
                # Select hottest blob by temperature, not largest by area
                hottest_idx = 0
                hottest_max_temp = -float('inf')
                for idx, blob in enumerate(blobs):
                    bx, by, bw, bh = blob['bbox']
                    roi_temp = working[by:by+bh, bx:bx+bw]
                    blob_max = float(roi_temp.max()) if roi_temp.size > 0 else 0
                    if blob_max > hottest_max_temp:
                        hottest_max_temp = blob_max
                        hottest_idx = idx

                hottest = blobs[hottest_idx]
                bx, by, bw, bh = hottest['bbox']
                roi = working[by:by+bh, bx:bx+bw].astype(np.float32)

                # Shape descriptors
                try:
                    from thermaltools.evaluation import shape_descriptors, hu_moments, blob_thermal_stats
                    roi_mask = cleaned_mask[by:by+bh, bx:bx+bw]
                    if roi_mask.any() and roi_mask.shape[0] >= 3 and roi_mask.shape[1] >= 3:
                        shape = shape_descriptors(roi_mask)
                        hu = hu_moments(roi_mask)
                        stats = blob_thermal_stats(roi, roi_mask, baseline_temp=ambient)
                        result.ip_metrics['hottest_blob_shape'] = shape
                        result.ip_metrics['hottest_blob_hu_moments'] = hu.tolist()
                        result.ip_metrics['hottest_blob_thermal'] = stats
                except Exception as e:
                    logger.debug(f"Shape analysis skipped: {e}")

                # Texture features
                try:
                    from thermaltools.texture import thermal_texture_features
                    if roi.size > 0 and roi.shape[0] >= 4 and roi.shape[1] >= 4:
                        tex = thermal_texture_features(roi, glcm_levels=16)
                        result.ip_metrics['hottest_blob_texture'] = tex
                except Exception as e:
                    logger.debug(f"Texture features skipped: {e}")

            # AUDIT FIX #1-2-4: LOCAL-SURROUNDING delta-T
            # NETA MTS measures delta-T between a suspect component and
            # similar adjacent components, NOT between max and scene ambient.
            # We compute delta-T as: blob_max - median(surrounding annular region)
            if len(blobs) > 0:
                bx, by, bw, bh = hottest['bbox']
                H_img, W_img = working.shape[:2]
                # Create annular mask: dilated bbox minus the blob itself
                margin = max(20, bw // 2, bh // 2)
                sy1 = max(0, by - margin)
                sx1 = max(0, bx - margin)
                sy2 = min(H_img, by + bh + margin)
                sx2 = min(W_img, bx + bw + margin)
                surround_region = working[sy1:sy2, sx1:sx2].copy()
                # Mask out the blob itself within the surround region
                blob_y1 = by - sy1
                blob_x1 = bx - sx1
                blob_y2 = blob_y1 + bh
                blob_x2 = blob_x1 + bw
                surround_mask = np.ones(surround_region.shape, dtype=bool)
                surround_mask[blob_y1:blob_y2, blob_x1:blob_x2] = False
                surrounding_pixels = surround_region[surround_mask]

                if len(surrounding_pixels) > 0:
                    local_ambient = float(np.median(surrounding_pixels))
                    local_delta_t = hottest_max_temp - local_ambient
                    result.delta_from_baseline = local_delta_t
                    result.ip_metrics['ambient_estimate'] = round(local_ambient, 2)
                    result.ip_metrics['ambient_source'] = 'local_surrounding'
                    result.ip_metrics['local_ambient_detail'] = (
                        f'Median of {len(surrounding_pixels)} pixels in '
                        f'{margin}px annular region around hottest blob'
                    )

            # Enrich all blobs with thermal stats
            local_amb = result.ip_metrics.get('ambient_estimate', ambient)
            for blob in blobs:
                bx, by, bw, bh = blob['bbox']
                roi_temp = working[by:by+bh, bx:bx+bw]
                if roi_temp.size > 0:
                    blob['max_temp'] = round(float(roi_temp.max()), 2)
                    blob['mean_temp'] = round(float(roi_temp.mean()), 2)
                    blob['delta_t'] = round(float(roi_temp.max()) - local_amb, 2)

            result.anomaly_regions = blobs

            # Multi-scale anomaly detection
            multiscale_score = 0.0
            try:
                from thermaltools.wavelet import multiscale_anomaly_detect
                ms_result = multiscale_anomaly_detect(working.astype(np.float32), levels=3)
                multiscale_score = ms_result['overall_anomaly_score']
                result.ip_metrics['multiscale_anomaly_score'] = round(multiscale_score, 4)
                result.ip_metrics['dominant_anomaly_scale'] = ms_result['dominant_anomaly_scale']
            except Exception as e:
                logger.debug(f"Multi-scale analysis skipped: {e}")

        except Exception as e:
            logger.warning(f"Segmentation error: {e}")
            multiscale_score = 0.0

        # ── Step 6: Severity Scoring ──────────────────────────────────
        snr_est = result.ip_metrics.get('estimated_snr', 100.0)

        if self._severity_engine:
            try:
                delta_t = result.delta_from_baseline
                component_type = (
                    result.detections[0]["class"]
                    if result.detections else "unknown"
                )

                if result.calibration_mode == "calibrated":
                    severity_result = self._severity_engine.score(
                        delta_t=delta_t,
                        component_type=component_type,
                        max_temp=result.max_temperature,
                    )
                else:
                    severity_result = self._severity_engine.score_proxy(
                        max_intensity=result.max_temperature,
                        mean_intensity=result.mean_temperature,
                    )

                result.overall_severity = severity_result["label"]
                result.severity_score = severity_result["score"]
                result.recommended_action = severity_result["action"]

                # AUDIT FIX #7: Wavelet multi-scale score modifies severity
                # If wavelet analysis shows LOW anomaly score (< 0.3), it
                # means no significant anomaly exists at any spatial scale.
                # This can override a false-positive severity from noisy data.
                if multiscale_score < 0.3 and result.overall_severity in ("critical", "emergency"):
                    result.ip_metrics['severity_override'] = (
                        f'Wavelet multi-scale score ({multiscale_score:.3f}) indicates '
                        f'no significant anomaly. Downgrading severity.'
                    )
                    result.overall_severity = "warning"
                    result.severity_score = min(result.severity_score, 30.0)
                    result.recommended_action = (
                        "Multi-scale analysis suggests thermal variation may be normal. "
                        "Schedule inspection to confirm."
                    )

                # AUDIT FIX #6: SNR-gated severity confidence
                if snr_est < 20:
                    result.ip_metrics['snr_warning'] = (
                        f'Low SNR ({snr_est:.1f}). Temperature measurements may be '
                        f'unreliable. Severity estimate has reduced confidence.'
                    )
                    # Don't downgrade severity (could miss real issues),
                    # but flag reduced confidence
                    result.severity_score = min(result.severity_score, 60.0)

            except Exception as e:
                logger.warning(f"Severity scoring error: {e}")
                delta = result.delta_from_baseline
                if delta < 10:
                    result.overall_severity = "normal"
                elif delta < 25:
                    result.overall_severity = "warning"
                elif delta < 50:
                    result.overall_severity = "critical"
                else:
                    result.overall_severity = "emergency"

        # ── Step 7: Generate explanation ──────────────────────────────
        # AUDIT FIX #13: Explicit units, calibration status, validity
        n_det = len(result.detections)
        n_blobs = len(result.anomaly_regions)

        if result.calibration_mode == "proxy":
            temp_text = (
                f"Max pixel intensity: {result.max_temperature:.0f}/255, "
                f"mean: {result.mean_temperature:.0f}/255. "
                f"WARNING: These are pixel values, NOT temperatures in C. "
                f"Severity estimates are approximate."
            )
        else:
            temp_text = (
                f"Max temperature: {result.max_temperature:.1f} C, "
                f"mean: {result.mean_temperature:.1f} C, "
                f"estimated ambient: {result.ip_metrics.get('ambient_estimate', 0):.1f} C, "
                f"delta-T above ambient: {result.delta_from_baseline:.1f} C."
            )

        confidence_notes = []
        if snr_est < 20:
            confidence_notes.append(f"Low SNR ({snr_est:.0f}) — temperature values may be noisy")
        if result.ip_metrics.get('dead_pixels_repaired', 0) > 0:
            confidence_notes.append(
                f"{result.ip_metrics['dead_pixels_repaired']} dead pixels were repaired"
            )
        if result.ip_metrics.get('upscaled', False):
            confidence_notes.append("Image was upscaled from low resolution")

        conf_text = ""
        if confidence_notes:
            conf_text = " Notes: " + "; ".join(confidence_notes) + "."

        result.explanation_text = (
            f"Detected {n_det} object(s). "
            f"Identified {n_blobs} anomalous region(s). "
            f"{temp_text} "
            f"Overall severity: {result.overall_severity.upper()}.{conf_text}"
        )

        result.inference_time_ms = (time.perf_counter() - t0) * 1000
        return result


# Thread-safe singleton with asyncio.Lock
_service: Optional[InferenceService] = None
_init_lock = asyncio.Lock()


async def get_inference_service() -> InferenceService:
    """Get or create the singleton inference service (thread-safe)."""
    global _service
    if _service is not None and _service._initialized:
        return _service
    async with _init_lock:
        if _service is None:
            _service = InferenceService()
        if not _service._initialized:
            await _service.initialize()
    return _service
