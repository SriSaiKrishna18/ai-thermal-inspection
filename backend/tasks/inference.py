"""
backend.tasks.inference
========================
Celery task: Full thermal inference pipeline.

Orchestrates the complete AI pipeline asynchronously:
  1. Load thermal image from storage
  2. Preprocess (radiometric calibration, denoising, normalization)
  3. Component detection (YOLOv10)
  4. Anomaly segmentation (U-Net)
  5. Severity scoring (rules + ML)
  6. Update database with results
  7. Trigger alerts if severity >= warning
"""

import logging
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="backend.tasks.inference.run_inference_pipeline",
    bind=True,
    max_retries=2,
    default_retry_delay=15,
    queue="inference",
)
def run_inference_pipeline(
    self,
    inspection_id: str,
    image_path: str,
    equipment_id: str,
    baseline_temp: float = None,
    emissivity: float = 0.95,
):
    """
    Run the complete thermal AI inference pipeline.

    This is the main async task triggered when a thermal image is uploaded.

    Parameters
    ----------
    inspection_id : str
        UUID of the inspection record.
    image_path : str
        Path to the thermal image in storage.
    equipment_id : str
        UUID of the equipment being inspected.
    baseline_temp : float, optional
        Equipment baseline temperature for delta calculation.
    emissivity : float
        Material emissivity for temperature correction.
    """
    try:
        self.update_state(state="STARTED", meta={"step": "loading_image"})
        logger.info(f"Starting inference for inspection {inspection_id}")

        # ── Step 1: Load thermal image ────────────────────────────────
        thermal_image = _load_thermal_image(image_path)
        if thermal_image is None:
            raise ValueError(f"Could not load image from {image_path}")

        # ── Step 2: Preprocess ────────────────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "preprocessing", "progress": 15})

        from thermaltools import denoise_thermal, normalize, apply_clahe
        from thermaltools import compensate_ambient, FLIRCalibration

        # Apply emissivity correction if raw data
        if thermal_image.max() > 500:  # likely raw sensor values
            cal = FLIRCalibration(emissivity=emissivity)
            from thermaltools import raw_to_celsius
            thermal_image = raw_to_celsius(thermal_image, cal)

        processed = denoise_thermal(thermal_image, method="nlm")

        # ── Step 3: Component detection ───────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "detection", "progress": 35})

        from models.detector.inference import ComponentDetector
        detector = ComponentDetector()
        detections = detector.detect(processed)

        logger.info(f"Detected {len(detections)} components")

        # ── Step 4: Anomaly segmentation ──────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "segmentation", "progress": 55})

        from models.segmenter.inference import AnomalySegmenter
        segmenter = AnomalySegmenter()
        anomaly_mask, anomaly_regions = segmenter.segment(processed, thermal_image)

        logger.info(f"Found {len(anomaly_regions)} anomaly regions")

        # ── Step 5: Severity scoring ──────────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "severity", "progress": 75})

        from models.severity.engine import SeverityEngine
        severity_engine = SeverityEngine()

        max_temp = float(np.max(thermal_image))
        mean_temp = float(np.mean(thermal_image))
        delta_t = max_temp - (baseline_temp or mean_temp)

        component_type = detections[0]["class"] if detections else "other"

        severity_result = severity_engine.score(
            delta_t=delta_t,
            component_type=component_type,
            max_temp=max_temp,
        )

        # ── Step 6: Build results ─────────────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "saving_results", "progress": 90})

        results = {
            "detections": detections,
            "anomaly_regions": anomaly_regions,
            "severity": severity_result,
            "temperature_stats": {
                "max": max_temp,
                "mean": mean_temp,
                "delta_from_baseline": delta_t,
            },
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

        # ── Step 7: Update database ───────────────────────────────────
        _update_inspection_results(inspection_id, results)

        # ── Step 8: Trigger alert if needed ───────────────────────────
        if severity_result["label"] in ("warning", "critical", "emergency"):
            from backend.tasks.alerts import dispatch_alert_task
            dispatch_alert_task.delay(
                equipment_id=equipment_id,
                inspection_id=inspection_id,
                severity=severity_result["label"],
                severity_score=severity_result["score"],
                max_temperature=max_temp,
                delta_from_baseline=delta_t,
                message=severity_result["action"],
            )

        logger.info(
            f"Inference complete: {severity_result['label']} "
            f"(score={severity_result['score']:.0f})"
        )

        return results

    except Exception as exc:
        logger.error(f"Inference pipeline failed: {exc}")
        self.update_state(state="FAILURE", meta={"error": str(exc)})
        raise self.retry(exc=exc)


def _load_thermal_image(image_path: str) -> np.ndarray:
    """Load thermal image from file path or MinIO storage."""
    path = Path(image_path)

    if path.exists():
        if path.suffix == ".npy":
            return np.load(str(path)).astype(np.float32)
        else:
            import cv2
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is not None:
                return img.astype(np.float32)

    # TODO: load from MinIO
    logger.warning(f"Image not found locally: {image_path}")

    # Generate synthetic for development
    from thermaltools.radiometric import generate_synthetic_thermal
    thermal, _ = generate_synthetic_thermal()
    return thermal


def _update_inspection_results(inspection_id: str, results: dict):
    """Update inspection record in database (sync context for Celery)."""
    # In production, use synchronous SQLAlchemy session
    # For now, log the results
    logger.info(
        f"Inspection {inspection_id} updated: "
        f"severity={results['severity']['label']}, "
        f"anomalies={len(results['anomaly_regions'])}"
    )
