"""
mlops.monitoring
================
Prometheus metrics and Grafana-compatible monitoring for ThermalGuard AI.

Exposes metrics for:
  - Inference latency (per model)
  - Equipment temperature readings
  - Alert frequency
  - Model prediction confidence
  - API request rates
"""

import logging
import time
from functools import wraps
from typing import Callable

logger = logging.getLogger(__name__)

try:
    from prometheus_client import (
        Counter, Histogram, Gauge, Summary, Info,
        generate_latest, CollectorRegistry, REGISTRY,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning("prometheus_client not installed. Metrics unavailable.")


# ── Metric definitions ───────────────────────────────────────────────────────

if PROMETHEUS_AVAILABLE:
    # Inference metrics
    INFERENCE_LATENCY = Histogram(
        'thermalguard_inference_latency_seconds',
        'AI inference pipeline latency',
        ['model', 'device'],
        buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    )
    INFERENCE_TOTAL = Counter(
        'thermalguard_inference_total',
        'Total inference runs',
        ['model', 'status'],
    )
    PREDICTION_CONFIDENCE = Histogram(
        'thermalguard_prediction_confidence',
        'Model prediction confidence distribution',
        ['model'],
        buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    )

    # Temperature metrics
    EQUIPMENT_TEMPERATURE = Gauge(
        'thermalguard_equipment_temperature_celsius',
        'Current equipment temperature',
        ['equipment_id', 'component_type'],
    )
    TEMPERATURE_DELTA = Gauge(
        'thermalguard_temperature_delta_celsius',
        'Temperature above baseline',
        ['equipment_id'],
    )

    # Alert metrics
    ALERT_TOTAL = Counter(
        'thermalguard_alerts_total',
        'Total alerts generated',
        ['severity'],
    )
    ACTIVE_ALERTS = Gauge(
        'thermalguard_active_alerts',
        'Number of currently active alerts',
        ['severity'],
    )

    # API metrics
    API_REQUEST_LATENCY = Histogram(
        'thermalguard_api_request_latency_seconds',
        'API request latency',
        ['method', 'endpoint', 'status_code'],
        buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
    )
    API_REQUEST_TOTAL = Counter(
        'thermalguard_api_requests_total',
        'Total API requests',
        ['method', 'endpoint', 'status_code'],
    )

    # System info
    SYSTEM_INFO = Info('thermalguard', 'ThermalGuard AI system information')
    SYSTEM_INFO.info({
        'version': '0.2.0',
        'models': 'detector,segmenter,severity,forecaster',
    })


# ── Helper functions ─────────────────────────────────────────────────────────

def track_inference_latency(model_name: str, device: str = 'cpu'):
    """Decorator to track inference latency for a model."""
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not PROMETHEUS_AVAILABLE:
                return func(*args, **kwargs)
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                INFERENCE_TOTAL.labels(model=model_name, status='success').inc()
                return result
            except Exception as e:
                INFERENCE_TOTAL.labels(model=model_name, status='error').inc()
                raise
            finally:
                elapsed = time.perf_counter() - start
                INFERENCE_LATENCY.labels(model=model_name, device=device).observe(elapsed)
        return wrapper
    return decorator


def record_temperature(equipment_id: str, component_type: str, temp: float, baseline: float = None):
    """Record an equipment temperature reading."""
    if not PROMETHEUS_AVAILABLE:
        return
    EQUIPMENT_TEMPERATURE.labels(
        equipment_id=equipment_id,
        component_type=component_type,
    ).set(temp)
    if baseline is not None:
        TEMPERATURE_DELTA.labels(equipment_id=equipment_id).set(temp - baseline)


def record_alert(severity: str):
    """Record a new alert."""
    if not PROMETHEUS_AVAILABLE:
        return
    ALERT_TOTAL.labels(severity=severity).inc()
    ACTIVE_ALERTS.labels(severity=severity).inc()


def resolve_alert(severity: str):
    """Record an alert resolution."""
    if not PROMETHEUS_AVAILABLE:
        return
    ACTIVE_ALERTS.labels(severity=severity).dec()


def record_prediction_confidence(model: str, confidence: float):
    """Record model prediction confidence."""
    if not PROMETHEUS_AVAILABLE:
        return
    PREDICTION_CONFIDENCE.labels(model=model).observe(confidence)


def get_metrics() -> bytes:
    """Generate Prometheus-format metrics text."""
    if not PROMETHEUS_AVAILABLE:
        return b"# prometheus_client not installed\n"
    return generate_latest(REGISTRY)
