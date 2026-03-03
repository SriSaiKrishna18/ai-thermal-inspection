"""
models.severity.rules
=====================
NETA MTS / IEC TR 62271-303 rule engine for thermal severity classification.

Implements industry-standard delta-T (ΔT above baseline/ambient) thresholds
with per-component-type overrides for equipment-specific risk assessment.

Standards Reference
-------------------
- NETA MTS (Maintenance Testing Specifications): Defines thermal severity
  by ΔT above ambient for electrical equipment inspection.
- IEC TR 62271-303: Thermal classification for high-voltage switchgear.

Limitation
----------
When operating on uncalibrated 8-bit JPEG images (proxy mode), ΔT values
are derived from pixel intensities as proxies, not actual temperatures.
Severity scores in proxy mode carry lower confidence.
"""

from dataclasses import dataclass, field
from typing import Optional


# ── NETA MTS Standard Severity Levels ─────────────────────────────────────────
# Based on NETA MTS delta-T thresholds for electrical equipment.
# Delta T = measured temperature - ambient or baseline temperature.

DEFAULT_THRESHOLDS = {
    "normal":    {"min_delta": 0.0,  "max_delta": 10.0},
    "warning":   {"min_delta": 10.0, "max_delta": 20.0},
    "critical":  {"min_delta": 20.0, "max_delta": 40.0},
    "emergency": {"min_delta": 40.0, "max_delta": float("inf")},
}

# Component-specific threshold adjustments (some are more sensitive)
COMPONENT_THRESHOLDS = {
    "bearing": {
        "normal":    {"min_delta": 0.0,  "max_delta": 8.0},
        "warning":   {"min_delta": 8.0,  "max_delta": 15.0},
        "critical":  {"min_delta": 15.0, "max_delta": 30.0},
        "emergency": {"min_delta": 30.0, "max_delta": float("inf")},
    },
    "circuit_breaker": {
        "normal":    {"min_delta": 0.0,  "max_delta": 5.0},
        "warning":   {"min_delta": 5.0,  "max_delta": 15.0},
        "critical":  {"min_delta": 15.0, "max_delta": 25.0},
        "emergency": {"min_delta": 25.0, "max_delta": float("inf")},
    },
    "transformer": {
        "normal":    {"min_delta": 0.0,  "max_delta": 15.0},
        "warning":   {"min_delta": 15.0, "max_delta": 30.0},
        "critical":  {"min_delta": 30.0, "max_delta": 50.0},
        "emergency": {"min_delta": 50.0, "max_delta": float("inf")},
    },
    "motor": {
        "normal":    {"min_delta": 0.0,  "max_delta": 12.0},
        "warning":   {"min_delta": 12.0, "max_delta": 25.0},
        "critical":  {"min_delta": 25.0, "max_delta": 45.0},
        "emergency": {"min_delta": 45.0, "max_delta": float("inf")},
    },
    "server_rack": {
        "normal":    {"min_delta": 0.0,  "max_delta": 7.0},
        "warning":   {"min_delta": 7.0,  "max_delta": 15.0},
        "critical":  {"min_delta": 15.0, "max_delta": 25.0},
        "emergency": {"min_delta": 25.0, "max_delta": float("inf")},
    },
}

# Recommended actions per severity level
RECOMMENDED_ACTIONS = {
    "normal": "No action required. Continue routine monitoring schedule.",
    "warning": (
        "Schedule inspection within 1-2 weeks. Increase monitoring frequency. "
        "Check for loose connections, ventilation blockage, or load imbalance."
    ),
    "critical": (
        "Schedule maintenance within 48 hours. Reduce load if possible. "
        "Inspect for insulation degradation, overloading, or mechanical wear. "
        "Notify maintenance supervisor."
    ),
    "emergency": (
        "IMMEDIATE ACTION REQUIRED. Consider shutting down equipment. "
        "Dispatch maintenance team urgently. Risk of fire, explosion, or "
        "catastrophic failure. Escalate to plant manager."
    ),
}


@dataclass
class RuleSeverityResult:
    """Result from rule-based severity assessment."""
    label: str                    # normal, warning, critical, emergency
    score: float                  # 0-100 severity score
    delta_t: float                # temperature delta from baseline
    component_type: str           # detected component class
    max_temperature: float        # maximum absolute temperature
    recommended_action: str       # human-readable action
    threshold_used: dict = field(default_factory=dict)  # which thresholds applied
    confidence: float = 1.0       # rule confidence (always 1.0 for rules)


def classify_severity(
    delta_t: float,
    component_type: str = "other",
    max_temp: float = 0.0,
) -> RuleSeverityResult:
    """
    Classify thermal anomaly severity using NETA MTS delta-T thresholds.

    Parameters
    ----------
    delta_t : float
        Temperature above baseline or ambient (°C).
    component_type : str
        Detected component class (for component-specific thresholds).
    max_temp : float
        Maximum absolute temperature reading.

    Returns
    -------
    RuleSeverityResult
        Complete severity assessment with label, score, and recommendation.
    """
    # Get appropriate thresholds for this component type
    thresholds = COMPONENT_THRESHOLDS.get(component_type, DEFAULT_THRESHOLDS)
    abs_delta = abs(delta_t)

    # Determine severity level
    label = "normal"
    for level in ["emergency", "critical", "warning", "normal"]:
        t = thresholds[level]
        if abs_delta >= t["min_delta"]:
            label = level
            break

    # Compute continuous severity score (0-100)
    score = _compute_score(abs_delta, thresholds)

    return RuleSeverityResult(
        label=label,
        score=score,
        delta_t=delta_t,
        component_type=component_type,
        max_temperature=max_temp,
        recommended_action=RECOMMENDED_ACTIONS[label],
        threshold_used=thresholds,
    )


def _compute_score(delta_t: float, thresholds: dict) -> float:
    """
    Compute a continuous 0-100 severity score.

    Maps ΔT to score ranges:
        Normal:    0-25
        Warning:   25-50
        Critical:  50-75
        Emergency: 75-100
    """
    ranges = [
        ("normal",    0,  25),
        ("warning",   25, 50),
        ("critical",  50, 75),
        ("emergency", 75, 100),
    ]

    for level, score_min, score_max in ranges:
        t = thresholds[level]
        if t["min_delta"] <= delta_t < t["max_delta"]:
            # Linear interpolation within the range
            if t["max_delta"] == float("inf"):
                # Emergency: asymptotic approach to 100
                excess = delta_t - t["min_delta"]
                return min(score_min + (score_max - score_min) * (1 - 1 / (1 + excess / 10)), 100)
            else:
                frac = (delta_t - t["min_delta"]) / (t["max_delta"] - t["min_delta"])
                return score_min + frac * (score_max - score_min)

    return 100.0  # fallback: maximum severity


# ── Proxy Mode (uncalibrated JPEG) ────────────────────────────────────────────

# When radiometric data is unavailable, pixel intensities are used as proxies.
# These thresholds map 8-bit intensity to approximate severity levels.
# WARNING: These are NOT calibrated temperatures. Results carry lower confidence.
PROXY_THRESHOLDS = {
    "normal":    {"min_val": 0,   "max_val": 160},
    "warning":   {"min_val": 160, "max_val": 200},
    "critical":  {"min_val": 200, "max_val": 230},
    "emergency": {"min_val": 230, "max_val": 256},
}


def classify_severity_proxy(
    max_pixel_value: float,
    component_type: str = "other",
) -> RuleSeverityResult:
    """
    Classify severity from uncalibrated pixel intensity (proxy mode).

    This is used when no radiometric calibration data is available
    (e.g., standard JPEG from FLIR ADAS v2). Results are explicitly
    flagged as proxy-mode with reduced confidence.

    Parameters
    ----------
    max_pixel_value : float
        Maximum pixel intensity (0-255 for 8-bit images).
    component_type : str
        Component class (used for documentation, not threshold selection
        in proxy mode since pixel values don't correspond to temperatures).

    Returns
    -------
    RuleSeverityResult
        Severity with confidence=0.5 to indicate proxy mode.
    """
    val = min(max(float(max_pixel_value), 0), 255)

    label = "normal"
    for level in ["emergency", "critical", "warning", "normal"]:
        t = PROXY_THRESHOLDS[level]
        if val >= t["min_val"]:
            label = level
            break

    # Map to score: 0-100 based on position within 0-255 range
    score = min((val / 255.0) * 100.0, 100.0)

    return RuleSeverityResult(
        label=label,
        score=round(score, 1),
        delta_t=0.0,  # unknown in proxy mode
        component_type=component_type,
        max_temperature=0.0,  # unknown in proxy mode
        recommended_action=RECOMMENDED_ACTIONS[label] + (
            " [PROXY MODE: severity based on pixel intensity, "
            "not calibrated temperature. Verify with calibrated instrument.]"
        ),
        threshold_used=PROXY_THRESHOLDS,
        confidence=0.5,  # reduced confidence for proxy mode
    )
