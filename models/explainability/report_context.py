"""
models.explainability.report_context
=====================================
Natural language explanation generator for thermal anomaly reports.

Combines Grad-CAM spatial evidence and SHAP feature importance
into human-readable text that maintenance engineers can understand.
"""

from typing import Optional


def generate_explanation(
    severity_label: str,
    severity_score: float,
    delta_t: float,
    component_type: str,
    max_temperature: float,
    shap_result: Optional[dict] = None,
    has_gradcam: bool = False,
    trend_slope: Optional[float] = None,
    forecast_24h: Optional[float] = None,
) -> str:
    """
    Generate a plain-English explanation for why an anomaly was flagged.

    This text is included in PDF reports and alert notifications to give
    maintenance engineers actionable context.

    Parameters
    ----------
    severity_label : str
        Severity classification (normal/warning/critical/emergency).
    severity_score : float
        Continuous severity score (0-100).
    delta_t : float
        Temperature above baseline (°C).
    component_type : str
        Detected component type.
    max_temperature : float
        Maximum temperature reading (°C).
    shap_result : dict, optional
        SHAP explanation from SHAPExplainer.explain().
    has_gradcam : bool
        Whether Grad-CAM visualization is available.
    trend_slope : float, optional
        Temperature trend (°C/hour).
    forecast_24h : float, optional
        Predicted temperature in 24 hours.

    Returns
    -------
    str
        Human-readable explanation text.
    """
    # ── Header ────────────────────────────────────────────────────────
    severity_emoji = {
        "normal": "🟢",
        "warning": "🟡",
        "critical": "🟠",
        "emergency": "🔴",
    }
    emoji = severity_emoji.get(severity_label, "⚪")

    component_display = component_type.replace("_", " ").title()

    lines = [
        f"{emoji} Severity Assessment: {severity_label.upper()} "
        f"(Score: {severity_score:.0f}/100)",
        "",
        f"This {component_display} was flagged because:",
        "",
    ]

    # ── Temperature evidence ──────────────────────────────────────────
    reasons = []

    if delta_t > 0:
        reasons.append(
            f"• Temperature is {delta_t:+.1f}°C above the established baseline, "
            f"with a maximum reading of {max_temperature:.1f}°C."
        )
    else:
        reasons.append(
            f"• Current maximum temperature: {max_temperature:.1f}°C "
            f"(ΔT: {delta_t:+.1f}°C from baseline)."
        )

    # ── Trend evidence ────────────────────────────────────────────────
    if trend_slope is not None and abs(trend_slope) > 0.01:
        if trend_slope > 0:
            reasons.append(
                f"• Temperature is RISING at {trend_slope:.2f}°C/hour. "
                f"This upward trend indicates potential degradation."
            )
        else:
            reasons.append(
                f"• Temperature is declining at {abs(trend_slope):.2f}°C/hour "
                f"(cooling trend — may indicate recent mitigation)."
            )

    if forecast_24h is not None:
        reasons.append(
            f"• Forecasted temperature in 24 hours: {forecast_24h:.1f}°C."
        )

    # ── SHAP evidence ─────────────────────────────────────────────────
    if shap_result and shap_result.get("top_features"):
        reasons.append("")
        reasons.append("Key contributors to this severity classification:")

        for feat in shap_result["top_features"][:3]:
            name = feat["feature"].replace("_", " ").title()
            direction = feat["direction"]
            impact = feat["impact"]
            reasons.append(
                f"  → {name}: {direction} severity ({impact} impact)"
            )

    # ── Grad-CAM evidence ─────────────────────────────────────────────
    if has_gradcam:
        reasons.append("")
        reasons.append(
            "The Grad-CAM visualization (see attached image) highlights "
            "the spatial regions that triggered this detection. Brighter "
            "areas indicate stronger model attention."
        )

    # ── Recommendation ────────────────────────────────────────────────
    reasons.append("")
    recommendations = {
        "normal": "No immediate action required. Continue scheduled monitoring.",
        "warning": (
            "RECOMMENDED: Schedule an on-site inspection within 1-2 weeks. "
            "Check for loose connections, blocked ventilation, or abnormal loading."
        ),
        "critical": (
            "URGENT: Schedule maintenance within 48 hours. Reduce equipment load "
            "if possible. Inspect for insulation breakdown, overloading, or "
            "mechanical wear. Alert maintenance supervisor."
        ),
        "emergency": (
            "⚠️ IMMEDIATE ACTION: Consider shutting down this equipment NOW. "
            "Dispatch emergency maintenance team. Risk of fire, equipment damage, "
            "or personnel safety hazard. Escalate to plant management immediately."
        ),
    }
    reasons.append(f"Recommendation: {recommendations.get(severity_label, 'Review required.')}")

    lines.extend(reasons)
    return "\n".join(lines)


def generate_summary_report(
    equipment_name: str,
    inspection_date: str,
    total_components: int,
    anomaly_count: int,
    severity_distribution: dict,
    top_anomalies: list[dict],
) -> str:
    """
    Generate a summary report for an inspection event.

    Parameters
    ----------
    equipment_name : str
    inspection_date : str
    total_components : int
    anomaly_count : int
    severity_distribution : dict (label → count)
    top_anomalies : list[dict] with keys: component, severity, delta_t, max_temp

    Returns
    -------
    str
        Formatted summary text for inclusion in PDF reports.
    """
    lines = [
        "═" * 60,
        f"  THERMAL INSPECTION REPORT",
        f"  Equipment: {equipment_name}",
        f"  Date: {inspection_date}",
        "═" * 60,
        "",
        f"Components Inspected: {total_components}",
        f"Anomalies Detected:   {anomaly_count}",
        "",
        "Severity Distribution:",
    ]

    severity_emoji = {"normal": "🟢", "warning": "🟡", "critical": "🟠", "emergency": "🔴"}
    for level in ["emergency", "critical", "warning", "normal"]:
        count = severity_distribution.get(level, 0)
        emoji = severity_emoji.get(level, "⚪")
        bar = "█" * count + "░" * (20 - min(count, 20))
        lines.append(f"  {emoji} {level:12s}: {count:3d}  {bar}")

    if top_anomalies:
        lines.append("")
        lines.append("Top Anomalies (by severity):")
        lines.append("─" * 60)
        for i, anom in enumerate(top_anomalies[:5], 1):
            lines.append(
                f"  {i}. {anom.get('component', 'Unknown'):20s} | "
                f"{anom.get('severity', 'N/A'):10s} | "
                f"ΔT: {anom.get('delta_t', 0):+.1f}°C | "
                f"Max: {anom.get('max_temp', 0):.1f}°C"
            )

    lines.append("")
    lines.append("═" * 60)

    return "\n".join(lines)
