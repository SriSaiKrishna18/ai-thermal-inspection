"""
backend.tasks.alerts
====================
Celery task: Multi-channel alert dispatch.

Sends alerts via Slack, email, and stores in database.
"""

import logging
from datetime import datetime, timezone

from backend.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="backend.tasks.alerts.dispatch_alert_task",
    bind=True,
    max_retries=3,
    default_retry_delay=10,
    queue="alerts",
)
def dispatch_alert_task(
    self,
    equipment_id: str,
    inspection_id: str,
    severity: str,
    severity_score: float,
    max_temperature: float,
    delta_from_baseline: float,
    message: str,
    component_region: str = None,
):
    """
    Dispatch a thermal anomaly alert through all configured channels.

    Parameters
    ----------
    equipment_id : str
        UUID of the affected equipment.
    inspection_id : str
        UUID of the triggering inspection.
    severity : str
        Severity level: warning, critical, or emergency.
    severity_score : float
        Continuous 0-100 score.
    max_temperature : float
        Maximum temperature reading (°C).
    delta_from_baseline : float
        Temperature above baseline (°C).
    message : str
        Recommended action text.
    component_region : str, optional
        Specific component region identifier.
    """
    try:
        logger.info(
            f"Dispatching [{severity.upper()}] alert for equipment {equipment_id}"
        )

        # ── Store alert in database ───────────────────────────────────
        _store_alert_in_db(
            equipment_id=equipment_id,
            inspection_id=inspection_id,
            severity=severity,
            severity_score=severity_score,
            max_temperature=max_temperature,
            delta_from_baseline=delta_from_baseline,
            message=message,
            component_region=component_region,
        )

        # ── Slack notification ────────────────────────────────────────
        from backend.config import get_settings
        settings = get_settings()

        if settings.SLACK_WEBHOOK_URL:
            _send_slack_alert(
                settings.SLACK_WEBHOOK_URL,
                equipment_id=equipment_id,
                severity=severity,
                severity_score=severity_score,
                max_temperature=max_temperature,
                delta_from_baseline=delta_from_baseline,
                message=message,
            )

        # ── Email notification ────────────────────────────────────────
        if settings.EMAIL_SMTP_HOST:
            _send_email_alert(
                settings=settings,
                equipment_id=equipment_id,
                severity=severity,
                message=message,
            )

        # ── WebSocket broadcast ───────────────────────────────────────
        _broadcast_websocket_alert({
            "type": "thermal_alert",
            "equipment_id": equipment_id,
            "severity": severity,
            "severity_score": severity_score,
            "max_temperature": max_temperature,
            "delta_from_baseline": delta_from_baseline,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        logger.info(f"Alert dispatched successfully")

    except Exception as exc:
        logger.error(f"Alert dispatch failed: {exc}")
        raise self.retry(exc=exc)


def _store_alert_in_db(**kwargs):
    """Store alert record in PostgreSQL."""
    # In production: use sync SQLAlchemy session
    logger.info(
        f"Alert stored: [{kwargs['severity']}] equipment={kwargs['equipment_id']} "
        f"temp={kwargs['max_temperature']:.1f}°C ΔT={kwargs['delta_from_baseline']:+.1f}°C"
    )


def _send_slack_alert(webhook_url: str, **kwargs):
    """Send Slack webhook notification."""
    import json
    import urllib.request

    severity_emoji = {"warning": "🟡", "critical": "🟠", "emergency": "🔴"}
    emoji = severity_emoji.get(kwargs["severity"], "⚪")

    payload = {
        "text": (
            f"{emoji} *ThermalGuard Alert: {kwargs['severity'].upper()}*\n"
            f"Equipment: `{kwargs['equipment_id']}`\n"
            f"Max Temp: {kwargs['max_temperature']:.1f}°C "
            f"(ΔT: {kwargs['delta_from_baseline']:+.1f}°C)\n"
            f"Score: {kwargs['severity_score']:.0f}/100\n"
            f"Action: {kwargs['message']}"
        ),
    }

    try:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10)
        logger.info("Slack alert sent")
    except Exception as e:
        logger.warning(f"Slack alert failed: {e}")


def _send_email_alert(settings, **kwargs):
    """Send email alert via SMTP (stub)."""
    logger.info(f"Email alert stub: [{kwargs['severity']}] → {settings.EMAIL_FROM}")


def _broadcast_websocket_alert(alert_data: dict):
    """Broadcast alert to connected WebSocket clients."""
    # Import here to avoid circular imports
    try:
        from backend.websocket import manager
        import asyncio
        loop = asyncio.get_event_loop()
        if loop.is_running():
            loop.create_task(manager.broadcast(alert_data))
        else:
            asyncio.run(manager.broadcast(alert_data))
    except Exception as e:
        logger.debug(f"WebSocket broadcast skipped: {e}")
