"""
backend.services.alert_service
===============================
Multi-channel alert dispatch: Slack, email, SMS, webhooks.
"""

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class AlertPayload:
    """Structured alert data for dispatch."""
    equipment_name: str
    equipment_id: str
    severity: str
    severity_score: float
    max_temperature: float
    delta_from_baseline: float
    message: str
    recommended_action: str
    image_url: Optional[str] = None
    report_url: Optional[str] = None


class AlertService:
    """Dispatches alerts through configured channels."""

    def __init__(self, config=None):
        from backend.config import get_settings
        self._settings = config or get_settings()

    async def dispatch(self, alert: AlertPayload) -> dict:
        """Send alert through all configured channels."""
        results = {}

        if self._settings.SLACK_WEBHOOK_URL:
            results["slack"] = await self._send_slack(alert)

        if self._settings.EMAIL_SMTP_HOST:
            results["email"] = await self._send_email(alert)

        logger.info(
            f"Alert dispatched: [{alert.severity.upper()}] "
            f"{alert.equipment_name} — {alert.message}"
        )
        return results

    async def _send_slack(self, alert: AlertPayload) -> bool:
        """Send Slack webhook notification."""
        severity_emoji = {
            "normal": "🟢", "warning": "🟡",
            "critical": "🟠", "emergency": "🔴",
        }
        emoji = severity_emoji.get(alert.severity, "⚪")

        payload = {
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": f"{emoji} ThermalGuard Alert: {alert.severity.upper()}",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Equipment:*\n{alert.equipment_name}"},
                        {"type": "mrkdwn", "text": f"*Max Temp:*\n{alert.max_temperature:.1f}°C"},
                        {"type": "mrkdwn", "text": f"*ΔT:*\n{alert.delta_from_baseline:+.1f}°C"},
                        {"type": "mrkdwn", "text": f"*Score:*\n{alert.severity_score:.0f}/100"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Recommended Action:*\n{alert.recommended_action}",
                    },
                },
            ],
        }

        try:
            import httpx
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self._settings.SLACK_WEBHOOK_URL, json=payload, timeout=10,
                )
                return resp.status_code == 200
        except Exception as e:
            logger.error(f"Slack alert failed: {e}")
            return False

    async def _send_email(self, alert: AlertPayload) -> bool:
        """Send email alert via SMTP."""
        # TODO: implement with aiosmtplib
        logger.info(f"Email alert stub: {alert.message}")
        return True
