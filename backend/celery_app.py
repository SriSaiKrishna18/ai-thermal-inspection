"""
backend.celery_app
==================
Celery application configuration for async task processing.

Tasks:
  - Thermal image inference pipeline
  - Alert dispatch
  - PDF report generation
  - Temperature trend analysis
"""

import logging
from celery import Celery

from backend.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

# ── Celery app ────────────────────────────────────────────────────────────────

celery_app = Celery(
    "thermalguard",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    # Serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,

    # Task settings
    task_track_started=True,
    task_time_limit=300,           # 5 minute hard limit per task
    task_soft_time_limit=240,      # 4 minute soft limit
    task_acks_late=True,           # ack after completion (prevents lost tasks)
    worker_prefetch_multiplier=1,  # one task at a time per worker

    # Result settings
    result_expires=3600,           # 1 hour result TTL

    # Retry settings
    task_default_retry_delay=30,   # 30 seconds between retries
    task_max_retries=3,

    # Queue configuration
    task_routes={
        "backend.tasks.inference.*": {"queue": "inference"},
        "backend.tasks.alerts.*": {"queue": "alerts"},
        "backend.tasks.reports.*": {"queue": "reports"},
    },
    task_default_queue="default",
)

# Auto-discover tasks from the tasks module
celery_app.autodiscover_tasks(["backend.tasks"])
