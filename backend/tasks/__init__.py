# backend.tasks package
from backend.tasks.inference import run_inference_pipeline
from backend.tasks.alerts import dispatch_alert_task
from backend.tasks.reports import generate_report_task
