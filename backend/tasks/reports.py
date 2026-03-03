"""
backend.tasks.reports
=====================
Celery task: PDF inspection report generation.

Generates professional PDF reports using Jinja2 templates and WeasyPrint,
embedding thermal images, severity scores, and AI explanations.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from backend.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    name="backend.tasks.reports.generate_report_task",
    bind=True,
    max_retries=2,
    default_retry_delay=15,
    queue="reports",
)
def generate_report_task(
    self,
    inspection_id: str,
    equipment_name: str,
    results: dict,
    output_dir: str = "reports/output",
):
    """
    Generate a PDF inspection report from inference results.

    Parameters
    ----------
    inspection_id : str
        UUID of the inspection.
    equipment_name : str
        Name of the inspected equipment.
    results : dict
        Inference results from the pipeline task.
    output_dir : str
        Directory to save generated PDFs.
    """
    try:
        self.update_state(state="STARTED", meta={"step": "generating_html"})

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # ── Build report context ──────────────────────────────────────
        from models.explainability.report_context import generate_summary_report

        anomaly_count = len(results.get("anomaly_regions", []))
        severity_data = results.get("severity", {})
        temp_stats = results.get("temperature_stats", {})

        severity_dist = {"normal": 0, "warning": 0, "critical": 0, "emergency": 0}
        current_severity = severity_data.get("label", "normal")
        severity_dist[current_severity] = 1

        top_anomalies = []
        for region in results.get("anomaly_regions", [])[:5]:
            top_anomalies.append({
                "component": "Detected Region",
                "severity": current_severity,
                "delta_t": region.get("max_temp", 0) - temp_stats.get("mean", 0),
                "max_temp": region.get("max_temp", 0),
            })

        summary = generate_summary_report(
            equipment_name=equipment_name,
            inspection_date=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            total_components=len(results.get("detections", [])),
            anomaly_count=anomaly_count,
            severity_distribution=severity_dist,
            top_anomalies=top_anomalies,
        )

        # ── Render HTML ───────────────────────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "rendering_html", "progress": 40})

        html_content = _render_report_html(
            inspection_id=inspection_id,
            equipment_name=equipment_name,
            summary=summary,
            severity_data=severity_data,
            temp_stats=temp_stats,
            detections=results.get("detections", []),
            anomaly_regions=results.get("anomaly_regions", []),
        )

        # ── Convert to PDF ────────────────────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "converting_pdf", "progress": 70})

        pdf_filename = f"inspection_{inspection_id}.pdf"
        pdf_path = output_path / pdf_filename

        try:
            from weasyprint import HTML
            HTML(string=html_content).write_pdf(str(pdf_path))
            logger.info(f"PDF report generated: {pdf_path}")
        except ImportError:
            # Fallback: save as HTML
            html_path = output_path / f"inspection_{inspection_id}.html"
            html_path.write_text(html_content, encoding="utf-8")
            pdf_path = html_path
            logger.info(f"WeasyPrint not available — saved as HTML: {html_path}")

        # ── Update database ───────────────────────────────────────────
        self.update_state(state="PROGRESS", meta={"step": "updating_db", "progress": 90})

        return {
            "report_path": str(pdf_path),
            "inspection_id": inspection_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as exc:
        logger.error(f"Report generation failed: {exc}")
        raise self.retry(exc=exc)


def _render_report_html(
    inspection_id: str,
    equipment_name: str,
    summary: str,
    severity_data: dict,
    temp_stats: dict,
    detections: list,
    anomaly_regions: list,
) -> str:
    """Render the inspection report as HTML."""
    severity_colors = {
        "normal": "#10b981",
        "warning": "#f59e0b",
        "critical": "#f97316",
        "emergency": "#ef4444",
    }
    severity_label = severity_data.get("label", "normal")
    severity_color = severity_colors.get(severity_label, "#6b7280")

    # Format anomaly rows
    anomaly_rows = ""
    for i, region in enumerate(anomaly_regions[:10], 1):
        anomaly_rows += f"""
        <tr>
            <td>{i}</td>
            <td>({region.get('centroid', [0,0])[0]:.0f}, {region.get('centroid', [0,0])[1]:.0f})</td>
            <td>{region.get('max_temp', 0):.1f}°C</td>
            <td>{region.get('mean_temp', 0):.1f}°C</td>
            <td>{region.get('p95_temp', 0):.1f}°C</td>
            <td>{region.get('area_pixels', 0)}</td>
        </tr>"""

    # Format detection rows
    detection_rows = ""
    for det in detections[:10]:
        bbox = det.get("bbox", [0, 0, 0, 0])
        detection_rows += f"""
        <tr>
            <td>{det.get('class', 'unknown').replace('_', ' ').title()}</td>
            <td>{det.get('confidence', 0):.1%}</td>
            <td>[{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>ThermalGuard AI — Inspection Report</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Inter', sans-serif; color: #1f2937; line-height: 1.6; padding: 40px; }}
        .header {{ text-align: center; margin-bottom: 40px; border-bottom: 3px solid {severity_color}; padding-bottom: 20px; }}
        .header h1 {{ font-size: 28px; font-weight: 700; }}
        .header .subtitle {{ color: #6b7280; margin-top: 5px; }}
        .severity-badge {{ display: inline-block; padding: 8px 24px; border-radius: 24px; background: {severity_color}; color: white; font-weight: 600; font-size: 18px; margin: 15px 0; }}
        .section {{ margin-bottom: 30px; }}
        .section h2 {{ font-size: 20px; font-weight: 600; margin-bottom: 15px; color: #111827; border-bottom: 1px solid #e5e7eb; padding-bottom: 8px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin-bottom: 25px; }}
        .stat-card {{ background: #f9fafb; border-radius: 8px; padding: 15px; text-align: center; border: 1px solid #e5e7eb; }}
        .stat-card .value {{ font-size: 24px; font-weight: 700; color: #111827; }}
        .stat-card .label {{ font-size: 12px; color: #6b7280; text-transform: uppercase; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
        th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e5e7eb; font-size: 13px; }}
        th {{ background: #f3f4f6; font-weight: 600; color: #374151; }}
        tr:nth-child(even) {{ background: #f9fafb; }}
        .summary-box {{ background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 8px; padding: 20px; white-space: pre-wrap; font-family: monospace; font-size: 12px; }}
        .footer {{ text-align: center; margin-top: 40px; color: #9ca3af; font-size: 12px; border-top: 1px solid #e5e7eb; padding-top: 15px; }}
        .recommendation {{ background: #fef3c7; border-left: 4px solid {severity_color}; padding: 15px 20px; border-radius: 0 8px 8px 0; margin: 15px 0; }}
        @media print {{ body {{ padding: 20px; }} .stats-grid {{ grid-template-columns: repeat(4, 1fr); }} }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🔥 ThermalGuard AI — Inspection Report</h1>
        <p class="subtitle">Automated Thermal Analysis Report</p>
        <div class="severity-badge">{severity_label.upper()}</div>
    </div>

    <div class="section">
        <h2>Equipment Information</h2>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="value">{equipment_name}</div>
                <div class="label">Equipment</div>
            </div>
            <div class="stat-card">
                <div class="value">{temp_stats.get('max', 0):.1f}°C</div>
                <div class="label">Max Temperature</div>
            </div>
            <div class="stat-card">
                <div class="value">{temp_stats.get('delta_from_baseline', 0):+.1f}°C</div>
                <div class="label">ΔT from Baseline</div>
            </div>
            <div class="stat-card">
                <div class="value">{severity_data.get('score', 0):.0f}/100</div>
                <div class="label">Severity Score</div>
            </div>
        </div>
    </div>

    <div class="section">
        <h2>Recommendation</h2>
        <div class="recommendation">
            {severity_data.get('action', 'No action required.')}
        </div>
    </div>

    <div class="section">
        <h2>Detected Components ({len(detections)})</h2>
        <table>
            <thead><tr><th>Component</th><th>Confidence</th><th>Bounding Box</th></tr></thead>
            <tbody>{detection_rows if detection_rows else '<tr><td colspan="3">No components detected</td></tr>'}</tbody>
        </table>
    </div>

    <div class="section">
        <h2>Anomaly Regions ({len(anomaly_regions)})</h2>
        <table>
            <thead><tr><th>#</th><th>Location</th><th>Max Temp</th><th>Mean Temp</th><th>P95 Temp</th><th>Area (px)</th></tr></thead>
            <tbody>{anomaly_rows if anomaly_rows else '<tr><td colspan="6">No anomalies detected</td></tr>'}</tbody>
        </table>
    </div>

    <div class="section">
        <h2>Analysis Summary</h2>
        <div class="summary-box">{summary}</div>
    </div>

    <div class="footer">
        <p>Generated by ThermalGuard AI • Inspection ID: {inspection_id}</p>
        <p>This report was automatically generated by AI analysis. Always verify critical findings with manual inspection.</p>
    </div>
</body>
</html>"""
