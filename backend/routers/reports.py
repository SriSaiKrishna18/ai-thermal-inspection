"""
backend.routers.reports
=======================
PDF report generation and download endpoints.
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from backend.database import get_db
from backend.models.equipment import Inspection
from backend.schemas import ReportResponse, MessageResponse

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.post("/{inspection_id}/generate", response_model=ReportResponse)
async def generate_report(
    inspection_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """
    Generate a PDF inspection report for a completed inspection.
    Includes AI findings, severity scores, thermal images, and recommendations.
    """
    result = await db.execute(
        select(Inspection).where(Inspection.id == inspection_id)
    )
    inspection = result.scalar_one_or_none()
    if not inspection:
        raise HTTPException(status_code=404, detail="Inspection not found")

    # TODO Phase 3: Use report_service to generate PDF
    # report_path = await report_service.generate(inspection)
    # return ReportResponse(...)

    from datetime import datetime, timezone
    return ReportResponse(
        inspection_id=inspection_id,
        report_url=f"/api/v1/reports/{inspection_id}/download",
        generated_at=datetime.now(timezone.utc),
        equipment_name="Equipment",
        overall_severity=inspection.overall_severity,
        anomaly_count=inspection.anomaly_count or 0,
    )


@router.get("/{inspection_id}/download")
async def download_report(
    inspection_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Download generated PDF report."""
    # TODO Phase 3: Stream PDF from MinIO
    raise HTTPException(
        status_code=501,
        detail="Report download will be available in Phase 3",
    )
