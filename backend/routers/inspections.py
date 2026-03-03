"""
backend.routers.inspections
============================
Thermal image upload and inspection management endpoints.
"""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from backend.database import get_db
from backend.models.equipment import Inspection, InspectionStatus
from backend.schemas import (
    InspectionCreate, InspectionResponse, InspectionListResponse, MessageResponse,
)

router = APIRouter(prefix="/inspections", tags=["Inspections"])


@router.post("/", response_model=InspectionResponse, status_code=201)
async def create_inspection(
    payload: InspectionCreate,
    db: AsyncSession = Depends(get_db),
):
    """Create a new inspection record for a piece of equipment."""
    inspection = Inspection(
        equipment_id=payload.equipment_id,
        notes=payload.notes,
        status=InspectionStatus.PENDING,
    )
    db.add(inspection)
    await db.flush()
    await db.refresh(inspection)
    return inspection


@router.post("/{inspection_id}/upload", response_model=InspectionResponse)
async def upload_thermal_image(
    inspection_id: uuid.UUID,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a thermal image for an existing inspection.
    Triggers the AI inference pipeline asynchronously.
    """
    result = await db.execute(
        select(Inspection).where(Inspection.id == inspection_id)
    )
    inspection = result.scalar_one_or_none()
    if not inspection:
        raise HTTPException(status_code=404, detail="Inspection not found")

    # TODO Phase 3: Save to MinIO, trigger Celery task
    # file_path = await storage_service.upload(file, bucket="thermal-images")
    # task = inference_task.delay(str(inspection_id), file_path)
    # inspection.task_id = task.id

    inspection.status = InspectionStatus.PROCESSING
    inspection.thermal_image_path = f"thermal-images/{inspection_id}/{file.filename}"
    await db.flush()
    await db.refresh(inspection)
    return inspection


@router.get("/", response_model=InspectionListResponse)
async def list_inspections(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    equipment_id: Optional[uuid.UUID] = None,
    status: Optional[InspectionStatus] = None,
    db: AsyncSession = Depends(get_db),
):
    """List inspections with optional filters."""
    query = select(Inspection)
    count_query = select(func.count(Inspection.id))

    if equipment_id:
        query = query.where(Inspection.equipment_id == equipment_id)
        count_query = count_query.where(Inspection.equipment_id == equipment_id)
    if status:
        query = query.where(Inspection.status == status)
        count_query = count_query.where(Inspection.status == status)

    total = (await db.execute(count_query)).scalar()
    query = query.order_by(Inspection.created_at.desc())
    items = (await db.execute(
        query.offset((page - 1) * page_size).limit(page_size)
    )).scalars().all()

    return InspectionListResponse(
        items=items, total=total, page=page, page_size=page_size,
    )


@router.get("/{inspection_id}", response_model=InspectionResponse)
async def get_inspection(
    inspection_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get a single inspection by ID."""
    result = await db.execute(
        select(Inspection).where(Inspection.id == inspection_id)
    )
    inspection = result.scalar_one_or_none()
    if not inspection:
        raise HTTPException(status_code=404, detail="Inspection not found")
    return inspection
