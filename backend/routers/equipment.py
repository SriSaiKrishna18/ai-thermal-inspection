"""
backend.routers.equipment
=========================
CRUD endpoints for industrial equipment management.
"""

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func

from backend.database import get_db
from backend.models.equipment import Equipment, EquipmentStatus, EquipmentType
from backend.schemas import (
    EquipmentCreate, EquipmentUpdate, EquipmentResponse, EquipmentListResponse,
    MessageResponse,
)

router = APIRouter(prefix="/equipment", tags=["Equipment"])


@router.post("/", response_model=EquipmentResponse, status_code=201)
async def create_equipment(
    payload: EquipmentCreate,
    db: AsyncSession = Depends(get_db),
):
    """Register a new piece of industrial equipment."""
    equipment = Equipment(
        name=payload.name,
        equipment_type=payload.equipment_type,
        location=payload.location,
        facility_id=payload.facility_id,
        floor_map_x=payload.floor_map_x,
        floor_map_y=payload.floor_map_y,
        emissivity=payload.emissivity,
        metadata_=payload.metadata_,
    )
    db.add(equipment)
    await db.flush()
    await db.refresh(equipment)
    return equipment


@router.get("/", response_model=EquipmentListResponse)
async def list_equipment(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    equipment_type: Optional[EquipmentType] = None,
    status: Optional[EquipmentStatus] = None,
    facility_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """List all equipment with optional filters and pagination."""
    query = select(Equipment)
    count_query = select(func.count(Equipment.id))

    if equipment_type:
        query = query.where(Equipment.equipment_type == equipment_type)
        count_query = count_query.where(Equipment.equipment_type == equipment_type)
    if status:
        query = query.where(Equipment.status == status)
        count_query = count_query.where(Equipment.status == status)
    if facility_id:
        query = query.where(Equipment.facility_id == facility_id)
        count_query = count_query.where(Equipment.facility_id == facility_id)

    total = (await db.execute(count_query)).scalar()
    items = (await db.execute(
        query.offset((page - 1) * page_size).limit(page_size)
    )).scalars().all()

    return EquipmentListResponse(
        items=items, total=total, page=page, page_size=page_size,
    )


@router.get("/{equipment_id}", response_model=EquipmentResponse)
async def get_equipment(
    equipment_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get a single equipment by ID."""
    result = await db.execute(select(Equipment).where(Equipment.id == equipment_id))
    equipment = result.scalar_one_or_none()
    if not equipment:
        raise HTTPException(status_code=404, detail="Equipment not found")
    return equipment


@router.patch("/{equipment_id}", response_model=EquipmentResponse)
async def update_equipment(
    equipment_id: uuid.UUID,
    payload: EquipmentUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Update equipment fields."""
    result = await db.execute(select(Equipment).where(Equipment.id == equipment_id))
    equipment = result.scalar_one_or_none()
    if not equipment:
        raise HTTPException(status_code=404, detail="Equipment not found")

    update_data = payload.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(equipment, field, value)
    await db.flush()
    await db.refresh(equipment)
    return equipment


@router.delete("/{equipment_id}", response_model=MessageResponse)
async def delete_equipment(
    equipment_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    """Decommission and delete equipment."""
    result = await db.execute(select(Equipment).where(Equipment.id == equipment_id))
    equipment = result.scalar_one_or_none()
    if not equipment:
        raise HTTPException(status_code=404, detail="Equipment not found")
    await db.delete(equipment)
    return MessageResponse(message=f"Equipment '{equipment.name}' deleted")
