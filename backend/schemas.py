"""
backend.schemas
===============
Pydantic v2 request/response schemas for all API endpoints.
"""

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from backend.models.equipment import (
    EquipmentStatus, EquipmentType, InspectionStatus, SeverityLevel, UserRole,
)


# ── Shared base ───────────────────────────────────────────────────────────────

class OrmBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ── Equipment ─────────────────────────────────────────────────────────────────

class EquipmentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    equipment_type: EquipmentType
    location: Optional[str] = None
    facility_id: Optional[str] = None
    floor_map_x: Optional[float] = None
    floor_map_y: Optional[float] = None
    emissivity: float = Field(default=0.95, ge=0.01, le=1.0)
    metadata_: Optional[dict[str, Any]] = Field(default=None, alias="metadata")


class EquipmentUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    location: Optional[str] = None
    emissivity: Optional[float] = Field(None, ge=0.01, le=1.0)
    status: Optional[EquipmentStatus] = None
    baseline_temp_celsius: Optional[float] = None
    metadata_: Optional[dict[str, Any]] = Field(default=None, alias="metadata")


class EquipmentResponse(OrmBase):
    id: uuid.UUID
    name: str
    equipment_type: EquipmentType
    location: Optional[str]
    facility_id: Optional[str]
    floor_map_x: Optional[float]
    floor_map_y: Optional[float]
    emissivity: float
    baseline_temp_celsius: Optional[float]
    baseline_established: bool
    status: EquipmentStatus
    created_at: datetime
    updated_at: datetime


class EquipmentListResponse(BaseModel):
    items: list[EquipmentResponse]
    total: int
    page: int
    page_size: int


# ── Inspection ─────────────────────────────────────────────────────────────────

class InspectionCreate(BaseModel):
    equipment_id: uuid.UUID
    notes: Optional[str] = None


class InspectionResponse(OrmBase):
    id: uuid.UUID
    equipment_id: uuid.UUID
    inspected_by: Optional[str]
    status: InspectionStatus
    results: Optional[dict[str, Any]]
    max_temperature_celsius: Optional[float]
    mean_temperature_celsius: Optional[float]
    anomaly_count: int
    overall_severity: Optional[SeverityLevel]
    report_path: Optional[str]
    notes: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime]
    task_id: Optional[str]


class InspectionListResponse(BaseModel):
    items: list[InspectionResponse]
    total: int
    page: int
    page_size: int


# ── Alert ─────────────────────────────────────────────────────────────────────

class AlertAcknowledgeRequest(BaseModel):
    acknowledged_by: str
    resolution_notes: Optional[str] = None


class AlertResponse(OrmBase):
    id: uuid.UUID
    equipment_id: uuid.UUID
    inspection_id: Optional[uuid.UUID]
    severity: SeverityLevel
    severity_score: Optional[float]
    max_temperature_celsius: float
    delta_from_baseline: Optional[float]
    message: str
    component_region: Optional[str]
    acknowledged: bool
    acknowledged_by: Optional[str]
    acknowledged_at: Optional[datetime]
    resolved: bool
    created_at: datetime


class AlertListResponse(BaseModel):
    items: list[AlertResponse]
    total: int
    unacknowledged_count: int


# ── Temperature Time-Series ───────────────────────────────────────────────────

class TemperatureReadingResponse(OrmBase):
    id: int
    equipment_id: uuid.UUID
    timestamp: datetime
    temperature_celsius: float
    max_temperature_celsius: Optional[float]
    min_temperature_celsius: Optional[float]
    component_region: Optional[str]
    ambient_temperature_celsius: Optional[float]


class TemperatureTrendResponse(BaseModel):
    equipment_id: uuid.UUID
    readings: list[TemperatureReadingResponse]
    baseline_temp: Optional[float]
    trend_slope: Optional[float]   # °C per hour — positive = heating trend
    forecast_24h: Optional[float]  # predicted temperature in 24 hours
    forecast_48h: Optional[float]
    days_to_threshold: Optional[float]  # estimated days until warning threshold


# ── Report ────────────────────────────────────────────────────────────────────

class ReportResponse(BaseModel):
    inspection_id: uuid.UUID
    report_url: str           # pre-signed MinIO URL for download
    generated_at: datetime
    equipment_name: str
    overall_severity: Optional[SeverityLevel]
    anomaly_count: int


# ── Auth ──────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8)
    full_name: Optional[str] = None
    role: UserRole = UserRole.VIEWER
    facility_ids: list[str] = []

    @field_validator("password")
    @classmethod
    def password_strength(cls, v: str) -> str:
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit")
        return v


class UserResponse(OrmBase):
    id: uuid.UUID
    email: str
    full_name: Optional[str]
    role: UserRole
    facility_ids: list[str]
    is_active: bool
    created_at: datetime


# ── Common ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    redis: str
    minio: str


class MessageResponse(BaseModel):
    message: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
