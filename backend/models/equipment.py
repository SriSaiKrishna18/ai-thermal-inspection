"""
backend.models.equipment
========================
SQLAlchemy ORM models for all ThermalGuard entities.

Table overview:
  - equipment        : Registered industrial equipment/assets
  - inspections      : Individual thermal inspection events
  - alerts           : Generated anomaly alerts
  - temperature_readings : Time-series temperature data
  - users            : Authentication / RBAC
"""

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean, Column, DateTime, Enum, Float, ForeignKey,
    Index, Integer, String, Text, JSON, Uuid, func,
)
from sqlalchemy.orm import relationship

from backend.database import Base


# ── Enums ─────────────────────────────────────────────────────────────────────

class EquipmentType(str, enum.Enum):
    MOTOR = "motor"
    TRANSFORMER = "transformer"
    ELECTRICAL_PANEL = "electrical_panel"
    BEARING = "bearing"
    PUMP = "pump"
    COMPRESSOR = "compressor"
    CIRCUIT_BREAKER = "circuit_breaker"
    SERVER_RACK = "server_rack"
    PIPE = "pipe"
    OTHER = "other"


class EquipmentStatus(str, enum.Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    MAINTENANCE = "maintenance"
    DECOMMISSIONED = "decommissioned"


class SeverityLevel(str, enum.Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class InspectionStatus(str, enum.Enum):
    PENDING = "pending"        # image uploaded, inference queued
    PROCESSING = "processing"  # inference in progress
    COMPLETED = "completed"    # results available
    FAILED = "failed"          # inference error


# ── Equipment ─────────────────────────────────────────────────────────────────

class Equipment(Base):
    __tablename__ = "equipment"

    id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    equipment_type = Column(Enum(EquipmentType), nullable=False)
    location = Column(String(500), nullable=True)           # physical location description
    facility_id = Column(String(100), nullable=True)        # e.g. "PLANT-A", "DATACENTER-1"
    floor_map_x = Column(Float, nullable=True)              # position on floor map
    floor_map_y = Column(Float, nullable=True)
    emissivity = Column(Float, default=0.95)                # surface emissivity for correction
    baseline_temp_celsius = Column(Float, nullable=True)    # learned normal operating temp
    baseline_established = Column(Boolean, default=False)
    status = Column(Enum(EquipmentStatus), default=EquipmentStatus.ACTIVE)
    metadata_ = Column("metadata", JSON, default=dict)     # flexible extra fields
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    # Relationships
    inspections = relationship("Inspection", back_populates="equipment", cascade="all, delete-orphan")
    alerts = relationship("Alert", back_populates="equipment", cascade="all, delete-orphan")
    temperature_readings = relationship("TemperatureReading", back_populates="equipment",
                                        cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Equipment id={self.id} name={self.name!r} type={self.equipment_type}>"


# ── Inspection ─────────────────────────────────────────────────────────────────

class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    equipment_id = Column(Uuid, ForeignKey("equipment.id", ondelete="CASCADE"),
                          nullable=False)
    inspected_by = Column(String(255), nullable=True)       # user id or name
    status = Column(Enum(InspectionStatus), default=InspectionStatus.PENDING)

    # Storage paths
    thermal_image_path = Column(String(1000), nullable=True)      # MinIO object path
    raw_data_path = Column(String(1000), nullable=True)           # raw radiometric data

    # Inference results (stored as structured JSON)
    results = Column(JSON, nullable=True)
    # Expected results schema:
    # {
    #   "detections": [{"bbox": [...], "label": "motor", "confidence": 0.92}],
    #   "anomalies": [{"bbox": [...], "max_temp": 85.3, "mean_temp": 72.1, "severity": "critical"}],
    #   "overall_severity": "critical",
    #   "severity_score": 78.5,
    #   "temperature_stats": {"min": 22.1, "max": 85.3, "mean": 35.2},
    #   "recommendations": ["Schedule immediate maintenance for motor bearing"],
    #   "processing_time_ms": 142
    # }

    # Temperature summary
    max_temperature_celsius = Column(Float, nullable=True)
    mean_temperature_celsius = Column(Float, nullable=True)
    anomaly_count = Column(Integer, default=0)
    overall_severity = Column(Enum(SeverityLevel), nullable=True)

    # Report
    report_path = Column(String(1000), nullable=True)       # generated PDF in MinIO
    notes = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)

    # Celery task tracking
    task_id = Column(String(255), nullable=True)

    # Relationships
    equipment = relationship("Equipment", back_populates="inspections")
    alerts = relationship("Alert", back_populates="inspection")

    __table_args__ = (
        Index("ix_inspections_equipment_id_created_at", "equipment_id", "created_at"),
        Index("ix_inspections_status", "status"),
    )

    def __repr__(self):
        return f"<Inspection id={self.id} equipment_id={self.equipment_id} status={self.status}>"


# ── Alert ──────────────────────────────────────────────────────────────────────

class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    equipment_id = Column(Uuid, ForeignKey("equipment.id", ondelete="CASCADE"),
                          nullable=False)
    inspection_id = Column(Uuid, ForeignKey("inspections.id", ondelete="SET NULL"),
                           nullable=True)
    severity = Column(Enum(SeverityLevel), nullable=False)
    severity_score = Column(Float, nullable=True)           # 0–100 numeric score
    max_temperature_celsius = Column(Float, nullable=False)
    delta_from_baseline = Column(Float, nullable=True)      # °C above baseline
    message = Column(Text, nullable=False)
    component_region = Column(String(255), nullable=True)   # which component triggered alert
    thermal_snapshot_path = Column(String(1000), nullable=True)

    # Resolution tracking
    acknowledged = Column(Boolean, default=False)
    acknowledged_by = Column(String(255), nullable=True)
    acknowledged_at = Column(DateTime(timezone=True), nullable=True)
    resolved = Column(Boolean, default=False)
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    resolution_notes = Column(Text, nullable=True)

    # Notification delivery status
    slack_notified = Column(Boolean, default=False)
    email_notified = Column(Boolean, default=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    equipment = relationship("Equipment", back_populates="alerts")
    inspection = relationship("Inspection", back_populates="alerts")

    __table_args__ = (
        Index("ix_alerts_equipment_id_created_at", "equipment_id", "created_at"),
        Index("ix_alerts_severity_acknowledged", "severity", "acknowledged"),
    )

    def __repr__(self):
        return f"<Alert id={self.id} severity={self.severity} temp={self.max_temperature_celsius}°C>"


# ── TemperatureReading (TimescaleDB hypertable) ───────────────────────────────

class TemperatureReading(Base):
    """
    Time-series temperature readings for trend analysis and forecasting.

    This table is converted to a TimescaleDB hypertable on `timestamp` for
    efficient range queries (e.g., "get all readings for motor_X over last 30 days").

    TimescaleDB migration note:
        After table creation, run:
        SELECT create_hypertable('temperature_readings', 'timestamp');
    """
    __tablename__ = "temperature_readings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    equipment_id = Column(Uuid, ForeignKey("equipment.id", ondelete="CASCADE"),
                          nullable=False)
    inspection_id = Column(Uuid, ForeignKey("inspections.id", ondelete="SET NULL"),
                           nullable=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)

    # Temperature measurements
    temperature_celsius = Column(Float, nullable=False)
    max_temperature_celsius = Column(Float, nullable=True)
    min_temperature_celsius = Column(Float, nullable=True)
    component_region = Column(String(255), nullable=True)   # "bearing_outer", "winding_A", etc.

    # Context for baseline learning
    load_percentage = Column(Float, nullable=True)          # equipment operating load %
    ambient_temperature_celsius = Column(Float, nullable=True)

    # Relationships
    equipment = relationship("Equipment", back_populates="temperature_readings")

    __table_args__ = (
        Index("ix_temp_readings_equipment_timestamp", "equipment_id", "timestamp"),
    )

    def __repr__(self):
        return (f"<TemperatureReading equipment_id={self.equipment_id} "
                f"ts={self.timestamp} temp={self.temperature_celsius}°C>")


# ── User (for auth/RBAC) ──────────────────────────────────────────────────────

class UserRole(str, enum.Enum):
    ADMIN = "admin"
    PLANT_MANAGER = "plant_manager"
    MAINTENANCE_ENGINEER = "maintenance_engineer"
    FIELD_TECHNICIAN = "field_technician"
    VIEWER = "viewer"


class User(Base):
    __tablename__ = "users"

    id = Column(Uuid, primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    role = Column(Enum(UserRole), default=UserRole.VIEWER)
    facility_ids = Column(JSON, default=list)      # list of facility IDs this user can access
    is_active = Column(Boolean, default=True)
    last_login = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    def __repr__(self):
        return f"<User id={self.id} email={self.email!r} role={self.role}>"
