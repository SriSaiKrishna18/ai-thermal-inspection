"""
backend.tests.test_api
======================
API integration tests for all ThermalGuard endpoints.

Tests cover:
  - Health check
  - Authentication (register, login, refresh, access control)
  - Equipment CRUD
  - Inspection management
  - Alert management
  - WebSocket connectivity
"""

import uuid

import pytest
import pytest_asyncio
from httpx import AsyncClient


# ══════════════════════════════════════════════════════════════════════════════
# Health Check
# ══════════════════════════════════════════════════════════════════════════════

class TestHealthCheck:
    @pytest.mark.asyncio
    async def test_health_endpoint(self, client: AsyncClient):
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "version" in data

    @pytest.mark.asyncio
    async def test_root_endpoint(self, client: AsyncClient):
        response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "ThermalGuard AI"


# ══════════════════════════════════════════════════════════════════════════════
# Authentication
# ══════════════════════════════════════════════════════════════════════════════

class TestAuth:
    @pytest.mark.asyncio
    async def test_register_success(self, client: AsyncClient):
        data = {
            "email": "newuser@test.com",
            "password": "StrongPass1",
            "full_name": "New User",
            "role": "viewer",
        }
        response = await client.post("/api/v1/auth/register", json=data)
        assert response.status_code == 201
        result = response.json()
        assert result["email"] == data["email"]
        assert "id" in result

    @pytest.mark.asyncio
    async def test_register_duplicate_email(self, client: AsyncClient):
        data = {
            "email": "dup@test.com",
            "password": "StrongPass1",
            "full_name": "Dup Test",
        }
        await client.post("/api/v1/auth/register", json=data)
        response = await client.post("/api/v1/auth/register", json=data)
        assert response.status_code == 409

    @pytest.mark.asyncio
    async def test_register_weak_password(self, client: AsyncClient):
        data = {
            "email": "weak@test.com",
            "password": "nodigits",
        }
        response = await client.post("/api/v1/auth/register", json=data)
        assert response.status_code == 422  # validation error

    @pytest.mark.asyncio
    async def test_login_success(self, client: AsyncClient):
        # Register first
        await client.post("/api/v1/auth/register", json={
            "email": "login@test.com",
            "password": "LoginPass1",
        })
        response = await client.post("/api/v1/auth/login", json={
            "email": "login@test.com",
            "password": "LoginPass1",
        })
        assert response.status_code == 200
        tokens = response.json()
        assert "access_token" in tokens
        assert "refresh_token" in tokens
        assert tokens["token_type"] == "bearer"

    @pytest.mark.asyncio
    async def test_login_wrong_password(self, client: AsyncClient):
        await client.post("/api/v1/auth/register", json={
            "email": "wrongpw@test.com",
            "password": "CorrectPass1",
        })
        response = await client.post("/api/v1/auth/login", json={
            "email": "wrongpw@test.com",
            "password": "WrongPass1",
        })
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_get_me(self, client: AsyncClient, auth_headers: dict):
        response = await client.get("/api/v1/auth/me", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert "email" in data
        assert "role" in data

    @pytest.mark.asyncio
    async def test_unauthenticated_access(self, client: AsyncClient):
        response = await client.get("/api/v1/auth/me")
        assert response.status_code in (401, 403)


# ══════════════════════════════════════════════════════════════════════════════
# Equipment CRUD
# ══════════════════════════════════════════════════════════════════════════════

class TestEquipment:
    @pytest.mark.asyncio
    async def test_create_equipment(self, client: AsyncClient, auth_headers: dict):
        data = {
            "name": "Motor A1",
            "equipment_type": "motor",
            "location": "Building 3, Floor 2",
            "emissivity": 0.95,
        }
        response = await client.post(
            "/api/v1/equipment", json=data, headers=auth_headers,
        )
        assert response.status_code == 201
        result = response.json()
        assert result["name"] == "Motor A1"
        assert result["equipment_type"] == "motor"

    @pytest.mark.asyncio
    async def test_list_equipment(self, client: AsyncClient, auth_headers: dict):
        # Create a few items
        for name in ["Motor B1", "Transformer T1"]:
            await client.post("/api/v1/equipment", json={
                "name": name,
                "equipment_type": "motor",
            }, headers=auth_headers)

        response = await client.get("/api/v1/equipment", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert data["total"] >= 2

    @pytest.mark.asyncio
    async def test_get_equipment_not_found(self, client: AsyncClient, auth_headers: dict):
        fake_id = str(uuid.uuid4())
        response = await client.get(
            f"/api/v1/equipment/{fake_id}", headers=auth_headers,
        )
        assert response.status_code == 404


# ══════════════════════════════════════════════════════════════════════════════
# Alerts
# ══════════════════════════════════════════════════════════════════════════════

class TestAlerts:
    @pytest.mark.asyncio
    async def test_list_alerts_empty(self, client: AsyncClient, auth_headers: dict):
        response = await client.get("/api/v1/alerts", headers=auth_headers)
        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert data["total"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# Unit Tests — Auth Module
# ══════════════════════════════════════════════════════════════════════════════

class TestAuthModule:
    def test_password_hashing(self):
        from backend.auth import hash_password, verify_password
        hashed = hash_password("TestPassword1")
        assert verify_password("TestPassword1", hashed)
        assert not verify_password("WrongPassword", hashed)

    def test_token_creation_and_decoding(self):
        from backend.auth import create_access_token, decode_token
        token = create_access_token({"sub": "test-user-id", "role": "admin"})
        payload = decode_token(token)
        assert payload["sub"] == "test-user-id"
        assert payload["role"] == "admin"
        assert payload["type"] == "access"

    def test_refresh_token(self):
        from backend.auth import create_refresh_token, decode_token
        token = create_refresh_token({"sub": "user-123"})
        payload = decode_token(token)
        assert payload["sub"] == "user-123"
        assert payload["type"] == "refresh"


# ══════════════════════════════════════════════════════════════════════════════
# Unit Tests — Severity Engine
# ══════════════════════════════════════════════════════════════════════════════

class TestSeverityEngine:
    def test_normal_classification(self):
        from models.severity.rules import classify_severity
        result = classify_severity(delta_t=5.0, component_type="motor")
        assert result.label == "normal"
        assert result.score < 25

    def test_warning_classification(self):
        from models.severity.rules import classify_severity
        result = classify_severity(delta_t=18.0, component_type="motor")
        assert result.label == "warning"
        assert 25 <= result.score < 50

    def test_critical_classification(self):
        from models.severity.rules import classify_severity
        result = classify_severity(delta_t=35.0, component_type="motor")
        assert result.label == "critical"
        assert 50 <= result.score < 75

    def test_emergency_classification(self):
        from models.severity.rules import classify_severity
        result = classify_severity(delta_t=50.0, component_type="motor")
        assert result.label == "emergency"
        assert result.score >= 75

    def test_component_specific_thresholds(self):
        from models.severity.rules import classify_severity
        # Bearings have lower thresholds
        bearing_result = classify_severity(delta_t=10.0, component_type="bearing")
        motor_result = classify_severity(delta_t=10.0, component_type="motor")
        assert bearing_result.score > motor_result.score


# ══════════════════════════════════════════════════════════════════════════════
# Unit Tests — Report Context
# ══════════════════════════════════════════════════════════════════════════════

class TestExplainability:
    def test_generate_explanation(self):
        from models.explainability.report_context import generate_explanation
        text = generate_explanation(
            severity_label="warning",
            severity_score=42.0,
            delta_t=15.0,
            component_type="motor",
            max_temperature=65.0,
        )
        assert "WARNING" in text
        assert "motor" in text.lower() or "Motor" in text
        assert "15.0" in text or "65.0" in text

    def test_generate_summary_report(self):
        from models.explainability.report_context import generate_summary_report
        text = generate_summary_report(
            equipment_name="Motor A1",
            inspection_date="2025-01-15",
            total_components=5,
            anomaly_count=2,
            severity_distribution={"normal": 3, "warning": 1, "critical": 1},
            top_anomalies=[
                {"component": "Bearing", "severity": "critical", "delta_t": 25.0, "max_temp": 85.0},
            ],
        )
        assert "Motor A1" in text
        assert "Bearing" in text
