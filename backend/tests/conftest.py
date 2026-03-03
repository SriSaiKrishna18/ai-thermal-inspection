"""
backend.tests.conftest
======================
Shared pytest fixtures for backend API tests.

Provides:
  - Test FastAPI client (httpx AsyncClient)
  - In-memory SQLite database for isolated tests
  - Authenticated test user fixture
  - Test data factories
"""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from backend.database import Base, get_db


# ── Sync in-memory SQLite for tests ──────────────────────────────────────────

TEST_DATABASE_URL = "sqlite+aiosqlite:///./test.db"


@pytest.fixture(scope="session")
def event_loop():
    """Create a single event loop for all tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="function")
async def test_db():
    """Create a fresh test database for each test function."""
    engine = create_async_engine(TEST_DATABASE_URL, echo=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    TestSession = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db() -> AsyncGenerator:
        async with TestSession() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
            finally:
                await session.close()

    yield override_get_db

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await engine.dispose()


@pytest_asyncio.fixture(scope="function")
async def client(test_db) -> AsyncGenerator:
    """Async HTTP test client with database override."""
    from backend.main import app

    app.dependency_overrides[get_db] = test_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    app.dependency_overrides.clear()


@pytest_asyncio.fixture(scope="function")
async def auth_headers(client: AsyncClient) -> dict:
    """Register a test user and return auth headers."""
    # Register
    register_data = {
        "email": f"test_{uuid.uuid4().hex[:8]}@thermalguard.ai",
        "password": "TestPass123",
        "full_name": "Test User",
        "role": "admin",
    }
    await client.post("/api/v1/auth/register", json=register_data)

    # Login
    login_data = {"email": register_data["email"], "password": register_data["password"]}
    response = await client.post("/api/v1/auth/login", json=login_data)
    tokens = response.json()

    return {"Authorization": f"Bearer {tokens['access_token']}"}
