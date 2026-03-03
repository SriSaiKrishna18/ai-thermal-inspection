"""
backend.main
============
ThermalGuard AI — FastAPI application entry point.

Run dev server:
    uvicorn backend.main:app --reload --port 8000

API docs available at:
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import get_settings
from backend.routers import equipment, inspections, alerts, reports
from backend.routers import auth as auth_router
from backend.routers import ws as ws_router
from backend.routers import analyze as analyze_router
from backend.routers import trends as trends_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()


# ── Lifespan (startup / shutdown) ────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Runs startup tasks before yielding, shutdown tasks after.
    """
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    # Auto-create tables for SQLite dev mode
    if settings.DATABASE_URL.startswith("sqlite"):
        from backend.database import create_all_tables
        from backend.models.equipment import Base  # noqa: ensure models are imported
        await create_all_tables()
        logger.info("SQLite tables created")

    # Load AI models into memory
    try:
        from backend.services.inference_service import InferenceService
        inference = InferenceService()
        app.state.inference_service = inference
        logger.info("AI inference service initialized (stub mode)")
    except Exception as e:
        logger.warning(f"Inference service init skipped: {e}")

    # Verify MinIO buckets
    try:
        from minio import Minio
        client = Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_USE_SSL,
        )
        if not client.bucket_exists(settings.MINIO_BUCKET):
            client.make_bucket(settings.MINIO_BUCKET)
            logger.info(f"Created MinIO bucket: {settings.MINIO_BUCKET}")
    except Exception as e:
        logger.warning(f"MinIO check skipped: {e}")

    logger.info("Startup complete — API ready")
    yield

    logger.info("Shutdown: releasing resources")


# ── App factory ──────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production-grade predictive maintenance platform using thermal & "
        "infrared image processing. Detects equipment anomalies before failure.\n\n"
        "## Authentication\n"
        "All endpoints (except /health and /docs) require a Bearer token.\n"
        "Use `POST /api/v1/auth/login` to obtain tokens."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url=f"{settings.API_V1_PREFIX}/openapi.json",
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handler ────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc) if settings.DEBUG else None},
    )


# ── Routers ──────────────────────────────────────────────────────────────────

PREFIX = settings.API_V1_PREFIX

# Auth (no prefix — has its own /auth prefix)
app.include_router(auth_router.router, prefix=PREFIX)

# API v1 routes
app.include_router(equipment.router, prefix=PREFIX)
app.include_router(inspections.router, prefix=PREFIX)
app.include_router(alerts.router, prefix=PREFIX)
app.include_router(reports.router, prefix=PREFIX)

# WebSocket routes (no API prefix)
app.include_router(ws_router.router)

# Analysis endpoint (direct image upload → results)
app.include_router(analyze_router.router, prefix=PREFIX)

# Trend analysis (temperature forecasting)
app.include_router(trends_router.router, prefix=PREFIX)


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """
    System health check endpoint.
    Returns status of all dependent services.
    Kubernetes liveness/readiness probes should call this endpoint.
    """
    from backend.schemas import HealthResponse

    # Check database
    db_status = "unknown"
    try:
        from sqlalchemy import text
        from backend.database import async_engine
        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception:
        db_status = "disconnected"

    # Check Redis
    redis_status = "unknown"
    try:
        import redis
        r = redis.from_url(settings.REDIS_URL)
        r.ping()
        redis_status = "connected"
    except Exception:
        redis_status = "disconnected"

    # Check MinIO
    minio_status = "unknown"
    try:
        from minio import Minio
        client = Minio(
            settings.MINIO_ENDPOINT,
            access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY,
            secure=settings.MINIO_USE_SSL,
        )
        client.list_buckets()
        minio_status = "connected"
    except Exception:
        minio_status = "disconnected"

    overall = "ok" if all(
        s == "connected" for s in [db_status, redis_status, minio_status]
    ) else "degraded"

    return HealthResponse(
        status=overall,
        version=settings.APP_VERSION,
        database=db_status,
        redis=redis_status,
        minio=minio_status,
    )


@app.get("/", include_in_schema=False)
async def root():
    return JSONResponse({
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
    })
