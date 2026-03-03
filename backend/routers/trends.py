"""
backend.routers.trends
======================
Thermal trend analysis and forecasting API endpoints.

Addresses audit issue: "No trend service or temporal analysis endpoints."
"""

import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/trends", tags=["Trend Analysis"])


# ── Request/Response Schemas ──────────────────────────────────────────────────

class TrendDataPoint(BaseModel):
    timestamp: datetime
    temperature: float


class TrendRequest(BaseModel):
    """Temperature time-series data for trend analysis."""
    data_points: list[TrendDataPoint] = Field(
        ..., min_length=2, description="At least 2 data points required"
    )
    baseline_temp: Optional[float] = Field(
        None, description="Known baseline temperature in °C"
    )


class AnomalousRateRequest(BaseModel):
    """Data for rapid temperature change detection."""
    data_points: list[TrendDataPoint] = Field(..., min_length=2)
    max_rate_per_hour: float = Field(
        5.0, gt=0, description="Maximum acceptable rate in °C/hour"
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/analyze")
async def analyze_trend(request: TrendRequest):
    """
    Analyze temperature trend from time-series data.

    Returns:
      - Linear trend slope (°C/hour, °C/day)
      - 24h and 48h temperature forecasts
      - Days to warning/critical thresholds (NETA MTS)
      - R² confidence of the trend fit

    Requires at least 2 data points.
    """
    from backend.services.trend_service import TrendService

    timestamps = [dp.timestamp for dp in request.data_points]
    temperatures = [dp.temperature for dp in request.data_points]

    trend = TrendService.compute_trend(
        timestamps=timestamps,
        temperatures=temperatures,
        baseline_temp=request.baseline_temp,
    )

    stats = TrendService.compute_statistics(temperatures)

    return {
        "status": "success",
        "trend": trend,
        "statistics": stats,
    }


@router.post("/anomalous-rate")
async def detect_anomalous_rate(request: AnomalousRateRequest):
    """
    Detect abnormally rapid temperature changes.

    Flags intervals where the rate of change exceeds the threshold,
    which may indicate sudden equipment failure or external events.
    """
    from backend.services.trend_service import TrendService

    timestamps = [dp.timestamp for dp in request.data_points]
    temperatures = [dp.temperature for dp in request.data_points]

    result = TrendService.detect_anomalous_rate(
        timestamps=timestamps,
        temperatures=temperatures,
        max_rate_per_hour=request.max_rate_per_hour,
    )

    return {
        "status": "success",
        "result": result,
    }


@router.post("/statistics")
async def temperature_statistics(request: TrendRequest):
    """
    Compute summary statistics for a temperature series.

    Returns mean, std, min, max, range, and percentiles.
    """
    from backend.services.trend_service import TrendService

    temperatures = [dp.temperature for dp in request.data_points]
    stats = TrendService.compute_statistics(temperatures)

    return {
        "status": "success",
        "statistics": stats,
        "n_datapoints": len(temperatures),
    }
