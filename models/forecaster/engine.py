"""
models.forecaster.engine
========================
Unified forecast engine — combines Prophet and LSTM forecasters.

Provides a single interface for temperature prediction, with
automatic fallback between models and early warning alerts.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from models.forecaster.prophet_forecaster import ProphetForecaster
from models.forecaster.lstm_forecaster import LSTMForecaster

logger = logging.getLogger(__name__)


class ForecastEngine:
    """
    Unified temperature forecasting engine.

    Tries Prophet first (better with limited data), falls back to LSTM
    (better with large datasets). Combines forecasts when both are available.

    Parameters
    ----------
    warning_threshold : float
        ΔT threshold for warning alerts (°C above baseline).
    critical_threshold : float
        ΔT threshold for critical alerts.
    model_dir : str
        Directory for saved model weights.
    """

    def __init__(
        self,
        warning_threshold: float = 10.0,
        critical_threshold: float = 20.0,
        model_dir: str = "models/forecaster/weights",
    ):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.model_dir = model_dir

        self._prophet = ProphetForecaster(warning_threshold, critical_threshold)
        self._lstm = LSTMForecaster()
        self._fitted = False

    def fit(self, df: pd.DataFrame, baseline_temp: float = None):
        """
        Fit forecasting models on historical data.

        Parameters
        ----------
        df : pd.DataFrame
            Historical temperature data with columns:
            timestamp, temperature, ambient_temp, load_factor
        baseline_temp : float, optional
            Equipment baseline temperature.
        """
        if baseline_temp is None:
            baseline_temp = float(df["temperature"].median())

        # Fit Prophet
        logger.info("Fitting Prophet forecaster...")
        self._prophet.fit(df, baseline_temp)

        # Fit LSTM (needs more data)
        if len(df) > 2000:  # ~2 weeks of 15-min data
            logger.info("Fitting LSTM forecaster...")
            self._lstm.train(df, epochs=30)

        self._baseline_temp = baseline_temp
        self._fitted = True

    def forecast(
        self,
        recent_data: Optional[pd.DataFrame] = None,
        hours_ahead: int = 72,
        load_factor: float = 0.7,
    ) -> dict:
        """
        Generate combined temperature forecast.

        Returns
        -------
        dict
            - forecast_24h, forecast_48h, forecast_72h: float
            - trend_slope: float (°C/hour)
            - days_to_warning: float or None
            - days_to_critical: float or None
            - confidence: str ("high" / "medium" / "low")
            - model_used: str
        """
        if not self._fitted:
            return self._empty_forecast()

        # Get Prophet forecast
        prophet_result = self._prophet.forecast(hours_ahead, load_factor)

        # Get LSTM forecast if available
        lstm_result = None
        if self._lstm._model is not None and recent_data is not None:
            lstm_result = self._lstm.forecast(recent_data, load_factor)

        # Combine forecasts
        result = self._combine_forecasts(prophet_result, lstm_result)

        # Early warning system
        result["early_warnings"] = self._generate_warnings(result)

        return result

    def _combine_forecasts(self, prophet: dict, lstm: Optional[dict]) -> dict:
        """Weighted average of Prophet and LSTM forecasts."""
        result = {
            "model_used": "prophet",
            "trend_slope": prophet.get("trend_slope", 0.0),
            "days_to_warning": prophet.get("days_to_warning"),
            "days_to_critical": prophet.get("days_to_critical"),
            "changepoints": prophet.get("changepoints", []),
        }

        for h in ["24h", "48h", "72h"]:
            key = f"forecast_{h}"
            p_val = prophet.get(key)
            l_val = lstm.get(key) if lstm else None

            if p_val is not None and l_val is not None:
                # Weighted average (Prophet 0.4, LSTM 0.6 when both available)
                result[key] = 0.4 * p_val + 0.6 * l_val
                result["model_used"] = "ensemble"
                result["confidence"] = "high"
            elif p_val is not None:
                result[key] = p_val
                result["confidence"] = "medium"
            elif l_val is not None:
                result[key] = l_val
                result["model_used"] = "lstm"
                result["confidence"] = "medium"
            else:
                result[key] = None
                result["confidence"] = "low"

        return result

    def _generate_warnings(self, forecast: dict) -> list[dict]:
        """Generate early warning alerts based on forecast."""
        warnings = []

        for h in ["24h", "48h", "72h"]:
            key = f"forecast_{h}"
            temp = forecast.get(key)
            if temp is None:
                continue

            delta = temp - self._baseline_temp

            if delta > self.critical_threshold:
                warnings.append({
                    "horizon": h,
                    "predicted_temp": temp,
                    "delta": delta,
                    "level": "critical",
                    "message": (
                        f"CRITICAL: Temperature predicted to reach {temp:.1f}°C "
                        f"(ΔT {delta:+.1f}°C) in {h}. Immediate action recommended."
                    ),
                })
            elif delta > self.warning_threshold:
                warnings.append({
                    "horizon": h,
                    "predicted_temp": temp,
                    "delta": delta,
                    "level": "warning",
                    "message": (
                        f"WARNING: Temperature predicted to reach {temp:.1f}°C "
                        f"(ΔT {delta:+.1f}°C) in {h}. Schedule inspection."
                    ),
                })

        return warnings

    def _empty_forecast(self) -> dict:
        """Return empty forecast when not fitted."""
        return {
            "forecast_24h": None,
            "forecast_48h": None,
            "forecast_72h": None,
            "trend_slope": 0.0,
            "days_to_warning": None,
            "days_to_critical": None,
            "confidence": "low",
            "model_used": "none",
            "early_warnings": [],
        }
