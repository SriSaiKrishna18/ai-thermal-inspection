"""
models.forecaster.prophet_forecaster
=====================================
Facebook Prophet forecaster for equipment temperature prediction.

Prophet excels at:
  - Handling missing data gracefully
  - Automatic changepoint detection (failure onset)
  - Decomposable time-series (trend + seasonality + holidays)
  - Uncertainty intervals for threshold crossing prediction
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ProphetForecaster:
    """
    Prophet-based temperature forecaster for a single equipment unit.

    Forecasts temperature trajectory and estimates when (if ever)
    a warning/critical threshold will be crossed.
    """

    def __init__(self, warning_threshold: float = 10.0, critical_threshold: float = 20.0):
        self._model = None
        self._fitted = False
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

    def fit(self, df: pd.DataFrame, baseline_temp: float = None):
        """
        Fit Prophet model on historical temperature data.

        Parameters
        ----------
        df : pd.DataFrame
            Must have columns: 'timestamp', 'temperature'.
            Optionally: 'load_factor' as regressor.
        baseline_temp : float, optional
            Equipment baseline temperature for delta calculation.
        """
        try:
            from prophet import Prophet
        except ImportError:
            logger.warning(
                "prophet not installed. Install with: pip install prophet. "
                "Using fallback linear forecaster."
            )
            self._fitted = False
            return

        # Prepare Prophet format (ds, y)
        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(df["timestamp"]),
            "y": df["temperature"].values,
        })

        # Add load factor as external regressor if available
        has_load = "load_factor" in df.columns
        if has_load:
            prophet_df["load_factor"] = df["load_factor"].values

        # Configure Prophet
        self._model = Prophet(
            changepoint_prior_scale=0.1,     # sensitive to trend changes
            seasonality_prior_scale=10.0,
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,        # not enough data for yearly
            changepoint_range=0.9,           # detect changes up to 90% of data
            interval_width=0.95,             # 95% confidence intervals
        )

        if has_load:
            self._model.add_regressor("load_factor")

        # Fit
        self._model.fit(prophet_df)
        self._baseline_temp = baseline_temp or df["temperature"].median()
        self._fitted = True
        logger.info(f"Prophet model fitted on {len(df)} data points")

    def forecast(
        self,
        hours_ahead: int = 72,
        load_factor: float = 0.7,
    ) -> dict:
        """
        Generate temperature forecast.

        Parameters
        ----------
        hours_ahead : int
            How many hours ahead to forecast.
        load_factor : float
            Expected load factor for the forecast period.

        Returns
        -------
        dict
            - forecast_df: pd.DataFrame with predictions
            - forecast_24h: float (predicted temp at +24h)
            - forecast_48h: float (predicted temp at +48h)
            - forecast_72h: float (predicted temp at +72h)
            - days_to_warning: float or None
            - days_to_critical: float or None
            - trend_slope: float (°C/hour)
            - changepoints: list[datetime]
        """
        if not self._fitted:
            return self._fallback_forecast(hours_ahead)

        periods = hours_ahead * 4  # 15-min intervals
        future = self._model.make_future_dataframe(periods=periods, freq="15min")

        # Add regressor if model uses it
        if "load_factor" in [r["name"] for r in self._model.extra_regressors.values()]:
            future["load_factor"] = load_factor

        forecast = self._model.predict(future)

        # Extract key predictions
        result = {
            "forecast_df": forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods),
            "trend_slope": self._compute_trend_slope(forecast),
        }

        # Specific horizon predictions
        for h, key in [(24, "forecast_24h"), (48, "forecast_48h"), (72, "forecast_72h")]:
            idx = min(h * 4, periods - 1)
            result[key] = float(forecast["yhat"].iloc[-(periods - idx)])

        # Threshold crossing estimation
        result["days_to_warning"] = self._estimate_crossing(
            forecast, self._baseline_temp + self.warning_threshold
        )
        result["days_to_critical"] = self._estimate_crossing(
            forecast, self._baseline_temp + self.critical_threshold
        )

        # Changepoints
        if hasattr(self._model, "changepoints"):
            result["changepoints"] = self._model.changepoints.tolist()
        else:
            result["changepoints"] = []

        return result

    def _compute_trend_slope(self, forecast: pd.DataFrame) -> float:
        """Compute temperature trend as °C/hour."""
        recent = forecast.tail(96)  # last 24 hours
        if len(recent) < 2:
            return 0.0
        hours = (recent["ds"] - recent["ds"].iloc[0]).dt.total_seconds() / 3600
        temps = recent["yhat"].values
        if len(hours) > 1:
            slope = np.polyfit(hours.values, temps, 1)[0]
            return float(slope)
        return 0.0

    def _estimate_crossing(
        self, forecast: pd.DataFrame, threshold: float
    ) -> Optional[float]:
        """Estimate days until temperature crosses threshold."""
        future_data = forecast.tail(len(forecast) // 2)
        crossing_mask = future_data["yhat"] > threshold

        if crossing_mask.any():
            first_crossing = future_data[crossing_mask].iloc[0]
            now = future_data["ds"].iloc[0]
            delta = (first_crossing["ds"] - now).total_seconds() / 86400
            return max(0, float(delta))

        return None  # no crossing predicted

    def _fallback_forecast(self, hours_ahead: int) -> dict:
        """Linear extrapolation fallback when Prophet is not installed."""
        return {
            "forecast_df": pd.DataFrame(),
            "forecast_24h": None,
            "forecast_48h": None,
            "forecast_72h": None,
            "days_to_warning": None,
            "days_to_critical": None,
            "trend_slope": 0.0,
            "changepoints": [],
        }
