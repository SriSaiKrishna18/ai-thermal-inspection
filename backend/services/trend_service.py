"""
backend.services.trend_service
==============================
Thermal trend analysis and predictive maintenance forecasting.

Addresses audit issue: "No trend service or temporal analysis endpoints."

Provides:
  - Temperature trend computation from inspection history
  - Linear regression slope estimation (°C/hour)
  - Time-to-threshold prediction
  - Rate-of-change alerting
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class TrendService:
    """
    Stateless service for thermal trend analysis.
    
    All methods are pure functions that take data and return results.
    No DB dependency — the caller provides the time-series data.
    """

    @staticmethod
    def compute_trend(
        timestamps: list[datetime],
        temperatures: list[float],
        baseline_temp: Optional[float] = None,
        data_mode: str = "calibrated",
    ) -> dict:
        """
        Compute temperature trend from time-series data.

        Parameters
        ----------
        timestamps : list of datetime
            Inspection timestamps (sorted ascending).
        temperatures : list of float
            Corresponding max temperatures.
        baseline_temp : float, optional
            Known baseline temperature.
        data_mode : str
            "calibrated" (real °C values) or "proxy" (uncalibrated pixel
            intensities). In proxy mode, threshold predictions are disabled
            because pixel intensities cannot be meaningfully compared to
            NETA MTS temperature thresholds.

        Returns
        -------
        dict
            {
                slope_per_hour: float,      # °C/hour trend (or intensity/hour in proxy)
                slope_per_day: float,       # °C/day trend
                forecast_24h: float,        # predicted temp in 24h
                forecast_48h: float,        # predicted temp in 48h
                days_to_warning: float|None,  # days until warning threshold (None in proxy mode)
                days_to_critical: float|None,
                trend_direction: str,       # "heating", "cooling", "stable"
                confidence: float,          # R² of linear fit
                n_datapoints: int,
                data_mode: str,             # echo back the mode
                proxy_warning: str|None,    # warning message if proxy mode
            }
        """
        is_proxy = data_mode.lower() != "calibrated"

        if len(timestamps) < 2 or len(temperatures) < 2:
            result = {
                "slope_per_hour": 0.0,
                "slope_per_day": 0.0,
                "forecast_24h": temperatures[-1] if temperatures else 0.0,
                "forecast_48h": temperatures[-1] if temperatures else 0.0,
                "days_to_warning": None,
                "days_to_critical": None,
                "trend_direction": "insufficient_data",
                "confidence": 0.0,
                "n_datapoints": len(timestamps),
                "data_mode": data_mode,
                "proxy_warning": None,
            }
            if is_proxy:
                result["proxy_warning"] = (
                    "Trend computed on uncalibrated proxy values (pixel intensities). "
                    "Slopes and forecasts track relative changes only, not temperatures."
                )
            return result

        # Convert to hours from first timestamp
        t0 = timestamps[0]
        hours = np.array([(t - t0).total_seconds() / 3600 for t in timestamps])
        temps = np.array(temperatures, dtype=np.float64)

        # Linear regression
        n = len(hours)
        mean_h = hours.mean()
        mean_t = temps.mean()
        ss_hh = np.sum((hours - mean_h) ** 2)

        if ss_hh < 1e-10:
            slope = 0.0
            intercept = mean_t
            r_squared = 0.0
        else:
            slope = np.sum((hours - mean_h) * (temps - mean_t)) / ss_hh
            intercept = mean_t - slope * mean_h

            # R² (coefficient of determination)
            predicted = slope * hours + intercept
            ss_res = np.sum((temps - predicted) ** 2)
            ss_tot = np.sum((temps - mean_t) ** 2)
            r_squared = 1.0 - ss_res / max(ss_tot, 1e-10) if ss_tot > 1e-10 else 0.0

        # Current time in hours since t0
        current_h = (datetime.now() - t0).total_seconds() / 3600

        # Forecasts
        forecast_24h = slope * (current_h + 24) + intercept
        forecast_48h = slope * (current_h + 48) + intercept

        # Trend direction
        if abs(slope) < 0.01:  # < 0.01°C/hour
            direction = "stable"
        elif slope > 0:
            direction = "heating"
        else:
            direction = "cooling"

        # Time to thresholds — ONLY for calibrated data
        days_to_warning = None
        days_to_critical = None

        if not is_proxy:
            # NETA MTS thresholds: warning at ΔT=10°C, critical at ΔT=40°C
            current_temp = slope * current_h + intercept
            base = baseline_temp if baseline_temp else temps[0]
            warning_threshold = base + 10
            critical_threshold = base + 40

            if slope > 0.001:  # only if heating
                if current_temp < warning_threshold:
                    hours_to_warning = (warning_threshold - current_temp) / slope
                    days_to_warning = round(hours_to_warning / 24, 1)
                if current_temp < critical_threshold:
                    hours_to_critical = (critical_threshold - current_temp) / slope
                    days_to_critical = round(hours_to_critical / 24, 1)

        result = {
            "slope_per_hour": round(float(slope), 6),
            "slope_per_day": round(float(slope * 24), 4),
            "forecast_24h": round(float(forecast_24h), 2),
            "forecast_48h": round(float(forecast_48h), 2),
            "days_to_warning": days_to_warning,
            "days_to_critical": days_to_critical,
            "trend_direction": direction,
            "confidence": round(float(max(r_squared, 0)), 4),
            "n_datapoints": n,
            "data_mode": data_mode,
            "proxy_warning": None,
        }

        if is_proxy:
            result["proxy_warning"] = (
                "Trend computed on uncalibrated proxy values (pixel intensities). "
                "Slopes and forecasts track relative changes only. "
                "Threshold predictions (days_to_warning, days_to_critical) are "
                "disabled because pixel intensities cannot be compared to "
                "NETA MTS temperature thresholds."
            )

        return result

    @staticmethod
    def detect_anomalous_rate(
        timestamps: list[datetime],
        temperatures: list[float],
        max_rate_per_hour: float = 5.0,
    ) -> dict:
        """
        Detect abnormally rapid temperature changes.

        Parameters
        ----------
        timestamps, temperatures : list
            Time-series data.
        max_rate_per_hour : float
            Maximum acceptable rate of change (°C/hour).

        Returns
        -------
        dict
            {is_anomalous, max_rate, anomalous_intervals}
        """
        if len(timestamps) < 2:
            return {"is_anomalous": False, "max_rate": 0.0, "anomalous_intervals": []}

        anomalous = []
        max_rate = 0.0

        for i in range(1, len(timestamps)):
            dt_hours = (timestamps[i] - timestamps[i-1]).total_seconds() / 3600
            if dt_hours < 1e-6:
                continue
            rate = abs(temperatures[i] - temperatures[i-1]) / dt_hours
            max_rate = max(max_rate, rate)
            if rate > max_rate_per_hour:
                anomalous.append({
                    "from_time": timestamps[i-1].isoformat(),
                    "to_time": timestamps[i].isoformat(),
                    "rate_per_hour": round(rate, 4),
                    "temp_change": round(temperatures[i] - temperatures[i-1], 2),
                })

        return {
            "is_anomalous": len(anomalous) > 0,
            "max_rate": round(max_rate, 4),
            "anomalous_intervals": anomalous,
        }

    @staticmethod
    def compute_statistics(
        temperatures: list[float],
    ) -> dict:
        """
        Summary statistics for a temperature series.

        Returns
        -------
        dict
            {mean, std, min, max, range, percentile_95, percentile_99}
        """
        if not temperatures:
            return {k: 0.0 for k in [
                "mean", "std", "min", "max", "range",
                "percentile_95", "percentile_99",
            ]}

        arr = np.array(temperatures, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
            "range": round(float(arr.max() - arr.min()), 2),
            "percentile_95": round(float(np.percentile(arr, 95)), 2),
            "percentile_99": round(float(np.percentile(arr, 99)), 2),
        }
