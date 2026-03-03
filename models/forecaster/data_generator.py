"""
models.forecaster.data_generator
=================================
Synthetic temperature time-series generator for development and testing.

Generates realistic equipment temperature profiles with:
  - Normal operation baselines with diurnal cycles
  - Load-dependent temperature variation
  - Multiple failure modes: gradual degradation, step change, intermittent spikes
  - Sensor noise and drift
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TimeSeriesConfig:
    """Configuration for synthetic time-series generation."""
    duration_days: int = 90                # total time span
    sample_interval_minutes: int = 15       # measurement frequency
    baseline_temp: float = 45.0            # normal operating temperature (°C)
    ambient_temp: float = 22.0             # ambient temperature
    diurnal_amplitude: float = 3.0         # day/night temperature swing
    load_amplitude: float = 5.0            # load-dependent variation
    noise_std: float = 0.3                 # sensor noise (°C)
    drift_rate: float = 0.0                # sensor drift (°C/day)
    failure_mode: str = "none"             # "none", "gradual", "step", "intermittent"
    failure_start_day: int = 60            # when failure begins
    failure_severity: float = 1.0          # multiplier for failure intensity


def generate_temperature_series(
    config: Optional[TimeSeriesConfig] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic temperature time-series.

    Parameters
    ----------
    config : TimeSeriesConfig, optional
        Generation configuration.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: timestamp, temperature, ambient_temp, load_factor, is_anomaly
    """
    if seed is not None:
        np.random.seed(seed)

    cfg = config or TimeSeriesConfig()

    n_samples = int(cfg.duration_days * 24 * 60 / cfg.sample_interval_minutes)
    timestamps = pd.date_range(
        start="2025-01-01",
        periods=n_samples,
        freq=f"{cfg.sample_interval_minutes}min",
    )

    # Time in hours for calculations
    hours = np.arange(n_samples) * cfg.sample_interval_minutes / 60.0
    days = hours / 24.0

    # ── Baseline + diurnal cycle ──────────────────────────────────────
    diurnal = cfg.diurnal_amplitude * np.sin(2 * np.pi * hours / 24 - np.pi / 2)

    # ── Load variation (peaks during work hours 8am-6pm) ──────────────
    hour_of_day = hours % 24
    load_factor = np.where(
        (hour_of_day >= 8) & (hour_of_day <= 18),
        0.7 + 0.3 * np.sin(np.pi * (hour_of_day - 8) / 10),
        0.3 + 0.1 * np.random.randn(n_samples),
    )
    load_factor = np.clip(load_factor, 0.1, 1.0)
    load_variation = cfg.load_amplitude * load_factor

    # ── Weekend variation (lower load on weekends) ────────────────────
    day_of_week = (np.floor(days) % 7).astype(int)
    weekend_mask = (day_of_week >= 5).astype(float)
    load_variation = load_variation * (1.0 - 0.4 * weekend_mask)

    # ── Ambient temperature variation ─────────────────────────────────
    seasonal = 5.0 * np.sin(2 * np.pi * days / 365)
    ambient = cfg.ambient_temp + seasonal + np.random.randn(n_samples) * 0.5

    # ── Combine normal operation ──────────────────────────────────────
    temperature = cfg.baseline_temp + diurnal + load_variation

    # ── Add sensor noise ──────────────────────────────────────────────
    noise = np.random.randn(n_samples) * cfg.noise_std
    temperature += noise

    # ── Add sensor drift ──────────────────────────────────────────────
    drift = cfg.drift_rate * days
    temperature += drift

    # ── Apply failure mode ────────────────────────────────────────────
    is_anomaly = np.zeros(n_samples, dtype=bool)
    failure_start_idx = int(cfg.failure_start_day * 24 * 60 / cfg.sample_interval_minutes)

    if cfg.failure_mode == "gradual":
        # Gradual degradation — slow exponential temperature rise
        for i in range(failure_start_idx, n_samples):
            days_since_failure = (i - failure_start_idx) * cfg.sample_interval_minutes / (60 * 24)
            delta = cfg.failure_severity * 2.0 * (np.exp(days_since_failure / 15) - 1)
            temperature[i] += delta
            if delta > 5.0:
                is_anomaly[i] = True

    elif cfg.failure_mode == "step":
        # Sudden step change — component partially fails
        step_amount = cfg.failure_severity * 20.0
        temperature[failure_start_idx:] += step_amount
        is_anomaly[failure_start_idx:] = True

    elif cfg.failure_mode == "intermittent":
        # Intermittent spikes — periodic overheating events
        spike_interval = int(24 * 60 / cfg.sample_interval_minutes)  # ~daily
        for i in range(failure_start_idx, n_samples, spike_interval):
            spike_duration = np.random.randint(4, 12)
            spike_magnitude = cfg.failure_severity * np.random.uniform(15, 35)
            end_idx = min(i + spike_duration, n_samples)
            # Gaussian-shaped spike
            for j in range(i, end_idx):
                frac = (j - i) / max(spike_duration, 1)
                spike = spike_magnitude * np.exp(-((frac - 0.3) ** 2) / 0.1)
                temperature[j] += spike
                is_anomaly[j] = True

    # ── Build DataFrame ───────────────────────────────────────────────
    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": temperature.astype(np.float32),
        "ambient_temp": ambient.astype(np.float32),
        "load_factor": load_factor.astype(np.float32),
        "is_anomaly": is_anomaly,
    })

    return df


def generate_multi_equipment_dataset(
    n_equipment: int = 5,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Generate temperature time-series for multiple equipment units.

    Returns a dict mapping equipment_id to DataFrame, with varied
    failure modes across units.
    """
    np.random.seed(seed)
    failure_modes = ["none", "gradual", "step", "intermittent", "none"]
    baselines = [45, 55, 38, 62, 50]

    datasets = {}
    for i in range(n_equipment):
        config = TimeSeriesConfig(
            duration_days=90,
            baseline_temp=baselines[i % len(baselines)],
            failure_mode=failure_modes[i % len(failure_modes)],
            failure_start_day=np.random.randint(45, 75),
            failure_severity=np.random.uniform(0.8, 1.5),
        )
        datasets[f"equipment_{i:03d}"] = generate_temperature_series(
            config, seed=seed + i
        )

    return datasets
