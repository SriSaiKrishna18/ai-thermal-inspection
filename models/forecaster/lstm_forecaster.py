"""
models.forecaster.lstm_forecaster
==================================
LSTM-based multivariate temperature forecaster.

Architecture:
  - Input features: temperature, ambient_temp, load_factor, time_encoding
  - Sequence-to-one: 168h lookback → 24h/48h/72h temperature prediction
  - 2-layer LSTM with dropout
  - Residual connection from last input to output
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TemperatureLSTM(nn.Module):
    """
    LSTM model for temperature forecasting.

    Parameters
    ----------
    input_size : int
        Number of input features per timestep.
    hidden_size : int
        LSTM hidden state dimension.
    num_layers : int
        Number of LSTM layers.
    dropout : float
        Dropout between LSTM layers.
    forecast_horizons : list[int]
        Number of steps ahead to predict (e.g., [96, 192, 288] for 24/48/72h at 15min).
    """

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        forecast_horizons: list[int] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizons = forecast_horizons or [96, 192, 288]  # 24h, 48h, 72h

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        # Multi-horizon output heads
        self.output_heads = nn.ModuleDict({
            f"h{h}": nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, 1),
            )
            for h in self.horizons
        })

    def forward(
        self, x: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor (B, seq_len, input_size)
            Input sequence.

        Returns
        -------
        dict[str, torch.Tensor]
            Predictions for each horizon: {"h96": (B, 1), "h192": (B, 1), ...}
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]  # (B, hidden_size)

        # Residual: add last known temperature
        last_temp = x[:, -1, 0:1]  # first feature = temperature

        predictions = {}
        for key, head in self.output_heads.items():
            pred = head(last_hidden) + last_temp  # residual connection
            predictions[key] = pred

        return predictions


class LSTMForecaster:
    """
    LSTM-based temperature forecaster for a single equipment unit.

    Trains on historical time-series and predicts future temperatures
    at 24h, 48h, and 72h horizons.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        lookback_hours: int = 168,  # 7 days
        device: str = "cpu",
    ):
        self.lookback_hours = lookback_hours
        self.lookback_steps = lookback_hours * 4  # 15-min intervals
        self.device = torch.device(device)
        self._model = None
        self._scaler = None  # feature normalization

        if model_path and Path(model_path).exists():
            self.load(model_path)

    def _build_model(self) -> TemperatureLSTM:
        """Create a new LSTM model."""
        return TemperatureLSTM(
            input_size=4,  # temperature, ambient, load, time_encoding
            hidden_size=128,
            num_layers=2,
            dropout=0.2,
        ).to(self.device)

    def prepare_data(self, df) -> Tuple[np.ndarray, dict]:
        """
        Prepare time-series data for LSTM training.

        Parameters
        ----------
        df : pd.DataFrame
            Columns: timestamp, temperature, ambient_temp, load_factor

        Returns
        -------
        features : np.ndarray (N, 4)
        scalers : dict with mean/std for denormalization
        """
        import pandas as pd

        # Extract features
        temp = df["temperature"].values.astype(np.float32)
        ambient = df["ambient_temp"].values.astype(np.float32) if "ambient_temp" in df else np.full_like(temp, 22.0)
        load = df["load_factor"].values.astype(np.float32) if "load_factor" in df else np.full_like(temp, 0.7)

        # Time encoding (hour of day, normalized to [0, 1])
        if "timestamp" in df.columns:
            hours = pd.to_datetime(df["timestamp"]).dt.hour.values.astype(np.float32)
        else:
            hours = np.zeros_like(temp)
        time_enc = np.sin(2 * np.pi * hours / 24)

        # Normalize
        scalers = {
            "temp_mean": float(np.mean(temp)),
            "temp_std": float(np.std(temp)) + 1e-8,
            "ambient_mean": float(np.mean(ambient)),
            "ambient_std": float(np.std(ambient)) + 1e-8,
        }

        features = np.stack([
            (temp - scalers["temp_mean"]) / scalers["temp_std"],
            (ambient - scalers["ambient_mean"]) / scalers["ambient_std"],
            load,
            time_enc,
        ], axis=-1)

        self._scaler = scalers
        return features, scalers

    def _create_sequences(
        self, features: np.ndarray, horizons: list[int] = None
    ) -> Tuple[torch.Tensor, dict]:
        """Create windowed sequences for training."""
        horizons = horizons or [96, 192, 288]
        max_horizon = max(horizons)

        X_list = []
        Y_dict = {f"h{h}": [] for h in horizons}

        for i in range(len(features) - self.lookback_steps - max_horizon):
            X_list.append(features[i:i + self.lookback_steps])
            for h in horizons:
                target_idx = i + self.lookback_steps + h - 1
                Y_dict[f"h{h}"].append(features[target_idx, 0])  # temperature only

        X = torch.tensor(np.array(X_list), dtype=torch.float32)
        Y = {k: torch.tensor(v, dtype=torch.float32).unsqueeze(-1) for k, v in Y_dict.items()}

        return X, Y

    def train(
        self,
        df,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        val_split: float = 0.2,
    ) -> dict:
        """
        Train the LSTM forecaster.

        Returns training history dict.
        """
        features, scalers = self.prepare_data(df)
        X, Y = self._create_sequences(features)

        if len(X) == 0:
            logger.warning("Not enough data for LSTM training")
            return {"error": "insufficient data"}

        # Train/val split (temporal — no shuffling)
        split_idx = int(len(X) * (1 - val_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        Y_train = {k: v[:split_idx] for k, v in Y.items()}
        Y_val = {k: v[split_idx:] for k, v in Y.items()}

        logger.info(f"LSTM training: {len(X_train)} train, {len(X_val)} val sequences")

        # Build model
        self._model = self._build_model()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5,
        )

        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, epochs + 1):
            # Train
            self._model.train()
            train_losses = []
            for start in range(0, len(X_train), batch_size):
                end = min(start + batch_size, len(X_train))
                x_batch = X_train[start:end].to(self.device)
                preds = self._model(x_batch)

                loss = sum(
                    nn.MSELoss()(preds[k], Y_train[k][start:end].to(self.device))
                    for k in preds
                ) / len(preds)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(loss.item())

            # Validate
            self._model.eval()
            with torch.no_grad():
                x_val = X_val.to(self.device)
                val_preds = self._model(x_val)
                val_loss = sum(
                    nn.MSELoss()(val_preds[k], Y_val[k].to(self.device))
                    for k in val_preds
                ) / len(val_preds)

            train_loss = np.mean(train_losses)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss.item())
            scheduler.step(val_loss)

            if epoch % 10 == 0:
                logger.info(
                    f"Epoch {epoch}/{epochs} | "
                    f"Train: {train_loss:.6f} | Val: {val_loss:.6f}"
                )

        return history

    def forecast(self, recent_data, load_factor: float = 0.7) -> dict:
        """
        Forecast future temperatures from recent data.

        Parameters
        ----------
        recent_data : pd.DataFrame
            Recent time-series data (at least lookback_hours worth).
        load_factor : float
            Expected load factor.

        Returns
        -------
        dict with forecast_24h, forecast_48h, forecast_72h, trend_slope
        """
        if self._model is None:
            return {"forecast_24h": None, "forecast_48h": None, "forecast_72h": None}

        features, _ = self.prepare_data(recent_data)

        if len(features) < self.lookback_steps:
            return {"forecast_24h": None, "forecast_48h": None, "forecast_72h": None}

        # Take last lookback window
        x = torch.tensor(
            features[-self.lookback_steps:],
            dtype=torch.float32,
        ).unsqueeze(0).to(self.device)

        self._model.eval()
        with torch.no_grad():
            preds = self._model(x)

        # Denormalize predictions
        result = {}
        for key, tensor in preds.items():
            val = tensor.item()
            if self._scaler:
                val = val * self._scaler["temp_std"] + self._scaler["temp_mean"]
            horizon_hours = int(key[1:]) // 4
            result[f"forecast_{horizon_hours}h"] = float(val)

        return result

    def save(self, path: str):
        """Save model and scaler."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self._model.state_dict() if self._model else None,
            "scaler": self._scaler,
        }, path)

    def load(self, path: str):
        """Load model and scaler."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self._model = self._build_model()
        if checkpoint.get("model_state_dict"):
            self._model.load_state_dict(checkpoint["model_state_dict"])
        self._scaler = checkpoint.get("scaler")
        self._model.eval()
