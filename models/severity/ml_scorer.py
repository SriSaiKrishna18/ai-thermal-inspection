"""
models.severity.ml_scorer
=========================
Machine learning severity classifier using Random Forest.

Complements the rule-based engine with data-driven scoring that accounts
for multivariate interactions (temperature + component type + trend + area).
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Feature names for the severity model
FEATURE_NAMES = [
    "delta_t",                  # Temperature above baseline (°C)
    "max_temperature",          # Absolute max temperature (°C)
    "trend_slope",              # Temperature trend (°C/hour)
    "anomaly_area_ratio",       # Fraction of component area that is anomalous
    "time_since_inspection",    # Hours since last inspection
    "component_motor",          # One-hot encoded component types
    "component_transformer",
    "component_bearing",
    "component_electrical_panel",
    "component_pump",
    "component_compressor",
    "component_circuit_breaker",
    "component_server_rack",
    "component_pipe",
    "component_other",
]

SEVERITY_LABELS = ["normal", "warning", "critical", "emergency"]
LABEL_TO_ID = {label: i for i, label in enumerate(SEVERITY_LABELS)}
ID_TO_LABEL = {i: label for i, label in enumerate(SEVERITY_LABELS)}

COMPONENT_TYPES = [
    "motor", "transformer", "bearing", "electrical_panel",
    "pump", "compressor", "circuit_breaker", "server_rack", "pipe", "other",
]


class MLSeverityScorer:
    """
    Random Forest severity classifier.

    Trained on labeled thermal inspection data to predict severity
    from multiple features. Provides feature importance analysis
    and per-prediction confidence.
    """

    def __init__(self, model_path: Optional[str] = None):
        self._model = None
        self._feature_importance = None
        self._kaggle_thresholds = None  # Kaggle model saves thresholds

        if model_path:
            self.load(model_path)
        else:
            default_path = "models/severity/weights/severity_rf.joblib"
            if Path(default_path).exists():
                self.load(default_path)

    def load(self, path: str):
        """Load trained model from disk.

        Supports two formats:
          1. Raw sklearn model (from local training)
          2. Dict with 'model' key (from Kaggle training script)
        """
        try:
            import joblib
            data = joblib.load(path)

            # Handle Kaggle format: dict with 'model' + 'thresholds'
            if isinstance(data, dict) and 'model' in data:
                self._model = data['model']
                self._kaggle_thresholds = data.get('thresholds', None)
                logger.info(f"Loaded Kaggle-trained ML model from {path}")
            else:
                self._model = data

            if hasattr(self._model, "feature_importances_"):
                # Map feature importance with available names
                n_features = len(self._model.feature_importances_)
                if n_features == len(FEATURE_NAMES):
                    self._feature_importance = dict(
                        zip(FEATURE_NAMES, self._model.feature_importances_)
                    )
                else:
                    self._feature_importance = {
                        f"feature_{i}": v
                        for i, v in enumerate(self._model.feature_importances_)
                    }
            logger.info(f"Loaded ML severity model from {path}")
        except Exception as e:
            logger.warning(f"Could not load ML model: {e}")

    def save(self, path: str):
        """Save trained model to disk."""
        try:
            import joblib
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self._model, path)
            logger.info(f"Saved ML severity model to {path}")
        except ImportError:
            logger.error("joblib not installed: pip install joblib")

    def predict(
        self,
        delta_t: float,
        component_type: str = "other",
        max_temp: float = 0.0,
        trend_slope: float = 0.0,
        anomaly_area_ratio: float = 0.0,
        time_since_inspection: float = 24.0,
    ) -> dict:
        """
        Predict severity using the trained Random Forest.

        Returns
        -------
        dict
            - label: str
            - score: float (0-100)
            - confidence: float (0-1)
            - probabilities: dict[str, float]
        """
        if self._model is None:
            return self._fallback_predict(delta_t)

        features = self._build_features(
            delta_t, component_type, max_temp,
            trend_slope, anomaly_area_ratio, time_since_inspection,
        )

        try:
            X = np.array([features])
            # Check if feature count matches model expectation
            expected = getattr(self._model, 'n_features_in_', len(features))
            if len(features) != expected:
                logger.debug(
                    f"Feature mismatch: built {len(features)}, "
                    f"model expects {expected}. Using fallback."
                )
                return self._fallback_predict(delta_t)

            proba = self._model.predict_proba(X)[0]
            pred_id = np.argmax(proba)

            return {
                "label": ID_TO_LABEL.get(pred_id, "normal"),
                "score": self._proba_to_score(proba),
                "confidence": float(proba[pred_id]),
                "probabilities": {
                    ID_TO_LABEL.get(i, f"class_{i}"): float(p)
                    for i, p in enumerate(proba)
                },
            }
        except Exception as e:
            logger.warning(f"ML prediction failed: {e}")
            return self._fallback_predict(delta_t)

    def _build_features(
        self,
        delta_t: float,
        component_type: str,
        max_temp: float,
        trend_slope: float,
        anomaly_area_ratio: float,
        time_since_inspection: float,
    ) -> list:
        """Build feature vector from input parameters."""
        features = [
            delta_t,
            max_temp,
            trend_slope,
            anomaly_area_ratio,
            time_since_inspection,
        ]
        # One-hot encode component type
        for comp in COMPONENT_TYPES:
            features.append(1.0 if component_type == comp else 0.0)

        return features

    def _proba_to_score(self, proba: np.ndarray) -> float:
        """Convert class probabilities to continuous 0-100 score."""
        # Weighted average: normal=12.5, warning=37.5, critical=62.5, emergency=87.5
        centers = [12.5, 37.5, 62.5, 87.5]
        return float(np.dot(proba, centers))

    def _fallback_predict(self, delta_t: float) -> dict:
        """Fallback when no trained model available."""
        from models.severity.rules import classify_severity
        result = classify_severity(delta_t)
        return {
            "label": result.label,
            "score": result.score,
            "confidence": 0.5,  # lower confidence for fallback
            "probabilities": {result.label: 0.8},
        }

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_estimators: int = 200,
        max_depth: int = 12,
        min_samples_leaf: int = 5,
    ):
        """
        Train the Random Forest classifier.

        Parameters
        ----------
        X : np.ndarray (N, 15)
            Feature matrix (see FEATURE_NAMES).
        y : np.ndarray (N,)
            Severity labels as integers (0-3).
        """
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score

        self._model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",  # handle class imbalance
            random_state=42,
            n_jobs=-1,
        )

        self._model.fit(X, y)

        # Cross-validation
        cv_scores = cross_val_score(self._model, X, y, cv=5, scoring="f1_macro")
        logger.info(f"CV F1 (macro): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Feature importance
        self._feature_importance = dict(
            zip(FEATURE_NAMES, self._model.feature_importances_)
        )
        logger.info("Top features:")
        for name, imp in sorted(
            self._feature_importance.items(), key=lambda x: x[1], reverse=True
        )[:5]:
            logger.info(f"  {name}: {imp:.4f}")

    def get_feature_importance(self) -> dict:
        """Return feature importance dict."""
        return self._feature_importance or {}


def generate_training_data(
    n_samples: int = 5000,
    seed: int = 42,
) -> tuple:
    """
    Generate synthetic training data for the severity classifier.

    Uses rule-based labeling with noise to create initial training data.
    This simulates what would come from real labeled inspection data.

    Returns
    -------
    X : np.ndarray (N, 15)
    y : np.ndarray (N,)
    """
    from models.severity.rules import classify_severity

    rng = np.random.RandomState(seed)

    X_list = []
    y_list = []

    for _ in range(n_samples):
        delta_t = rng.exponential(15)  # most readings are low ΔT
        component = rng.choice(COMPONENT_TYPES)
        max_temp = rng.uniform(25, 200)
        trend_slope = rng.normal(0, 0.5)
        area_ratio = rng.beta(2, 10)
        time_since = rng.exponential(48)

        # Get rule-based label
        result = classify_severity(delta_t, component, max_temp)
        label_id = LABEL_TO_ID[result.label]

        # Add noise to some labels (simulates labeling uncertainty)
        if rng.random() < 0.05:
            label_id = min(3, max(0, label_id + rng.choice([-1, 1])))

        features = [delta_t, max_temp, trend_slope, area_ratio, time_since]
        for comp in COMPONENT_TYPES:
            features.append(1.0 if component == comp else 0.0)

        X_list.append(features)
        y_list.append(label_id)

    return np.array(X_list), np.array(y_list)
