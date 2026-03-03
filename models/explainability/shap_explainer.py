"""
models.explainability.shap_explainer
=====================================
SHAP (SHapley Additive exPlanations) for the severity classification model.

Provides per-prediction feature importance to answer:
"Why was this component flagged as [severity level]?"
"""

import logging
from typing import Optional

import numpy as np

from models.severity.ml_scorer import FEATURE_NAMES, ID_TO_LABEL

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    SHAP explainer for the severity Random Forest classifier.

    Uses TreeExplainer for fast, exact Shapley values
    on tree-based models.
    """

    def __init__(self, model=None):
        self._model = model
        self._explainer = None

        if model is not None:
            self._init_explainer()

    def _init_explainer(self):
        """Initialize SHAP TreeExplainer."""
        try:
            import shap
            self._explainer = shap.TreeExplainer(self._model)
            logger.info("SHAP TreeExplainer initialized")
        except ImportError:
            logger.warning("shap not installed. Install with: pip install shap")

    def load_model(self, model_path: str):
        """Load model and initialize explainer."""
        try:
            import joblib
            self._model = joblib.load(model_path)
            self._init_explainer()
        except Exception as e:
            logger.error(f"Could not load model: {e}")

    def explain(
        self,
        features: np.ndarray,
        top_k: int = 5,
    ) -> dict:
        """
        Explain a single prediction using SHAP values.

        Parameters
        ----------
        features : np.ndarray (1, n_features) or (n_features,)
            Input feature vector.
        top_k : int
            Number of top contributing features to return.

        Returns
        -------
        dict
            - prediction: str (severity label)
            - shap_values: dict[str, float] (per-feature SHAP values)
            - top_features: list[dict] (top contributing features)
            - expected_value: float (base prediction)
        """
        if self._explainer is None:
            return self._fallback_explain(features)

        import shap

        features = np.atleast_2d(features)

        # Get SHAP values
        shap_values = self._explainer.shap_values(features)

        # Get prediction
        pred_proba = self._model.predict_proba(features)[0]
        pred_class = np.argmax(pred_proba)
        pred_label = ID_TO_LABEL[pred_class]

        # Extract SHAP values for predicted class
        if isinstance(shap_values, list):
            class_shap = shap_values[pred_class][0]
        else:
            class_shap = shap_values[0]

        # Build feature importance dict
        feature_shap = {}
        for name, val in zip(FEATURE_NAMES, class_shap):
            feature_shap[name] = float(val)

        # Sort by absolute SHAP value
        sorted_features = sorted(
            feature_shap.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        top_features = []
        for name, shap_val in sorted_features[:top_k]:
            direction = "increases" if shap_val > 0 else "decreases"
            top_features.append({
                "feature": name,
                "shap_value": shap_val,
                "feature_value": float(features[0][FEATURE_NAMES.index(name)]),
                "direction": direction,
                "impact": "high" if abs(shap_val) > 0.1 else "moderate" if abs(shap_val) > 0.05 else "low",
            })

        return {
            "prediction": pred_label,
            "confidence": float(pred_proba[pred_class]),
            "shap_values": feature_shap,
            "top_features": top_features,
            "expected_value": float(self._explainer.expected_value[pred_class])
                             if isinstance(self._explainer.expected_value, (list, np.ndarray))
                             else float(self._explainer.expected_value),
        }

    def _fallback_explain(self, features: np.ndarray) -> dict:
        """Fallback when SHAP is not available."""
        features = np.atleast_2d(features)

        # Simple feature importance based on magnitude
        feature_importance = {}
        for i, name in enumerate(FEATURE_NAMES):
            feature_importance[name] = float(abs(features[0][i]))

        return {
            "prediction": "unknown",
            "confidence": 0.0,
            "shap_values": feature_importance,
            "top_features": [
                {"feature": name, "shap_value": 0.0, "direction": "unknown", "impact": "unknown"}
                for name in FEATURE_NAMES[:3]
            ],
            "expected_value": 0.0,
        }

    def explain_batch(
        self,
        features: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """Explain a batch of predictions."""
        return [
            self.explain(features[i:i+1], top_k)
            for i in range(len(features))
        ]
