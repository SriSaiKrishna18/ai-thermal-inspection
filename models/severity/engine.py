"""
models.severity.engine
======================
Severity scoring engine — NETA MTS rule-based classification.

Design Decision (Audit Round 2)
--------------------------------
The GBT classifier has been REMOVED from the production ensemble.

Why: The ML model was trained on self-generated labels derived from
the same threshold rules it was ensembled with. This makes the ensemble
an optimization of two identical signals — the circularity is not
resolvable without independently labeled thermal anomaly data.

The severity system is now purely rule-based using NETA MTS / IEC TR
62271-303 delta-T thresholds. This is the honest architecture: the
rules ARE the classifier, not a wrapper around one.

The ML scorer remains available via `research_score()` for ablation
studies if real labeled data becomes available in the future. It is
explicitly marked as circular and not called in production scoring.
"""

import logging
from typing import Optional

from models.severity.rules import classify_severity, classify_severity_proxy, RECOMMENDED_ACTIONS

logger = logging.getLogger(__name__)


class SeverityEngine:
    """
    Rule-based severity scoring engine using NETA MTS thresholds.

    Production scoring uses delta-T rules only. No ML ensemble.
    """

    def __init__(self):
        pass

    def score(
        self,
        delta_t: float,
        component_type: str = "other",
        max_temp: float = 0.0,
        **kwargs,
    ) -> dict:
        """
        Compute severity score using NETA MTS delta-T rules.

        Parameters
        ----------
        delta_t : float
            Temperature above baseline (°C). If operating in proxy
            mode (uncalibrated pixel values), use `score_proxy()`.
        component_type : str
            Component class (unused in current rules but reserved
            for component-specific thresholds in future).
        max_temp : float
            Maximum temperature reading (for output metadata).

        Returns
        -------
        dict
            - label: str (normal/warning/critical/emergency)
            - score: float (0-100)
            - action: str (recommended action)
            - confidence: float (1.0 for calibrated, 0.5 for proxy)
            - severity_method: "rules_only"
            - standards_reference: "NETA MTS / IEC TR 62271-303"
        """
        rule_result = classify_severity(delta_t, component_type, max_temp)

        return {
            "label": rule_result.label,
            "score": rule_result.score,
            "action": RECOMMENDED_ACTIONS[rule_result.label],
            "confidence": 1.0,
            "severity_method": "rules_only",
            "standards_reference": "NETA MTS / IEC TR 62271-303",
        }

    def score_proxy(
        self,
        max_intensity: float,
        mean_intensity: float = 0.0,
        std_intensity: float = 0.0,
    ) -> dict:
        """
        Severity scoring for uncalibrated 8-bit proxy data.

        Confidence is capped at 0.5 — these are pixel intensities,
        not temperatures. The thresholds are approximate.

        Parameters
        ----------
        max_intensity : float
            Maximum pixel intensity (0-255 range).
        mean_intensity, std_intensity : float
            Additional statistics (for output metadata).

        Returns
        -------
        dict
            Same structure as score(), with confidence=0.5.
        """
        result = classify_severity_proxy(max_intensity)

        return {
            "label": result.label,
            "score": result.score,
            "action": RECOMMENDED_ACTIONS[result.label],
            "confidence": 0.5,
            "severity_method": "proxy_rules",
            "standards_reference": "NETA MTS / IEC TR 62271-303 (proxy — NOT calibrated ΔT)",
            "proxy_warning": (
                "Scoring based on 8-bit pixel intensity, not calibrated "
                "temperature. Thresholds are approximate. For reliable "
                "severity assessment, use radiometric data with score()."
            ),
        }

    def research_score(
        self,
        delta_t: float,
        component_type: str = "other",
        max_temp: float = 0.0,
        trend_slope: float = 0.0,
        anomaly_area_ratio: float = 0.0,
        time_since_inspection: float = 24.0,
        research_ml_model_path: str = "models/severity/weights/severity_rf.joblib",
    ) -> dict:
        """
        RESEARCH ONLY — ML-augmented scoring with circular training caveat.

        ⚠️ This method uses a GBT classifier trained on self-generated
        labels derived from the same rule-based thresholds. The ML score
        is NOT an independent assessment. It exists only for ablation
        studies comparing rule-only vs. rule+ML when real labeled data
        becomes available.

        DO NOT use this in production. Use score() instead.
        """
        try:
            from models.severity.ml_scorer import MLSeverityScorer
            ml_scorer = MLSeverityScorer(research_ml_model_path)
            if ml_scorer._model is None:
                return {"error": "ML model not loaded", "circular_training_warning": True}

            ml_result = ml_scorer.predict(
                delta_t=delta_t,
                component_type=component_type,
                max_temp=max_temp,
                trend_slope=trend_slope,
                anomaly_area_ratio=anomaly_area_ratio,
                time_since_inspection=time_since_inspection,
            )
            ml_result["circular_training_warning"] = (
                "This score is from a model trained on self-generated labels. "
                "It reproduces the rule-based system, not independent ground truth."
            )
            return ml_result
        except Exception as e:
            return {"error": str(e), "circular_training_warning": True}
