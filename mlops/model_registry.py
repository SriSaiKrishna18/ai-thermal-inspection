"""
mlops.model_registry
====================
MLflow model registry integration for ThermalGuard AI.

Manages model versioning, staging, and production deployment:
  - Register trained models with metrics and artifacts
  - Promote models through staging → production pipeline
  - Load production models for inference
  - Track model lineage and comparison
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    MLflow-backed model registry for thermal AI models.

    Handles versioning for all model types:
      - detector (YOLOv10 / ONNX)
      - segmenter (U-Net)
      - severity_scorer (Random Forest)
      - forecaster_lstm (LSTM)
    """

    def __init__(self, tracking_uri: str = "http://localhost:5000"):
        self.tracking_uri = tracking_uri
        self._client = None
        self._init_mlflow()

    def _init_mlflow(self):
        """Initialize MLflow client."""
        try:
            import mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            self._client = mlflow.tracking.MlflowClient()
            logger.info(f"MLflow connected: {self.tracking_uri}")
        except ImportError:
            logger.warning("mlflow not installed. Model registry unavailable.")
        except Exception as e:
            logger.warning(f"MLflow connection failed: {e}")

    def register_model(
        self,
        model_name: str,
        model_path: str,
        metrics: dict,
        params: dict = None,
        tags: dict = None,
        artifacts: list[str] = None,
    ) -> Optional[str]:
        """
        Register a trained model with its metrics and parameters.

        Parameters
        ----------
        model_name : str
            Registry name (e.g., 'thermalguard-detector')
        model_path : str
            Path to the model file (.onnx, .pt, .joblib)
        metrics : dict
            Training/validation metrics
        params : dict
            Hyperparameters used for training
        tags : dict
            Optional metadata tags
        artifacts : list[str]
            Additional artifact files to log

        Returns
        -------
        str or None
            Model version string if registered, None on failure
        """
        try:
            import mlflow

            with mlflow.start_run(run_name=f"{model_name}-training"):
                # Log parameters
                if params:
                    mlflow.log_params(params)

                # Log metrics
                mlflow.log_metrics(metrics)

                # Log tags
                if tags:
                    mlflow.set_tags(tags)

                # Log model artifact
                mlflow.log_artifact(model_path)

                # Log additional artifacts
                if artifacts:
                    for art_path in artifacts:
                        mlflow.log_artifact(art_path)

                # Register model
                run_id = mlflow.active_run().info.run_id
                model_uri = f"runs:/{run_id}/{Path(model_path).name}"
                result = mlflow.register_model(model_uri, model_name)

                logger.info(f"Model registered: {model_name} v{result.version}")
                return result.version

        except Exception as e:
            logger.error(f"Model registration failed: {e}")
            return None

    def promote_model(
        self,
        model_name: str,
        version: str,
        stage: str = "Production",
    ) -> bool:
        """Promote a model version to a stage (Staging/Production)."""
        try:
            self._client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage,
            )
            logger.info(f"Model {model_name} v{version} → {stage}")
            return True
        except Exception as e:
            logger.error(f"Promotion failed: {e}")
            return False

    def load_production_model(self, model_name: str):
        """Load the current production model."""
        try:
            import mlflow
            model_uri = f"models:/{model_name}/Production"
            return mlflow.pyfunc.load_model(model_uri)
        except Exception as e:
            logger.error(f"Could not load production model {model_name}: {e}")
            return None

    def get_model_info(self, model_name: str) -> dict:
        """Get info about all versions of a registered model."""
        try:
            versions = self._client.search_model_versions(f"name='{model_name}'")
            return {
                "name": model_name,
                "versions": [
                    {
                        "version": v.version,
                        "stage": v.current_stage,
                        "status": v.status,
                        "created": v.creation_timestamp,
                    }
                    for v in versions
                ],
            }
        except Exception as e:
            logger.error(f"Could not get model info: {e}")
            return {"name": model_name, "versions": []}

    def compare_models(self, model_name: str, v1: str, v2: str) -> dict:
        """Compare metrics between two model versions."""
        try:
            run1 = self._client.get_model_version(model_name, v1)
            run2 = self._client.get_model_version(model_name, v2)

            metrics1 = self._client.get_run(run1.run_id).data.metrics
            metrics2 = self._client.get_run(run2.run_id).data.metrics

            comparison = {}
            for key in set(list(metrics1.keys()) + list(metrics2.keys())):
                comparison[key] = {
                    f"v{v1}": metrics1.get(key),
                    f"v{v2}": metrics2.get(key),
                    "delta": (metrics2.get(key, 0) or 0) - (metrics1.get(key, 0) or 0),
                }
            return comparison
        except Exception as e:
            logger.error(f"Comparison failed: {e}")
            return {}
