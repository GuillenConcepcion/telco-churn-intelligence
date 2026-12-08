"""Enterprise Model Training Pipeline with MLflow Tracking and Multi-Horizon Architecture.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import mlflow
import numpy as np
import pandas as pd

from src.config import settings
from src.models.churn_classifier import MultiHorizonChurnClassifier

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Orquestador enterprise de entrenamiento con registro reproducible en MLflow."""

    def __init__(self, experiment_name: Optional[str] = None):
        self.experiment_name = experiment_name or settings.MLFLOW_EXPERIMENT_NAME
        try:
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(self.experiment_name)
        except Exception as e:
            logger.warning("No se pudo conectar a MLflow Tracking Server (%s). Modo local activo.", e)
            
        self.classifier = MultiHorizonChurnClassifier(random_state=settings.RANDOM_STATE)
        self.is_fitted: bool = False

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        horizon_targets: Optional[Dict[str, pd.Series]] = None,
        log_to_mlflow: bool = True,
    ) -> MultiHorizonChurnClassifier:
        """Entrena el clasificador calibrado global y los modelos auxiliares multi-horizonte."""
        logger.info("Iniciando entrenamiento del clasificador campeón en ModelTrainer...")
        
        if log_to_mlflow:
            try:
                with mlflow.start_run(run_name="odysseus_churn_champion_run") as run:
                    mlflow.log_param("random_state", settings.RANDOM_STATE)
                    mlflow.log_param("calibrator_method", "isotonic_pava")
                    mlflow.log_param("n_train_samples", len(X_train))
                    mlflow.log_param("n_features", X_train.shape[1])
                    
                    self.classifier.fit(X_train, y_train, horizon_targets=horizon_targets)
                    
                    # Persistir modelo serializado
                    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
                    model_path = settings.MODELS_DIR / "champion_churn_model.joblib"
                    joblib.dump(self.classifier.calibrated_classifier, model_path)
                    
                    mlflow.log_artifact(str(model_path), artifact_path="models")
                    logger.info("Entrenamiento registrado en MLflow Run: %s", run.info.run_id)
            except Exception as e:
                logger.warning("Fallo al registrar en MLflow: %s. Procediendo con persistencia local.", e)
                self.classifier.fit(X_train, y_train, horizon_targets=horizon_targets)
                settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
                joblib.dump(self.classifier.calibrated_classifier, settings.MODELS_DIR / "champion_churn_model.joblib")
        else:
            self.classifier.fit(X_train, y_train, horizon_targets=horizon_targets)
            settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.classifier.calibrated_classifier, settings.MODELS_DIR / "champion_churn_model.joblib")

        self.is_fitted = True
        return self.classifier
