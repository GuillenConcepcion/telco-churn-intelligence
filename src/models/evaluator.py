"""Enterprise Model Evaluation Module with Business Metrics and Probability Loss.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from typing import Any, Dict, Optional
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.churn_classifier import compute_lift_at_k

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluador de modelos con métricas de rigor MLOps y retorno de negocio."""

    @staticmethod
    def evaluate(
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        threshold: float = 0.50,
        log_to_mlflow: bool = False,
    ) -> Dict[str, float]:
        """Calcula métricas discriminativas, probabilísticas y de negocio completas."""
        y_arr = y_test.to_numpy(dtype=int)
        
        # Probabilidades y predicciones duras
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "predict"):
            probs = model.predict(X_test)
        else:
            raise ValueError("El modelo proporcionado no cuenta con predict_proba ni predict")

        preds = (probs >= threshold).astype(int)

        # 1. Métricas discriminativas y probabilísticas
        roc = float(roc_auc_score(y_arr, probs))
        pr_auc = float(average_precision_score(y_arr, probs))
        brier = float(brier_score_loss(y_arr, probs))
        logloss = float(log_loss(y_arr, probs))

        # 2. Métricas de clasificación binaria
        acc = float(accuracy_score(y_arr, preds))
        prec = float(precision_score(y_arr, preds, zero_division=0))
        rec = float(recall_score(y_arr, preds, zero_division=0))
        f1_mac = float(f1_score(y_arr, preds, average="macro"))
        f1_wgt = float(f1_score(y_arr, preds, average="weighted"))

        # 3. Métricas de captura comercial
        lift10 = compute_lift_at_k(y_arr, probs, 0.10)
        lift20 = compute_lift_at_k(y_arr, probs, 0.20)

        metrics = {
            "roc_auc": round(roc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "log_loss": round(logloss, 4),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_macro": round(f1_mac, 4),
            "f1_weighted": round(f1_wgt, 4),
            "lift_top_10pct": round(lift10, 2),
            "lift_top_20pct": round(lift20, 2),
        }

        if log_to_mlflow:
            for k, v in metrics.items():
                try:
                    mlflow.log_metric(k, v)
                except Exception:
                    pass

        logger.info("Reporte consolidado de evaluación: ROC=%.4f | Brier=%.4f | Lift@10%%=%.2fx", roc, brier, lift10)
        return metrics
