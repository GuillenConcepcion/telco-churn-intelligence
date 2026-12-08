"""Multi-Horizon Calibrated Ensemble for Telco Churn Prediction.

Entrena y calibra:
1. Regresión Logística regularizada L2 (Baseline interpretable).
2. XGBoost + LightGBM con calibración isotónica PAVA (CalibratedClassifierCV).
3. Modelos multi-horizonte para predicción de riesgo a 30, 60 y 90 días.
4. Métricas rigurosas: ROC-AUC, PR-AUC, Brier Score, Macro-F1 y Lift en deciles superiores.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
import xgboost as xgb

from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ModelMetrics:
    model_name: str
    target_name: str
    roc_auc: float
    pr_auc: float
    brier_score: float
    macro_f1: float
    accuracy: float
    lift_top_10pct: float
    lift_top_20pct: float


def compute_lift_at_k(y_true: np.ndarray, y_prob: np.ndarray, k_pct: float) -> float:
    """Calcula el Lift de la campaña en el top K% de clientes con mayor score."""
    n = len(y_true)
    top_k_count = max(1, int(n * k_pct))
    order = np.argsort(y_prob)[::-1]
    top_k_true = y_true[order[:top_k_count]]
    
    rate_top_k = np.mean(top_k_true)
    rate_global = max(1e-6, np.mean(y_true))
    return float(rate_top_k / rate_global)


class MultiHorizonChurnClassifier:
    """Clasificador calibrado multi-horizonte para Churn (30d, 60d, 90d y Global)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.baseline_logistic_: Optional[LogisticRegression] = None
        self.champion_model_: Optional[Any] = None  # Campeón Prescriptivo (Calibrated LightGBM)
        self.discriminative_champion_: Optional[cb.CatBoostClassifier] = None  # Campeón Discriminativo (CatBoost)
        self.models_by_horizon_: Dict[str, Any] = {}
        self.metrics_: Dict[str, ModelMetrics] = {}
        self.feature_names_: List[str] = []

    def fit_baseline_logistic(self, X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
        """Ajusta una regresión logística interpretable con penalización Ridge (L2)."""
        logger.info("Entrenando Regresión Logística interpretable (Baseline)...")
        lr = LogisticRegression(
            C=0.1,
            max_iter=1000,
            penalty="l2",
            random_state=self.random_state,
            class_weight="balanced",
        )
        lr.fit(X_train, y_train)
        self.baseline_logistic_ = lr
        return lr

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train_global: pd.Series,
        y_train_30d: pd.Series,
        y_train_60d: pd.Series,
        y_train_90d: pd.Series,
    ) -> "MultiHorizonChurnClassifier":
        self.feature_names_ = list(X_train.columns)

        # 1. Baseline Logístico
        self.fit_baseline_logistic(X_train, y_train_global)

        # 2a. Modelo Campeón Prescriptivo: LightGBM con Calibración Isotónica PAVA
        logger.info("Ajustando modelo campeón prescriptivo: LightGBM calibrado...")
        base_lgb = lgb.LGBMClassifier(
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.random_state,
            verbose=-1,
        )
        
        calibrated_champion = CalibratedClassifierCV(
            estimator=base_lgb,
            method="isotonic",
            cv=3,
        )
        calibrated_champion.fit(X_train, y_train_global)
        self.champion_model_ = calibrated_champion
        self.models_by_horizon_["global"] = calibrated_champion

        # 2b. Modelo Campeón Discriminativo: CatBoost (Oblivious Trees)
        logger.info("Ajustando modelo campeón discriminativo: CatBoost...")
        cat_model = cb.CatBoostClassifier(
            iterations=180,
            learning_rate=0.05,
            depth=5,
            auto_class_weights="Balanced",
            random_seed=self.random_state,
            verbose=False,
        )
        cat_model.fit(X_train, y_train_global)
        self.discriminative_champion_ = cat_model

        # 3. Modelos Específicos por Horizonte Temporal
        horizon_targets = {
            "30d": y_train_30d,
            "60d": y_train_60d,
            "90d": y_train_90d,
        }

        for horizon, y_h in horizon_targets.items():
            logger.info("Entrenando clasificador específico para horizonte %s...", horizon)
            h_model = xgb.XGBClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=max(1.0, float((1.0 - y_h.mean()) / max(0.01, y_h.mean()))),
                random_state=self.random_state,
                eval_metric="logloss",
            )
            cal_h = CalibratedClassifierCV(estimator=h_model, method="isotonic", cv=3)
            cal_h.fit(X_train, y_h)
            self.models_by_horizon_[horizon] = cal_h

        logger.info("Todos los modelos multi-horizonte han sido entrenados y calibrados con éxito.")
        return self

    def predict_probabilities(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Calcula probabilidades calibradas para cada horizonte temporal y score discriminativo."""
        probs = {}
        for horizon, model in self.models_by_horizon_.items():
            probs[horizon] = model.predict_proba(X)[:, 1]
            
        # Añadir probabilidad del baseline logístico
        if self.baseline_logistic_ is not None:
            probs["baseline_logistic"] = self.baseline_logistic_.predict_proba(X)[:, 1]

        # Añadir score del campeón discriminativo CatBoost
        if self.discriminative_champion_ is not None:
            probs["discriminative_catboost"] = self.discriminative_champion_.predict_proba(X)[:, 1]

        return probs

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test_global: pd.Series,
        y_test_30d: pd.Series,
        y_test_60d: pd.Series,
        y_test_90d: pd.Series,
    ) -> Dict[str, ModelMetrics]:
        """Evalúa todos los modelos en test out-of-sample calculando métricas de negocio."""
        probs = self.predict_probabilities(X_test)
        targets = {
            "global": (y_test_global.to_numpy(), probs["global"], "Champion_Calibrated_LGBM"),
            "baseline_logistic": (y_test_global.to_numpy(), probs["baseline_logistic"], "Baseline_LogisticRegression"),
            "30d": (y_test_30d.to_numpy(), probs["30d"], "XGBoost_Calibrated_30d"),
            "60d": (y_test_60d.to_numpy(), probs["60d"], "XGBoost_Calibrated_60d"),
            "90d": (y_test_90d.to_numpy(), probs["90d"], "XGBoost_Calibrated_90d"),
        }
        if "discriminative_catboost" in probs:
            targets["discriminative_catboost"] = (
                y_test_global.to_numpy(),
                probs["discriminative_catboost"],
                "Champion_Discriminative_CatBoost",
            )

        results = {}
        for key, (y_t, p_pred, m_name) in targets.items():
            binary_preds = (p_pred >= 0.5).astype(int)
            roc = float(roc_auc_score(y_t, p_pred))
            pr = float(average_precision_score(y_t, p_pred))
            brier = float(brier_score_loss(y_t, p_pred))
            f1 = float(f1_score(y_t, binary_preds, average="macro"))
            acc = float(accuracy_score(y_t, binary_preds))
            lift10 = compute_lift_at_k(y_t, p_pred, 0.10)
            lift20 = compute_lift_at_k(y_t, p_pred, 0.20)

            metric_obj = ModelMetrics(
                model_name=m_name,
                target_name=key,
                roc_auc=round(roc, 4),
                pr_auc=round(pr, 4),
                brier_score=round(brier, 4),
                macro_f1=round(f1, 4),
                accuracy=round(acc, 4),
                lift_top_10pct=round(lift10, 2),
                lift_top_20pct=round(lift20, 2),
            )
            results[key] = metric_obj
            self.metrics_[key] = metric_obj
            logger.info("[%s - %s] ROC-AUC: %.4f, PR-AUC: %.4f, Lift@10%%: %.2fx", m_name, key, roc, pr, lift10)

        return results

    def save_artifacts(self, output_dir: Optional[Path] = None):
        """Persiste los artefactos de modelos entrenados en el directorio models/."""
        if output_dir is None:
            output_dir = settings.MODELS_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.champion_model_, output_dir / "champion_churn_model.joblib")
        joblib.dump(self.baseline_logistic_, output_dir / "baseline_logistic_model.joblib")
        joblib.dump(self.models_by_horizon_, output_dir / "multi_horizon_models.joblib")
        joblib.dump(self.feature_names_, output_dir / "feature_names.joblib")
        if self.discriminative_champion_ is not None:
            joblib.dump(self.discriminative_champion_, output_dir / "champion_discriminative_catboost.joblib")
        logger.info("Artefactos de modelos (incluyendo Dual Champions) guardados exitosamente en: %s", output_dir)
