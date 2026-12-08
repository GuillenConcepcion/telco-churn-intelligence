"""Comprehensive Algorithmic Benchmarking Suite for Telco Churn Intelligence.

Compara de forma estricta e idéntica 7 familias de algoritmos:
1. Logistic Regression (Ridge L2 regularizado - Baseline interpretable)
2. Random Forest Classifier (Bagging ensemble)
3. Extra Trees Classifier (Extremely Randomized Trees)
4. XGBoost Classifier (Exact greedy gradient boosting)
5. LightGBM Classifier (GOSS + Leaf-wise gradient boosting)
6. CatBoost Classifier (Symmetric oblivious trees)
7. Champion Calibrated LightGBM (Calibración isotónica PAVA)

Métricas auditadas:
- Capacidad discriminativa: ROC-AUC, PR-AUC (Average Precision)
- Calidad probabilística: Brier Score Loss, Log Loss
- Rendimiento binario: Accuracy, Precision, Recall, Specificity, Macro F1, Weighted F1
- Métricas de negocio: Lift@10%, Lift@20%
- Eficiencia computacional MLOps: Training time (ms), Inference latency (µs/sample), Model footprint (KB)

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import io
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple
import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
import xgboost as xgb

from src.models.churn_classifier import compute_lift_at_k

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkRecord:
    algorithm_name: str
    family: str
    roc_auc: float
    pr_auc: float
    brier_score: float
    log_loss_val: float
    accuracy: float
    precision: float
    recall: float
    specificity: float
    f1_macro: float
    f1_weighted: float
    lift_top_10pct: float
    lift_top_20pct: float
    training_time_ms: float
    inference_latency_us: float
    model_size_kb: float


class ModelBenchmarkSuite:
    """Suite de benchmarking y evaluación comparativa de algoritmos."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.results_: List[BenchmarkRecord] = []
        self.trained_models_: Dict[str, Any] = {}

    def get_candidate_models(self, scale_pos_weight: float = 2.77) -> Dict[str, Tuple[str, Any]]:
        """Instancia los 7 modelos candidatos bajo hiperparámetros estandarizados."""
        return {
            "Logistic_Regression_L2": (
                "Linear (Parametric)",
                LogisticRegression(C=0.1, max_iter=1000, penalty="l2", random_state=self.random_state, class_weight="balanced")
            ),
            "Random_Forest": (
                "Bagging Trees",
                RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_split=5, random_state=self.random_state, class_weight="balanced", n_jobs=-1)
            ),
            "Extra_Trees": (
                "Randomized Bagging",
                ExtraTreesClassifier(n_estimators=150, max_depth=10, min_samples_split=5, random_state=self.random_state, class_weight="balanced", n_jobs=-1)
            ),
            "XGBoost": (
                "Gradient Boosting (Exact)",
                xgb.XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=5, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=scale_pos_weight, random_state=self.random_state, eval_metric="logloss")
            ),
            "LightGBM": (
                "Gradient Boosting (GOSS)",
                lgb.LGBMClassifier(n_estimators=180, learning_rate=0.04, num_leaves=31, max_depth=6, subsample=0.85, colsample_bytree=0.85, random_state=self.random_state, verbose=-1)
            ),
            "CatBoost": (
                "Gradient Boosting (Oblivious)",
                cb.CatBoostClassifier(iterations=180, learning_rate=0.05, depth=5, auto_class_weights="Balanced", random_seed=self.random_state, verbose=False)
            ),
            "Champion_Calibrated_LGBM": (
                "Isotonic Ensemble",
                CalibratedClassifierCV(
                    estimator=lgb.LGBMClassifier(n_estimators=180, learning_rate=0.04, num_leaves=31, max_depth=6, subsample=0.85, colsample_bytree=0.85, random_state=self.random_state, verbose=-1),
                    method="isotonic",
                    cv=3
                )
            ),
        }

    def run_benchmark(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """Entrena y evalúa todos los candidatos computando métricas y latencia."""
        self.results_ = []
        self.trained_models_ = {}

        pos_count = y_train.sum()
        neg_count = len(y_train) - pos_count
        ratio = max(1.0, float(neg_count / max(1, pos_count)))

        models = self.get_candidate_models(scale_pos_weight=ratio)
        y_test_arr = y_test.to_numpy(dtype=int)

        logger.info("Iniciando benchmarking comparativo sobre %d modelos candidatos...", len(models))

        for name, (family, estimator) in models.items():
            logger.info("  -> Entrenando: %s (%s)...", name, family)
            t0 = time.perf_counter()
            estimator.fit(X_train, y_train)
            train_time_ms = (time.perf_counter() - t0) * 1000.0

            # Medir latencia de inferencia sobre test (microsegundos por muestra)
            t_inf_start = time.perf_counter()
            probs = estimator.predict_proba(X_test)[:, 1]
            total_inf_time = time.perf_counter() - t_inf_start
            latency_us = (total_inf_time / len(X_test)) * 1_000_000.0

            preds = (probs >= 0.50).astype(int)

            # Métricas discriminativas y probabilísticas
            roc = float(roc_auc_score(y_test_arr, probs))
            pr = float(average_precision_score(y_test_arr, probs))
            brier = float(brier_score_loss(y_test_arr, probs))
            logloss = float(log_loss(y_test_arr, probs))

            # Métricas de clasificación binaria
            acc = float(accuracy_score(y_test_arr, preds))
            prec = float(precision_score(y_test_arr, preds, zero_division=0))
            rec = float(recall_score(y_test_arr, preds, zero_division=0))
            f1_mac = float(f1_score(y_test_arr, preds, average="macro"))
            f1_wgt = float(f1_score(y_test_arr, preds, average="weighted"))

            # Especificidad (TN / (TN + FP))
            tn = np.sum((y_test_arr == 0) & (preds == 0))
            fp = np.sum((y_test_arr == 0) & (preds == 1))
            spec = float(tn / max(1, (tn + fp)))

            # Métricas de negocio (Lift en deciles)
            lift10 = compute_lift_at_k(y_test_arr, probs, 0.10)
            lift20 = compute_lift_at_k(y_test_arr, probs, 0.20)

            # Tamaño del modelo en memoria serializada
            buf = io.BytesIO()
            joblib.dump(estimator, buf)
            model_size_kb = float(len(buf.getvalue()) / 1024.0)

            record = BenchmarkRecord(
                algorithm_name=name,
                family=family,
                roc_auc=round(roc, 4),
                pr_auc=round(pr, 4),
                brier_score=round(brier, 4),
                log_loss_val=round(logloss, 4),
                accuracy=round(acc, 4),
                precision=round(prec, 4),
                recall=round(rec, 4),
                specificity=round(spec, 4),
                f1_macro=round(f1_mac, 4),
                f1_weighted=round(f1_wgt, 4),
                lift_top_10pct=round(lift10, 2),
                lift_top_20pct=round(lift20, 2),
                training_time_ms=round(train_time_ms, 1),
                inference_latency_us=round(latency_us, 1),
                model_size_kb=round(model_size_kb, 1),
            )
            self.results_.append(record)
            self.trained_models_[name] = estimator

        df_bench = pd.DataFrame([asdict(r) for r in self.results_])
        df_bench = df_bench.sort_values(by="roc_auc", ascending=False).reset_index(drop=True)
        return df_bench
