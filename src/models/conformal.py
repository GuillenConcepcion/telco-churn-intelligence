"""Conformal Prediction Engine for Epistemic Uncertainty Quantification & Human-in-the-Loop Triage.

Implementa Split Conformal Prediction (Inductive Conformal Prediction) para clasificación binaria
con garantía matemática de cobertura marginal en muestras finitas:
P(Y in C(X)) >= 1 - alpha

Referencias Canónicas:
- Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction. UC Berkeley.
- Romano, Y., Sesia, M., & Candès, E. (2020). Classification with Valid and Adaptive Prediction Sets. NeurIPS.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic Learning in a Random World. Springer.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


class ConformalClassificationEngine:
    """Motor de Inferencia Conforme para Clasificación Binaria de Fuga (Churn).

    Garantiza conjuntos de predicción C(x) con cobertura finita libre de distribución:
    - C(x) = {1}: Certidumbre de Churn -> Acción de retención automatizada inmediata.
    - C(x) = {0}: Certidumbre de Retención -> Monitoreo orgánico pasivo.
    - C(x) = {0, 1}: Incertidumbre Epistémica Alta -> HUMAN-IN-THE-LOOP (Escalado a Gestor Senior).
    - C(x) = {}: Anomalía / Outlier OOD -> HUMAN-IN-THE-LOOP (Auditoría técnica).
    """

    def __init__(self, default_alpha: float = 0.10):
        """Inicializa el motor conforme.
        
        Args:
            default_alpha: Nivel de significancia (default 0.10 -> 90% garantía de cobertura).
        """
        self.default_alpha = default_alpha
        self.calibrated_quantiles_: Dict[float, float] = {}
        self.n_cal_samples_: int = 0
        self.calibration_scores_: Optional[np.ndarray] = None
        self.empirical_coverage_: Optional[float] = None
        self.average_set_size_: Optional[float] = None
        self.is_fitted: bool = False

    def compute_nonconformity_scores(self, y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """Calcula los scores de no-conformidad s_i = 1 - P(Y = y_i | x_i).
        
        Para clasificación binaria:
        Si y_i = 1, s_i = 1 - p_i
        Si y_i = 0, s_i = 1 - (1 - p_i) = p_i
        """
        y_arr = np.asarray(y_true, dtype=int)
        p_arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        scores = np.where(y_arr == 1, 1.0 - p_arr, p_arr)
        return scores

    def fit(self, y_cal: Union[np.ndarray, pd.Series], probs_cal: Union[np.ndarray, pd.Series], alphas: Optional[List[float]] = None) -> "ConformalClassificationEngine":
        """Calibra los cuantiles conformes sobre una partición de holdout independiente D_cal.
        
        Args:
            y_cal: Etiquetas reales binarias (0 o 1).
            probs_cal: Probabilidades predichas P(Y = 1 | x).
            alphas: Lista de niveles de significancia a calibrar (ej. [0.05, 0.10, 0.20]).
        """
        y_arr = np.asarray(y_cal, dtype=int)
        p_arr = np.asarray(probs_cal, dtype=float)
        n = len(y_arr)

        if n < 20:
            raise ValueError(f"D_cal requiere al menos 20 muestras para calibración válida (recibidas: {n}).")

        self.n_cal_samples_ = n
        self.calibration_scores_ = self.compute_nonconformity_scores(y_arr, p_arr)

        alpha_list = alphas if alphas is not None else [0.01, 0.05, 0.10, 0.15, 0.20]
        if self.default_alpha not in alpha_list:
            alpha_list.append(self.default_alpha)

        for alpha in alpha_list:
            # Corrección de muestra finita: p = ceil((n + 1) * (1 - alpha)) / n
            p_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
            q_val = float(np.quantile(self.calibration_scores_, p_level, method="higher"))
            self.calibrated_quantiles_[round(alpha, 3)] = q_val

        # Métricas de calibración con el default_alpha
        eval_dict = self.evaluate_coverage(y_arr, p_arr, alpha=self.default_alpha)
        self.empirical_coverage_ = eval_dict["empirical_coverage"]
        self.average_set_size_ = eval_dict["average_set_size"]
        self.is_fitted = True

        logger.info(
            "ConformalClassificationEngine calibrado con N=%d. Alpha=%.2f -> Quantile=%.4f (Cobertura empírica: %.2f%%, Tamaño medio: %.2f)",
            n,
            self.default_alpha,
            self.calibrated_quantiles_[round(self.default_alpha, 3)],
            self.empirical_coverage_ * 100.0,
            self.average_set_size_,
        )
        return self

    def get_quantile(self, alpha: float) -> float:
        """Obtiene el cuantil calibrado q_alpha."""
        rounded_alpha = round(alpha, 3)
        if rounded_alpha in self.calibrated_quantiles_:
            return self.calibrated_quantiles_[rounded_alpha]

        if not self.is_fitted or self.calibration_scores_ is None:
            # Fallback seguro heurístico si no está calibrado
            return 1.0 - alpha

        n = self.n_cal_samples_
        p_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        q_val = float(np.quantile(self.calibration_scores_, p_level, method="higher"))
        self.calibrated_quantiles_[rounded_alpha] = q_val
        return q_val

    def predict_set(self, prob: float, alpha: Optional[float] = None) -> Dict[str, Any]:
        """Calcula el conjunto conforme C(x) y la decisión de Human-in-the-Loop para una probabilidad.
        
        Args:
            prob: Probabilidad calibrada de Churn P(Y=1|x) en [0, 1].
            alpha: Nivel de significancia (default self.default_alpha).
            
        Returns:
            Dict con prediction_set, human_in_the_loop_required, routing, y metadatos.
        """
        a = alpha if alpha is not None else self.default_alpha
        q_alpha = self.get_quantile(a)
        confidence_level = round((1.0 - a) * 100.0, 1)

        p = float(np.clip(prob, 0.0, 1.0))

        # C(x) = {y: 1 - P(Y=y|x) <= q_alpha}
        # y=0 está incluido si p <= q_alpha
        # y=1 está incluido si 1 - p <= q_alpha  <=>  p >= 1 - q_alpha
        pred_set: List[int] = []
        if p <= q_alpha:
            pred_set.append(0)
        if p >= (1.0 - q_alpha):
            pred_set.append(1)

        set_size = len(pred_set)
        lower_threshold_churn = round(max(0.0, 1.0 - q_alpha), 4)
        upper_threshold_stay = round(min(1.0, q_alpha), 4)

        if set_size == 1:
            label = pred_set[0]
            if label == 1:
                routing = "AUTOMATED_ACTION"
                is_uncertain = False
                hitl = False
                triage_reason = (
                    f"Certidumbre estadística de Fuga al {confidence_level}% de confianza "
                    f"(P={p:.3f} >= {lower_threshold_churn:.3f}). Ejecución automatizada de acción de retención."
                )
            else:
                routing = "ORGANIC_SAFE"
                is_uncertain = False
                hitl = False
                triage_reason = (
                    f"Certidumbre estadística de Fidelidad/Permanencia al {confidence_level}% de confianza "
                    f"(P={p:.3f} <= {upper_threshold_stay:.3f}). Monitoreo pasivo seguro sin coste comercial."
                )
        elif set_size == 2:
            routing = "HUMAN_IN_THE_LOOP"
            is_uncertain = True
            hitl = True
            triage_reason = (
                f"Incertidumbre Epistémica Crítica al {confidence_level}% de confianza: Tanto fuga como retención "
                f"son estadísticamente plausibles (P={p:.3f} en zona de solapamiento [{lower_threshold_churn:.3f}, {upper_threshold_stay:.3f}]). "
                f"Derivación obligatoria a Gestor Senior de Cuentas para auditoría cualitativa."
            )
        else:
            # Conjunto vacío: Outlier o anomalía extrema fuera de la distribución calibrada
            routing = "HUMAN_IN_THE_LOOP"
            is_uncertain = True
            hitl = True
            triage_reason = (
                f"Anomalía fuera de distribución detectada (Conjunto Conforme Vacío al {confidence_level}% de confianza). "
                f"La observación contradice la distribución de calibración. Requiere revisión técnica inmediata."
            )

        return {
            "prediction_set": pred_set,
            "set_size": set_size,
            "is_uncertain": is_uncertain,
            "human_in_the_loop_required": hitl,
            "triage_routing": routing,
            "triage_reason": triage_reason,
            "confidence_level_pct": confidence_level,
            "alpha": a,
            "conformal_quantile": round(q_alpha, 4),
            "lower_bound_churn": lower_threshold_churn,
            "upper_bound_stay": upper_threshold_stay,
        }

    def batch_predict_sets(self, probs: Union[np.ndarray, List[float]], alpha: Optional[float] = None) -> List[Dict[str, Any]]:
        """Aplica predicción conforme a una colección de probabilidades."""
        return [self.predict_set(p, alpha=alpha) for p in probs]

    def evaluate_coverage(self, y_true: np.ndarray, probs: np.ndarray, alpha: Optional[float] = None) -> Dict[str, float]:
        """Calcula la cobertura empírica y tamaño medio de conjunto en un dataset de evaluación."""
        a = alpha if alpha is not None else self.default_alpha
        results = self.batch_predict_sets(probs, alpha=a)
        
        covered = 0
        set_sizes = []
        hitl_count = 0

        for y, res in zip(y_true, results):
            if int(y) in res["prediction_set"]:
                covered += 1
            set_sizes.append(res["set_size"])
            if res["human_in_the_loop_required"]:
                hitl_count += 1

        n = max(1, len(y_true))
        return {
            "target_coverage": round((1.0 - a), 3),
            "empirical_coverage": round(covered / n, 4),
            "average_set_size": round(float(np.mean(set_sizes)), 3),
            "singleton_set_pct": round(float(np.mean([1 for s in set_sizes if s == 1])) * 100.0, 1),
            "uncertain_set_pct": round((hitl_count / n) * 100.0, 1),
        }

    def save(self, filepath: Optional[Path] = None) -> Path:
        """Serializa el motor calibrado a disco."""
        path = filepath or (settings.MODELS_DIR / "conformal_engine.joblib")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("ConformalClassificationEngine serializado en: %s", path)
        return path

    @classmethod
    def load(cls, filepath: Optional[Path] = None) -> "ConformalClassificationEngine":
        """Carga el motor serializado desde disco."""
        path = filepath or (settings.MODELS_DIR / "conformal_engine.joblib")
        if not path.exists():
            logger.warning("No se encontró conformal_engine.joblib en %s. Creando instancia default.", path)
            return cls()
        engine = joblib.load(path)
        logger.info("ConformalClassificationEngine cargado exitosamente desde: %s", path)
        return engine
