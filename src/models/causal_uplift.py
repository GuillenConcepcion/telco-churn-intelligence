"""Causal Uplift Modeling (T-Learner and X-Learner) for Telco Churn Intelligence.

Implementa inferencia causal para estimar el Efecto Heterogéneo de Tratamiento (CATE / ITE):
tau(x) = E[Y(0) - Y(1) | X = x]

Donde:
- Y(0): Probabilidad de cancelación sin incentivo (Grupo de Control)
- Y(1): Probabilidad de cancelación con incentivo comercial (Grupo Tratado)
- tau(x) > 0: Reducción efectiva en la probabilidad de Churn atribuible a la acción

Segmenta a los clientes en los 4 arquetipos causales canónicos:
1. PERSUADABLES (Rescatables): tau(x) > +0.15 (Máximo ROI del incentivo)
2. SURE THINGS (Fieles Orgánicos): Permanecen de todos modos. Subsidio = Desperdicio de margen.
3. LOST CAUSES (Causas Perdidas): Cancelan de todos modos. Subsidio = Pérdida pura.
4. SLEEPING DOGS (Efecto Bumerán): tau(x) < -0.05. Contactarles provoca la baja.

Referencias:
- Künzel, S. R., et al. (2019). Metalearners for estimating heterogeneous treatment effects. PNAS.
- Gutierrez, P., & Gérardy, J. Y. (2017). Causal Inference and Uplift Modelling.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
from enum import Enum
import logging
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class CausalCustomerArchetype(str, Enum):
    """Taxonomía de respuesta causal del cliente ante una oferta de retención."""
    PERSUADABLE = "PERSUADABLE"          # Tratable / Rescatable (tau > +0.12)
    SURE_THING = "SURE_THING"            # Fiel Orgánico (Bajo riesgo en ambos estados)
    LOST_CAUSE = "LOST_CAUSE"            # Causa Perdida (Alto riesgo en ambos estados)
    SLEEPING_DOG = "SLEEPING_DOG"        # Efecto Bumerán (tau < -0.04)
    NEUTRAL = "NEUTRAL"                  # Sin efecto diferencial significativo


def classify_causal_archetype(
    p_control: float,
    p_treated: float,
    tau_threshold: float = 0.12,
    sleeping_dog_threshold: float = -0.04,
) -> Tuple[CausalCustomerArchetype, str]:
    """Clasifica el arquetipo causal del cliente a partir de sus probabilidades potenciales."""
    tau = p_control - p_treated

    if tau >= tau_threshold:
        return (
            CausalCustomerArchetype.PERSUADABLE,
            "Rescatable: El incentivo comercial previene activamente la baja (Alta sensibilidad positiva).",
        )
    elif tau <= sleeping_dog_threshold:
        return (
            CausalCustomerArchetype.SLEEPING_DOG,
            "Efecto Bumerán (Sleeping Dog): Contactar al cliente aumenta su propensión de fuga. PROHIBIDO contactar.",
        )
    elif p_control >= 0.65 and p_treated >= 0.60:
        return (
            CausalCustomerArchetype.LOST_CAUSE,
            "Causa Perdida: Cancelará independientemente de la oferta comercial. Evitar subsidio financiero.",
        )
    elif p_control <= 0.25 and p_treated <= 0.25:
        return (
            CausalCustomerArchetype.SURE_THING,
            "Fiel Orgánico: Cliente satisfecho con permanencia garantizada. No aplicar descuentos en cuota.",
        )
    else:
        return (
            CausalCustomerArchetype.NEUTRAL,
            "Respuesta Neutra: Efecto marginal del incentivo dentro del margen de ruido estadístico.",
        )


class TLearner(BaseEstimator):
    """Two-Model Learner para estimación de CATE / ITE.
    
    Ajusta dos modelos independientes:
    - mu_0(x): Modelo de churn sobre el grupo de control (W=0)
    - mu_1(x): Modelo de churn sobre el grupo tratado (W=1)
    tau(x) = mu_0(x) - mu_1(x)
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model_control = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            random_state=random_state,
            verbose=-1,
        )
        self.model_treated = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            random_state=random_state,
            verbose=-1,
        )
        self.fitted_ = False

    def fit(self, X: np.ndarray, y: np.ndarray, treatment: np.ndarray) -> "TLearner":
        """Entrena los modelos base en las subpoblaciones de tratamiento y control."""
        mask_t = (treatment == 1)
        mask_c = (treatment == 0)

        if np.sum(mask_t) < 10 or np.sum(mask_c) < 10:
            raise ValueError("Se requieren al menos 10 muestras en tratamiento y control para ajustar T-Learner.")

        self.model_treated.fit(X[mask_t], y[mask_t])
        self.model_control.fit(X[mask_c], y[mask_c])
        self.fitted_ = True
        logger.info(
            "TLearner ajustado con éxito (N_tratados=%d, N_control=%d)",
            np.sum(mask_t),
            np.sum(mask_c),
        )
        return self

    def predict_p_control(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("El estimador debe ser ajustado con fit() antes de inferir.")
        return self.model_control.predict_proba(X)[:, 1]

    def predict_p_treated(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("El estimador debe ser ajustado con fit() antes de inferir.")
        return self.model_treated.predict_proba(X)[:, 1]

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Estima el Individual Treatment Effect (Uplift en reducción de Churn)."""
        p_c = self.predict_p_control(X)
        p_t = self.predict_p_treated(X)
        return p_c - p_t


class XLearner(BaseEstimator):
    """X-Learner (Künzel et al. 2019) optimizado para desbalance severo de tratamientos.
    
    1. Etapa 1: Estima mu_0 y mu_1 como en T-Learner.
    2. Etapa 2: Imputa contrafactuales:
       D_1 = Y_1 - mu_0(X_1)
       D_0 = mu_1(X_0) - Y_0
    3. Etapa 3: Estima tau_1(x) y tau_0(x) sobre los efectos imputados.
    4. Etapa 4: Pondera con propensity score e(x):
       tau(x) = e(x)*tau_0(x) + (1 - e(x))*tau_1(x)
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.t_learner = TLearner(random_state=random_state)
        self.propensity_model = LogisticRegression(C=1.0, random_state=random_state, max_iter=500)
        self.tau_model_treated = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.05, num_leaves=15, random_state=random_state, verbose=-1
        )
        self.tau_model_control = lgb.LGBMRegressor(
            n_estimators=80, learning_rate=0.05, num_leaves=15, random_state=random_state, verbose=-1
        )
        self.fitted_ = False

    def fit(self, X: np.ndarray, y: np.ndarray, treatment: np.ndarray) -> "XLearner":
        # 1. Ajustar T-Learner de primera etapa y modelo de propensión
        self.t_learner.fit(X, y, treatment)
        self.propensity_model.fit(X, treatment)

        mask_t = (treatment == 1)
        mask_c = (treatment == 0)

        # 2. Imputar efectos contrafactuales
        # Para churn: D = Churn_contrafactual_sin_oferta - Churn_observado_con_oferta
        p_c_imputed = self.t_learner.model_control.predict_proba(X[mask_t])[:, 1]
        d_treated = p_c_imputed - y[mask_t]

        p_t_imputed = self.t_learner.model_treated.predict_proba(X[mask_c])[:, 1]
        d_control = y[mask_c] - p_t_imputed

        # 3. Ajustar regresores de segunda etapa
        self.tau_model_treated.fit(X[mask_t], d_treated)
        self.tau_model_control.fit(X[mask_c], d_control)

        self.fitted_ = True
        logger.info("XLearner ajustado con éxito con ponderación bayesiana de propensión.")
        return self

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("XLearner debe ajustarse con fit() antes de predecir.")

        e_x = self.propensity_model.predict_proba(X)[:, 1]
        tau_0 = self.tau_model_control.predict(X)
        tau_1 = self.tau_model_treated.predict(X)

        # Combinación ponderada por la propensión de tratamiento
        tau_final = e_x * tau_0 + (1.0 - e_x) * tau_1
        return tau_final

    def predict_potential_outcomes(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna (p_control, p_treated, tau_cate)."""
        p_c = self.t_learner.predict_p_control(X)
        p_t = self.t_learner.predict_p_treated(X)
        tau = self.predict_cate(X)
        return p_c, p_t, tau


def compute_auuc_score(y_true: np.ndarray, treatment: np.ndarray, uplift_scores: np.ndarray) -> float:
    """Calcula el Área bajo la Curva de Uplift Acumulada (AUUC) normalizada."""
    n = len(y_true)
    order = np.argsort(uplift_scores)[::-1]
    
    y_sorted = y_true[order]
    t_sorted = treatment[order]
    
    n_t = np.cumsum(t_sorted)
    n_c = np.cumsum(1 - t_sorted)
    
    y_t = np.cumsum(y_sorted * t_sorted)
    y_c = np.cumsum(y_sorted * (1 - t_sorted))
    
    with np.errstate(divide="ignore", invalid="ignore"):
        uplift_curve = np.where((n_t > 0) & (n_c > 0), (y_c / n_c) - (y_t / n_t), 0.0)
        
    trapz_func = getattr(np, "trapezoid", getattr(np, "trapz", None))
    auuc = float(trapz_func(uplift_curve, dx=1.0 / n))
    return max(0.0, auuc)

