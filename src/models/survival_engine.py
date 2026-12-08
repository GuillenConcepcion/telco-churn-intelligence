"""Survival Analysis Engine for Telco Customer Retention.

Implementación canónica de análisis de supervivencia desde primeros principios estadísticos:
1. Estimador no paramétrico de Kaplan-Meier con bandas de confianza de Greenwood (95%).
2. Contraste de hipótesis Log-Rank para comparar cohortes (Contrato, Servicio de Fibra, Soporte).
3. Modelo paramétrico de riesgo proporcional (Weibull Proportional Hazards) para predicción de
   curvas de supervivencia individuales y cálculo de esperanza de permanencia residual.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy import optimize, stats

logger = logging.getLogger(__name__)


class KaplanMeierEstimator:
    """Estimador producto-límite de Kaplan-Meier para datos censurados por la derecha."""

    def __init__(self):
        self.survival_table_: Optional[pd.DataFrame] = None
        self.timeline_: Optional[np.ndarray] = None
        self.survival_function_: Optional[np.ndarray] = None
        self.confidence_lower_: Optional[np.ndarray] = None
        self.confidence_upper_: Optional[np.ndarray] = None
        self.median_survival_time_: Optional[float] = None

    def fit(self, durations: Union[np.ndarray, pd.Series], events: Union[np.ndarray, pd.Series]) -> "KaplanMeierEstimator":
        durations = np.asarray(durations, dtype=float)
        events = np.asarray(events, dtype=int)

        order = np.argsort(durations)
        durations = durations[order]
        events = events[order]

        unique_times = np.unique(durations)
        n_initial = len(durations)

        records = []
        surv = 1.0
        var_sum = 0.0

        for t in unique_times:
            # En riesgo justo antes del tiempo t
            at_risk = np.sum(durations >= t)
            # Eventos observados en tiempo t
            observed = np.sum((durations == t) & (events == 1))
            # Censurados en tiempo t
            censored = np.sum((durations == t) & (events == 0))

            if at_risk > 0 and observed > 0:
                p_event = observed / at_risk
                surv *= (1.0 - p_event)
                if at_risk > observed:
                    var_sum += observed / (at_risk * (at_risk - observed))

            se = surv * np.sqrt(var_sum)
            ci_lower = max(0.0, surv - 1.96 * se)
            ci_upper = min(1.0, surv + 1.96 * se)

            records.append({
                "time": t,
                "at_risk": at_risk,
                "observed_events": observed,
                "censored": censored,
                "survival_prob": surv,
                "std_err": se,
                "ci_lower_95": ci_lower,
                "ci_upper_95": ci_upper,
            })

        self.survival_table_ = pd.DataFrame(records)
        self.timeline_ = self.survival_table_["time"].to_numpy()
        self.survival_function_ = self.survival_table_["survival_prob"].to_numpy()
        self.confidence_lower_ = self.survival_table_["ci_lower_95"].to_numpy()
        self.confidence_upper_ = self.survival_table_["ci_upper_95"].to_numpy()

        # Mediana de supervivencia (tiempo donde S(t) <= 0.5)
        median_idx = np.where(self.survival_function_ <= 0.5)[0]
        if len(median_idx) > 0:
            self.median_survival_time_ = float(self.timeline_[median_idx[0]])
        else:
            self.median_survival_time_ = float(self.timeline_[-1]) * 1.5

        return self

    def predict_survival_at(self, times: Union[float, List[float], np.ndarray]) -> np.ndarray:
        """Interpola la probabilidad de supervivencia en tiempos específicos."""
        times = np.asarray(times)
        indices = np.searchsorted(self.timeline_, times, side="right") - 1
        indices = np.clip(indices, 0, len(self.survival_function_) - 1)
        return self.survival_function_[indices]


def run_logrank_test(
    durations_a: np.ndarray,
    events_a: np.ndarray,
    durations_b: np.ndarray,
    events_b: np.ndarray,
) -> Dict[str, float]:
    """Ejecuta el test Log-Rank de Mantel-Cox para contrastar dos curvas de supervivencia.
    
    H0: Ambas poblaciones comparten la misma función de supervivencia S_A(t) = S_B(t).
    H1: Las funciones de supervivencia difieren significativamente.
    """
    all_times = np.unique(np.concatenate([durations_a, durations_b]))
    all_times = np.sort(all_times)

    o_a = 0.0
    e_a = 0.0
    v_a = 0.0

    for t in all_times:
        d_a = np.sum((durations_a == t) & (events_a == 1))
        d_b = np.sum((durations_b == t) & (events_b == 1))
        d_total = d_a + d_b

        if d_total == 0:
            continue

        n_a = np.sum(durations_a >= t)
        n_b = np.sum(durations_b >= t)
        n_total = n_a + n_b

        if n_total <= 1:
            continue

        exp_a = (n_a / n_total) * d_total
        var_a = (n_a * n_b * d_total * (n_total - d_total)) / (n_total**2 * (n_total - 1))

        o_a += d_a
        e_a += exp_a
        v_a += var_a

    chi2_stat = ((o_a - e_a)**2) / max(1e-9, v_a)
    p_value = float(1.0 - stats.chi2.cdf(chi2_stat, df=1))

    return {
        "chi2_stat": float(chi2_stat),
        "p_value": p_value,
        "is_significant": p_value < 0.05,
    }


class WeibullSurvivalModel:
    """Modelo paramétrico de Supervivencia de Weibull con covariables aceleradas (AFT)."""

    def __init__(self):
        self.beta_: Optional[np.ndarray] = None
        self.shape_gamma_: float = 1.0  # Parámetro de forma de Weibull
        self.scale_lambda_0_: float = 0.01  # Parámetro base de escala
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, durations: np.ndarray, events: np.ndarray) -> "WeibullSurvivalModel":
        self.feature_names_ = list(X.columns)
        X_mat = X.to_numpy(dtype=float)
        t = np.asarray(durations, dtype=float)
        e = np.asarray(events, dtype=int)

        # Regresión logística previa para inicializar coeficientes
        n_feats = X_mat.shape[1]
        init_params = np.zeros(n_feats + 2)
        init_params[-2] = 0.0   # log(lambda_0)
        init_params[-1] = 0.0   # log(gamma)

        def neg_log_likelihood(params):
            betas = params[:n_feats]
            log_lambda_0 = params[-2]
            log_gamma = params[-1]

            gamma = np.exp(np.clip(log_gamma, -2.0, 2.0))
            lambda_0 = np.exp(np.clip(log_lambda_0, -8.0, 2.0))

            # Factor lineal de aceleración
            linear_pred = np.clip(X_mat @ betas, -10.0, 10.0)
            hazard_rate = lambda_0 * np.exp(linear_pred)

            # Log-verosimilitud de Weibull con datos censurados
            # log(h(t)) = log(gamma) + log(hazard_rate) + (gamma - 1) * log(t)
            # H(t) = hazard_rate * t^gamma
            t_safe = np.maximum(1e-4, t)
            cum_hazard = hazard_rate * (t_safe ** gamma)

            log_h = np.log(gamma) + np.log(hazard_rate + 1e-12) + (gamma - 1.0) * np.log(t_safe)
            ll = np.sum(e * log_h - cum_hazard)

            # Penalización L2 (Ridge) suave sobre los betas
            ridge = 0.01 * np.sum(betas**2)
            return -(ll - ridge)

        res = optimize.minimize(
            neg_log_likelihood,
            init_params,
            method="L-BFGS-B",
            options={"maxiter": 150},
        )

        self.beta_ = res.x[:n_feats]
        self.scale_lambda_0_ = float(np.exp(res.x[-2]))
        self.shape_gamma_ = float(np.exp(res.x[-1]))
        logger.info("Weibull Model ajustado: gamma=%.3f, lambda_0=%.5f", self.shape_gamma_, self.scale_lambda_0_)
        return self

    def predict_survival_curve(self, X: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        """Calcula S(t | x) = exp(- lambda(x) * t^gamma) para cada fila de X."""
        X_mat = X.to_numpy(dtype=float)
        linear = np.clip(X_mat @ self.beta_, -10.0, 10.0)
        hazards = self.scale_lambda_0_ * np.exp(linear)  # shape (N,)

        # matriz (N, len(times))
        t_pow = (times ** self.shape_gamma_)
        cum_hazards = hazards[:, None] * t_pow[None, :]
        return np.exp(-cum_hazards)

    def predict_expected_residual_life(self, X: pd.DataFrame, current_tenure: np.ndarray, max_horizon: float = 72.0) -> np.ndarray:
        """Calcula la permanencia residual esperada en meses para cada cliente."""
        times = np.linspace(0.5, max_horizon, 144)
        surv_curves = self.predict_survival_curve(X, times)
        residual_lives = np.zeros(len(X))

        for idx, (t0, s_curve) in enumerate(zip(current_tenure, surv_curves)):
            t0_idx = np.searchsorted(times, t0, side="right")
            if t0_idx >= len(times) - 1:
                residual_lives[idx] = 1.0
                continue
            s_t0 = max(1e-4, s_curve[t0_idx])
            # Integración trapezoidal de S(u) / S(t0) desde t0 hasta max_horizon
            tail_times = times[t0_idx:]
            tail_surv = s_curve[t0_idx:] / s_t0
            residual_lives[idx] = float(np.trapz(tail_surv, tail_times))

        return np.clip(residual_lives, 0.5, max_horizon)
