"""SHAP Explainability Module for Telco Churn Intelligence.

Implementa explicabilidad local y global basada en valores de Shapley (SHAP):
- Atribución aditiva de riesgo: f(x) = phi_0 + sum(phi_i).
- Identificación de los 3 principales inductores de riesgo (Top Risk Drivers).
- Identificación de los principales factores protectores de fidelidad.
- Generación de datos para gráficos de cascada (Waterfall) en dashboards y API.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


class ChurnExplainer:
    """Motor de explicabilidad SHAP para interpretabilidad de alertas de retención."""

    def __init__(self, model: Any, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer: Optional[Any] = None

        # Si el modelo está calibrado, extraer el primer estimador base del ensemble
        unwrapped_model = model
        if hasattr(model, "calibrated_classifiers_") and len(model.calibrated_classifiers_) > 0:
            unwrapped_model = model.calibrated_classifiers_[0].estimator

        try:
            self.explainer = shap.TreeExplainer(unwrapped_model)
            logger.info("SHAP TreeExplainer inicializado correctamente.")
        except Exception as e:
            logger.warning("No se pudo inicializar TreeExplainer (%s). Usando LinearExplainer o genérico.", e)
            try:
                self.explainer = shap.Explainer(unwrapped_model)
            except Exception as e2:
                logger.error("Error final al instanciar explainer: %s", e2)

    def explain_customer(self, customer_features: pd.DataFrame, top_k: int = 5) -> Dict[str, Any]:
        """Calcula los factores explicativos para un cliente específico."""
        if self.explainer is None:
            return {"error": "Explainer no disponible"}

        # Asegurar formato DataFrame con columnas esperadas
        if isinstance(customer_features, pd.Series):
            customer_features = customer_features.to_frame().T

        shap_values = self.explainer(customer_features)
        
        # Manejo de dimensionalidad en shap_values
        if hasattr(shap_values, "values"):
            vals = shap_values.values[0]
            if vals.ndim == 2:  # caso multiclase (2 clases)
                vals = vals[:, 1]
            base_val = float(shap_values.base_values[0]) if np.isscalar(shap_values.base_values[0]) else float(shap_values.base_values[0][1])
        else:
            vals = np.asarray(shap_values)[0]
            base_val = 0.0

        feat_contributions = []
        for name, val in zip(self.feature_names, vals):
            feat_contributions.append({
                "feature": name,
                "shap_value": round(float(val), 4),
                "impact": "INCREASES_CHURN_RISK" if val > 0 else "DECREASES_CHURN_RISK",
            })

        # Ordenar por magnitud absoluta
        feat_contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        # Top factores que empujan al churn (positivos)
        risk_drivers = [f for f in feat_contributions if f["shap_value"] > 0][:top_k]
        # Top factores que protegen contra el churn (negativos)
        protective_factors = [f for f in feat_contributions if f["shap_value"] < 0][:top_k]

        return {
            "base_value": round(base_val, 4),
            "top_risk_drivers": risk_drivers,
            "top_protective_factors": protective_factors,
            "all_features_waterfall": feat_contributions[:12],
        }

    def get_global_importance(self, X_sample: pd.DataFrame, max_display: int = 15) -> pd.DataFrame:
        """Calcula la importancia global media (|SHAP|) sobre una muestra de validación."""
        shap_values = self.explainer(X_sample)
        vals = shap_values.values
        if vals.ndim == 3:
            vals = vals[:, :, 1]

        mean_abs_shap = np.mean(np.abs(vals), axis=0)
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values(by="mean_abs_shap", ascending=False)

        return df_imp.head(max_display).reset_index(drop=True)
