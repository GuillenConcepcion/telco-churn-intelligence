"""Zero-Leakage Feature Engineering Pipeline for Telco Churn Intelligence.

Implementa transformaciones estables ajustadas exclusivamente en split de entrenamiento:
- Ratios de interacción financiera y operacional (tickets per tenure, charges ratio, network risk score).
- One-Hot Encoding de variables categóricas contractuales y de servicio.
- Escalado robusto de variables numéricas.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, RobustScaler

logger = logging.getLogger(__name__)


CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "support_tickets_30d",
    "support_tickets_90d",
    "dropped_calls_pct",
    "data_usage_gb",
    "data_usage_trend_pct",
    "payment_delay_days",
    "payment_failures_count",
]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformador completo para preparación de características de Churn con Winsorización dinámica."""

    def __init__(
        self,
        winsorize: bool = True,
        winsorize_limits: Tuple[float, float] = (0.01, 0.99),
    ):
        self.winsorize = winsorize
        self.winsorize_limits = winsorize_limits
        self.scaler = RobustScaler()
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.feature_names_: List[str] = []
        self.lower_bounds_: Dict[str, float] = {}
        self.upper_bounds_: Dict[str, float] = {}
        self.fitted_: bool = False

    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcula ratios operativos sin fugar información entre registros."""
        df_feats = df.copy()

        # Ratio de cargos respecto al tiempo de permanencia
        tenure_safe = np.maximum(1.0, df_feats["tenure"].astype(float))
        df_feats["monthly_charges_per_tenure"] = df_feats["MonthlyCharges"] / tenure_safe

        # Frecuencia de tickets por mes de antigüedad
        df_feats["ticket_density_90d"] = df_feats["support_tickets_90d"] / tenure_safe

        # Score de riesgo técnico (combinación de quejas de red y llamadas caídas)
        df_feats["network_friction_score"] = (
            df_feats["dropped_calls_pct"] * 0.4 + df_feats["support_tickets_30d"] * 2.5
        )

        # Indicador de caída crítica en uso de datos
        df_feats["is_severe_data_drop"] = (df_feats["data_usage_trend_pct"] < -20.0).astype(int)

        # Indicador de riesgo en medio de pago
        is_elec = (df_feats["PaymentMethod"] == "Electronic check").astype(int)
        df_feats["payment_risk_index"] = is_elec * 1.5 + df_feats["payment_failures_count"] * 1.2

        return df_feats

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TelcoFeatureEngineer":
        X_eng = self._create_interaction_features(X)

        # Identificar columnas
        cat_cols = [c for c in CATEGORICAL_COLS if c in X_eng.columns]
        num_cols = [c for c in NUMERIC_COLS if c in X_eng.columns] + [
            "monthly_charges_per_tenure",
            "ticket_density_90d",
            "network_friction_score",
            "is_severe_data_drop",
            "payment_risk_index",
        ]

        self.num_cols_ = num_cols
        self.cat_cols_ = cat_cols

        # Winsorización dinámica aprendida en conjunto de entrenamiento (Outlier Robustness)
        if self.winsorize:
            self.lower_bounds_ = {}
            self.upper_bounds_ = {}
            for col in num_cols:
                series = X_eng[col].dropna()
                if len(series) > 0:
                    low = float(np.percentile(series, self.winsorize_limits[0] * 100))
                    high = float(np.percentile(series, self.winsorize_limits[1] * 100))
                    self.lower_bounds_[col] = low
                    self.upper_bounds_[col] = high
                    X_eng[col] = np.clip(X_eng[col], low, high)

        # Ajustar transformadores
        self.scaler.fit(X_eng[num_cols])
        self.ohe.fit(X_eng[cat_cols])

        # Construir nombres de características
        ohe_names = list(self.ohe.get_feature_names_out(cat_cols))
        self.feature_names_ = num_cols + ohe_names
        self.fitted_ = True
        logger.info(
            "FeatureEngineer ajustado con %d variables finales (Winsorización=%s)",
            len(self.feature_names_),
            self.winsorize,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("El FeatureEngineer debe ser ajustado con fit() antes de transform()")

        X_eng = self._create_interaction_features(X)

        # Aplicar límites de Winsorización aprendidos (sin fuga de datos)
        if getattr(self, "winsorize", False) and hasattr(self, "lower_bounds_"):
            for col in self.num_cols_:
                if col in self.lower_bounds_ and col in self.upper_bounds_:
                    X_eng[col] = np.clip(
                        X_eng[col],
                        self.lower_bounds_[col],
                        self.upper_bounds_[col],
                    )

        scaled_num = self.scaler.transform(X_eng[self.num_cols_])
        encoded_cat = self.ohe.transform(X_eng[self.cat_cols_])

        combined = np.hstack([scaled_num, encoded_cat])
        return pd.DataFrame(combined, columns=self.feature_names_, index=X.index)


# Alias de compatibilidad
BaseFeatureEngineer = TelcoFeatureEngineer
