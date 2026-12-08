"""Data Contracts and Schema Validation Gate for Telco Churn Intelligence.

Implementa especificaciones formales y contratos de datos mediante Pandera:
- TelcoRawCustomerSchema: Validación estricta de tipos, dominios y rangos en datos crudos.
- TelcoEnrichedCustomerSchema: Validación de variables operacionales y de comportamiento sintéticas.
- TelcoInferencePayloadSchema: Validación de payloads entrantes para la API en tiempo real.
- Gatekeeper de calidad que detecta desviaciones de esquema antes del feature engineering.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# 1. Esquema Canónico de Datos Crudos (Telco Customer Churn)
# ---------------------------------------------------------
GENDER_VALUES = ["Male", "Female"]
YES_NO_VALUES = ["Yes", "No"]
MULTIPLE_LINES_VALUES = ["Yes", "No", "No phone service"]
INTERNET_SERVICE_VALUES = ["DSL", "Fiber optic", "No"]
INTERNET_ADDON_VALUES = ["Yes", "No", "No internet service"]
CONTRACT_VALUES = ["Month-to-month", "One year", "Two year"]
PAYMENT_METHOD_VALUES = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]

TelcoRawCustomerSchema = DataFrameSchema(
    columns={
        "customerID": Column(pa.String, required=False, nullable=True),
        "gender": Column(pa.String, Check.isin(GENDER_VALUES), required=True),
        "SeniorCitizen": Column(pa.Int, Check.isin([0, 1]), required=True),
        "Partner": Column(pa.String, Check.isin(YES_NO_VALUES), required=True),
        "Dependents": Column(pa.String, Check.isin(YES_NO_VALUES), required=True),
        "tenure": Column(pa.Float, Check.in_range(0.0, 120.0), required=True, coerce=True),
        "PhoneService": Column(pa.String, Check.isin(YES_NO_VALUES), required=True),
        "MultipleLines": Column(pa.String, Check.isin(MULTIPLE_LINES_VALUES), required=True),
        "InternetService": Column(pa.String, Check.isin(INTERNET_SERVICE_VALUES), required=True),
        "OnlineSecurity": Column(pa.String, Check.isin(INTERNET_ADDON_VALUES), required=True),
        "OnlineBackup": Column(pa.String, Check.isin(INTERNET_ADDON_VALUES), required=True),
        "DeviceProtection": Column(pa.String, Check.isin(INTERNET_ADDON_VALUES), required=True),
        "TechSupport": Column(pa.String, Check.isin(INTERNET_ADDON_VALUES), required=True),
        "StreamingTV": Column(pa.String, Check.isin(INTERNET_ADDON_VALUES), required=True),
        "StreamingMovies": Column(pa.String, Check.isin(INTERNET_ADDON_VALUES), required=True),
        "Contract": Column(pa.String, Check.isin(CONTRACT_VALUES), required=True),
        "PaperlessBilling": Column(pa.String, Check.isin(YES_NO_VALUES), required=True),
        "PaymentMethod": Column(pa.String, Check.isin(PAYMENT_METHOD_VALUES), required=True),
        "MonthlyCharges": Column(pa.Float, Check.in_range(5.0, 250.0), required=True, coerce=True),
        "TotalCharges": Column(pa.Float, Check.ge(0.0), required=False, nullable=True, coerce=True),
        "Churn": Column(pa.String, Check.isin(YES_NO_VALUES), required=False, nullable=True),
    },
    strict=False,
    name="TelcoRawCustomerSchema",
)


# ---------------------------------------------------------
# 2. Esquema Enriquecido (Features Sintéticas y Operacionales)
# ---------------------------------------------------------
TelcoEnrichedCustomerSchema = DataFrameSchema(
    columns={
        **TelcoRawCustomerSchema.columns,
        "support_tickets_30d": Column(pa.Float, Check.ge(0.0), required=True, coerce=True),
        "support_tickets_90d": Column(pa.Float, Check.ge(0.0), required=True, coerce=True),
        "dropped_calls_pct": Column(
            pa.Float, Check.in_range(0.0, 100.0), required=True, coerce=True
        ),
        "data_usage_gb": Column(pa.Float, Check.ge(0.0), required=True, coerce=True),
        "data_usage_trend_pct": Column(
            pa.Float, Check.ge(-100.0), required=True, coerce=True
        ),
        "payment_delay_days": Column(pa.Float, Check.ge(0.0), required=True, coerce=True),
        "payment_failures_count": Column(pa.Float, Check.ge(0.0), required=True, coerce=True),
    },
    strict=False,
    name="TelcoEnrichedCustomerSchema",
)


# ---------------------------------------------------------
# 3. Funciones de Validación & Data Quality Gate
# ---------------------------------------------------------
def validate_raw_telco_data(
    df: pd.DataFrame, lazy: bool = True
) -> Tuple[bool, Optional[pd.DataFrame]]:
    """Valida el DataFrame crudo contra el contrato de datos TelcoRawCustomerSchema.
    
    Normaliza 'TotalCharges' con strip para contemplar clientes nuevos con tenure=0 antes de validación.
    Retorna:
        Tuple[is_valid, validation_errors_df]: True y None si pasa; False y DataFrame con errores si falla.
    """
    df_to_val = df.copy()
    if "TotalCharges" in df_to_val.columns and df_to_val["TotalCharges"].dtype == object:
        df_to_val["TotalCharges"] = pd.to_numeric(
            df_to_val["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )
    try:
        TelcoRawCustomerSchema.validate(df_to_val, lazy=lazy)
        logger.info("Validación de contrato exitosa: %d registros conformes con TelcoRawCustomerSchema", len(df_to_val))
        return True, None
    except pa.errors.SchemaErrors as err:
        logger.warning("Fallo en contrato de datos crudos: %d discrepancias detectadas", len(err.failure_cases))
        return False, err.failure_cases
    except Exception as e:
        logger.error("Error inesperado en validación de contrato: %s", e)
        return False, pd.DataFrame([{"error": str(e)}])



def validate_enriched_telco_data(
    df: pd.DataFrame, lazy: bool = True
) -> Tuple[bool, Optional[pd.DataFrame]]:
    """Valida el DataFrame enriquecido contra el contrato TelcoEnrichedCustomerSchema."""
    try:
        TelcoEnrichedCustomerSchema.validate(df, lazy=lazy)
        logger.info(
            "Validación de contrato enriquecido exitosa: %d registros conformes", len(df)
        )
        return True, None
    except pa.errors.SchemaErrors as err:
        logger.warning("Fallo en contrato enriquecido: %d fallas detectadas", len(err.failure_cases))
        return False, err.failure_cases
    except Exception as e:
        logger.error("Error en validación enriquecida: %s", e)
        return False, pd.DataFrame([{"error": str(e)}])
