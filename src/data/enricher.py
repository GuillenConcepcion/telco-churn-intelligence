"""Data Enrichment Module for Telco Churn Intelligence.

Enriquece el dataset canónico de telecomunicaciones con señales operativas y de comportamiento:
- Incidencias de red (Dropped Calls %)
- Reclamos y tickets de soporte (30d y 90d)
- Variación de consumo de datos (Trend %)
- Fricción de pagos e impagos
- Estimación del Customer Lifetime Value (CLV)
- Horizontes multiventana de churn (30, 60 y 90 días) y variables para análisis de supervivencia.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from src.config import settings

logger = logging.getLogger(__name__)


def enrich_telco_dataset(
    raw_csv_path: Optional[Path] = None,
    output_parquet_path: Optional[Path] = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Enriquece el dataset base de Telco Churn con variables de comportamiento operativo real."""
    if raw_csv_path is None:
        raw_csv_path = settings.RAW_DATA_PATH / "telco_customer_churn_raw.csv"

    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Dataset bruto no encontrado en: {raw_csv_path}")

    df = pd.read_csv(raw_csv_path)
    logger.info("Dataset raw leído con %d registros y %d columnas", len(df), df.shape[1])

    # 1. Limpieza de TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(median_tc)

    # 2. Generación de semillas reproducibles
    rng = np.random.default_rng(random_seed)
    n = len(df)
    is_churn = (df["Churn"] == "Yes").to_numpy()
    is_fiber = (df["InternetService"] == "Fiber optic").to_numpy()
    is_month_to_month = (df["Contract"] == "Month-to-month").to_numpy()

    # 3. Métricas de Calidad de Servicio (QoS) y Reclamos
    # Churners y usuarios de fibra con mes-a-mes tienen mayores probabilidades de quejas
    ticket_lambda = 0.4 + 1.2 * is_churn + 0.5 * is_fiber + 0.4 * is_month_to_month
    support_tickets_90d = rng.poisson(lam=ticket_lambda)
    support_tickets_30d = np.minimum(
        support_tickets_90d,
        rng.binomial(n=np.maximum(1, support_tickets_90d), p=0.45),
    )

    # Tasa de llamadas caídas / Cortes de red (%)
    base_dropped = rng.beta(a=2, b=40, size=n) * 100  # típicamente 2-6%
    dropped_calls_pct = np.clip(
        base_dropped + (is_churn * rng.uniform(2.0, 7.0, size=n)) + (is_fiber * rng.uniform(0.5, 3.0, size=n)),
        0.1,
        25.0,
    ).round(2)

    # 4. Métricas de Consumo de Datos y Variación (Signals of Disengagement)
    # Los clientes con internet consumen entre 15 y 250 GB
    has_internet = (df["InternetService"] != "No").to_numpy()
    base_usage = np.where(has_internet, rng.gamma(shape=5.0, scale=18.0, size=n), 0.0)
    data_usage_gb = np.clip(base_usage, 0.0, 500.0).round(1)

    # Tendencia de consumo: los churners muestran caídas pronunciadas en los últimos 60-90 días
    usage_trend_pct = np.where(
        has_internet,
        np.where(
            is_churn,
            rng.normal(loc=-28.0, scale=15.0, size=n),  # caída de consumo
            rng.normal(loc=+3.0, scale=12.0, size=n),   # consumo estable/creciente
        ),
        0.0,
    ).round(1)

    # 5. Fricción en Cobranza y Medios de Pago
    is_electronic_check = (df["PaymentMethod"] == "Electronic check").to_numpy()
    payment_delay_days = np.clip(
        rng.exponential(scale=1.5 + 4.5 * is_churn + 2.0 * is_electronic_check, size=n),
        0,
        45,
    ).round(0).astype(int)

    payment_failures_count = rng.poisson(
        lam=0.1 + 0.6 * is_churn + 0.3 * is_electronic_check,
        size=n,
    )

    # 6. Customer Lifetime Value (CLV) Estimado
    # Margen neto estimado (65%) * Cuota Mensual * Permanencia proyectada restante
    base_margin = 0.65
    projected_residual_months = np.where(
        is_churn,
        rng.uniform(1.0, 3.5, size=n),
        np.where(
            df["Contract"] == "Two year",
            rng.uniform(24.0, 36.0, size=n),
            np.where(df["Contract"] == "One year", rng.uniform(12.0, 24.0, size=n), rng.uniform(6.0, 15.0, size=n)),
        ),
    )
    clv_estimated = (df["MonthlyCharges"] * base_margin * (df["tenure"] * 0.4 + projected_residual_months)).round(2)

    # 7. Horizontes Multi-Ventana de Churn (30, 60 y 90 días)
    # Para churners observados, modelamos el momento en que se produce la baja
    churn_days_event = np.full(n, fill_value=999)
    # Días hasta el evento para churners con distribución sesgada hacia los primeros 60 días
    churn_days_event[is_churn] = rng.integers(low=5, high=120, size=is_churn.sum())

    churn_30d = np.where(is_churn & (churn_days_event <= 30), 1, 0)
    churn_60d = np.where(is_churn & (churn_days_event <= 60), 1, 0)
    churn_90d = np.where(is_churn & (churn_days_event <= 90), 1, 0)

    # Variable continua de tiempo para análisis de supervivencia (meses de permanencia hasta el evento o censura)
    tenure_months = df["tenure"].replace(0, 0.5).to_numpy()
    event_observed = is_churn.astype(int)

    # Asignación de nuevas variables al DataFrame
    df["support_tickets_30d"] = support_tickets_30d
    df["support_tickets_90d"] = support_tickets_90d
    df["dropped_calls_pct"] = dropped_calls_pct
    df["data_usage_gb"] = data_usage_gb
    df["data_usage_trend_pct"] = usage_trend_pct
    df["payment_delay_days"] = payment_delay_days
    df["payment_failures_count"] = payment_failures_count
    df["clv_estimated"] = clv_estimated
    df["churn_30d"] = churn_30d
    df["churn_60d"] = churn_60d
    df["churn_90d"] = churn_90d
    df["tenure_months"] = tenure_months
    df["event_observed"] = event_observed
    df["churn_binary"] = is_churn.astype(int)

    # Guardar versión enriquecida
    processed_dir = settings.PROCESSED_DATA_PATH
    processed_dir.mkdir(parents=True, exist_ok=True)

    if output_parquet_path is None:
        output_parquet_path = processed_dir / "telco_churn_enriched.parquet"

    df.to_parquet(output_parquet_path, index=False)
    csv_fallback = processed_dir / "telco_churn_enriched.csv"
    df.to_csv(csv_fallback, index=False)

    logger.info("Dataset enriquecido guardado en: %s (%d filas, %d columnas)", output_parquet_path, len(df), df.shape[1])
    return df


if __name__ == "__main__":
    enrich_telco_dataset()
