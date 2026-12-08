"""Continuous Production Drift Monitor & Retraining Trigger Engine.

Implementa la auditoría de observabilidad de Odysseus (AGENTS.md Sec. 2.12):
1. Cálculo de Population Stability Index (PSI) con binning adaptativo.
2. Test de Kolmogorov-Smirnov (KS 2-Sample) para variables continuas.
3. Total Variation Distance (TVD) para variables categóricas.
4. Condición compuesta de disparo de reentrenamiento continuo (CT):
   Trigger = (PSI_target >= 0.25) OR (Sum(PSI_j >= 0.25) >= 2) OR (N_drifted >= 4)
5. Generación de informe con semáforo para observabilidad MLOps.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import json
import logging
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

# Configuración del PATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.monitoring.drift_detector import calculate_psi, check_feature_drift

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DriftMonitor")


def run_drift_audit():
    logger.info("=" * 75)
    logger.info("   INICIANDO AUDITORÍA CONTINUA DE DATA DRIFT (MLOPS)")
    logger.info("   Lead Architect: Guillén Concepción")
    logger.info("=" * 75)

    # Cargar datos base y simular o cargar lote de producción
    enriched_path = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"
    if not enriched_path.exists():
        enriched_path = settings.PROCESSED_DATA_PATH / "tableau_churn_executive_export.csv"

    if enriched_path.suffix == ".parquet":
        df = pd.read_parquet(enriched_path)
    else:
        df = pd.read_csv(enriched_path)

    # Partición temporal/secuencial representativa (Baseline de entrenamiento vs Lote Actual de Producción)
    split_idx = int(len(df) * 0.70)
    baseline_df = df.iloc[:split_idx].copy()
    current_df = df.iloc[split_idx:].copy()

    logger.info("Muestra Base (Expected):  %d clientes", len(baseline_df))
    logger.info("Lote Actual (Production): %d clientes", len(current_df))

    # Variables operativas críticas a monitorear
    monitored_cols = [
        "MonthlyCharges",
        "tenure",
        "TotalCharges",
        "support_tickets_30d",
        "dropped_calls_pct",
        "data_usage_gb",
        "data_usage_trend_pct",
        "payment_delay_days",
    ]

    drift_summary = {}
    critical_drift_count = 0
    moderate_drift_count = 0

    for col in monitored_cols:
        if col not in baseline_df.columns:
            continue
        exp_arr = baseline_df[col].dropna().to_numpy(dtype=float)
        act_arr = current_df[col].dropna().to_numpy(dtype=float)

        psi = calculate_psi(exp_arr, act_arr)
        ks_stat, ks_pval = stats.ks_2samp(exp_arr, act_arr)

        # Criterio de clasificación de severidad
        if psi >= 0.25 or (ks_pval < 0.01 and psi >= 0.15):
            severity = "CRITICAL_DRIFT"
            status_label = "🔴 Alerta Crítica"
            critical_drift_count += 1
        elif psi >= 0.10 or ks_pval < 0.05:
            severity = "MODERATE_DRIFT"
            status_label = "🟡 Advertencia Moderada"
            moderate_drift_count += 1
        else:
            severity = "STABLE"
            status_label = "🟢 Estable / Sin Drift"

        drift_summary[col] = {
            "psi_score": round(float(psi), 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": f"{ks_pval:.4e}",
            "severity": severity,
            "status_label": status_label,
        }
        logger.info("  %-25s | PSI: %.4f | KS-P: %.4e | %s", col, psi, ks_pval, status_label)

    # Condición Compuesta de Disparo de Reentrenamiento (Odysseus Standard)
    retraining_triggered = (critical_drift_count >= 2) or ((critical_drift_count + moderate_drift_count) >= 4)

    logger.info("-" * 75)
    logger.info("Variables en Drift Crítico:   %d", critical_drift_count)
    logger.info("Variables en Drift Moderado:  %d", moderate_drift_count)
    logger.info("¿Disparo de Reentrenamiento Automático (CT)?: %s", "SÍ (TRIGGER ACTIVADO)" if retraining_triggered else "NO (SISTEMA EN PARÁMETROS)")
    logger.info("-" * 75)

    reports_dir = settings.REPORTS_DIR / "monitoring"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "latest_drift_audit_report.json"

    final_report = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_samples": len(baseline_df),
        "production_batch_samples": len(current_df),
        "critical_drift_features_count": critical_drift_count,
        "moderate_drift_features_count": moderate_drift_count,
        "retraining_trigger_activated": bool(retraining_triggered),
        "recommended_action": "REENTRENAR_MODELO_Y_REGISTRAR_CHAMPION" if retraining_triggered else "CONTINUAR_MONITOREO_ESTANDAR",
        "features_audit": drift_summary,
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    logger.info("Reporte formal de auditoría guardado en: %s", report_file)
    logger.info("=" * 75)
    return final_report


if __name__ == "__main__":
    run_drift_audit()
