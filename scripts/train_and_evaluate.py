"""End-to-End Training, Multi-Horizon Evaluation, and Serialization Pipeline.

Ejecuta el ciclo analítico integral de Odysseus:
1. Ingesta y enriquecimiento del dataset de Telecomunicaciones.
2. Partición estratificada Train/Test (80/20).
3. Ingeniería de variables sin fuga (Zero-Leakage).
4. Ajuste del motor de supervivencia (Kaplan-Meier, Log-Rank y Weibull).
5. Entrenamiento y calibración isotónica de modelos (Baseline Logístico + Campeón LightGBM/XGBoost).
6. Evaluación de métricas de negocio (ROC-AUC, PR-AUC, Brier Score, Lift@10%, Expected Value).
7. Explicabilidad SHAP (Global y Local).
8. Prescripción financiera y asignación de cuadrantes estratégicos.
9. Exportación analítica enriquecida para Tableau y persistencia de artefactos joblib.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import json
import logging
import os
import sys
from pathlib import Path

# Agregar directorio raíz del proyecto al PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.data.enricher import enrich_telco_dataset
from src.features.engineer import TelcoFeatureEngineer
from src.models.churn_classifier import MultiHorizonChurnClassifier
from src.models.explainer import ChurnExplainer
from src.models.prescriptive_engine import PrescriptiveDecisionEngine
from src.models.survival_engine import KaplanMeierEstimator, WeibullSurvivalModel, run_logrank_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TelcoChurnPipeline")


def run_pipeline():
    logger.info("=" * 75)
    logger.info("   INICIANDO PIPELINE ODYSSEUS: TELCO CHURN INTELLIGENCE")
    logger.info("   Lead Architect: Guillén Concepción")
    logger.info("=" * 75)

    # 1. Ingesta / Verificación de datos enriquecidos
    processed_path = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"
    if not processed_path.exists():
        logger.info("Dataset enriquecido no encontrado. Generando mediante enrich_telco_dataset()...")
        df = enrich_telco_dataset()
    else:
        logger.info("Cargando dataset enriquecido existente desde: %s", processed_path)
        df = pd.read_parquet(processed_path)

    # 2. Split Estratificado Train/Test
    logger.info("Generando split estratificado 80/20 sobre churn_binary...")
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=settings.RANDOM_STATE,
        stratify=df["churn_binary"],
    )
    logger.info("Train: %d registros, Test: %d registros", len(train_df), len(test_df))

    # 3. Feature Engineering
    logger.info("Ajustando TelcoFeatureEngineer sobre conjunto de entrenamiento...")
    engineer = TelcoFeatureEngineer()
    engineer.fit(train_df)

    X_train = engineer.transform(train_df)
    X_test = engineer.transform(test_df)
    logger.info("Matriz de características lista: %d variables procesadas", X_train.shape[1])

    # 4. Ajuste del Motor de Supervivencia
    logger.info("Ajustando análisis de supervivencia (Kaplan-Meier y Weibull)...")
    km = KaplanMeierEstimator()
    km.fit(train_df["tenure_months"], train_df["event_observed"])
    logger.info("Kaplan-Meier global completado. Mediana de permanencia estimada: %.1f meses", km.median_survival_time_)

    # Test Log-Rank entre contratos Month-to-month y contratos a plazo
    m2m = train_df[train_df["Contract"] == "Month-to-month"]
    long_term = train_df[train_df["Contract"] != "Month-to-month"]
    lr_res = run_logrank_test(
        m2m["tenure_months"].to_numpy(),
        m2m["event_observed"].to_numpy(),
        long_term["tenure_months"].to_numpy(),
        long_term["event_observed"].to_numpy(),
    )
    logger.info("Log-Rank Test (Contrato Mensual vs Plazo Fijo): Chi2=%.2f, p-value=%.4e (Significativo: %s)",
                lr_res["chi2_stat"], lr_res["p_value"], lr_res["is_significant"])

    weibull = WeibullSurvivalModel()
    # Para Weibull usamos las primeras 10 variables numéricas normalizadas
    num_sub = X_train.iloc[:, :10]
    weibull.fit(num_sub, train_df["tenure_months"].to_numpy(), train_df["event_observed"].to_numpy())

    # 5. Entrenamiento y Calibración del Clasificador Multi-Horizonte
    logger.info("Entrenando ensamble multi-horizonte (Baseline Logístico + Calibrated LightGBM/XGBoost)...")
    classifier = MultiHorizonChurnClassifier(random_state=settings.RANDOM_STATE)
    classifier.fit(
        X_train=X_train,
        y_train_global=train_df["churn_binary"],
        y_train_30d=train_df["churn_30d"],
        y_train_60d=train_df["churn_60d"],
        y_train_90d=train_df["churn_90d"],
    )

    # 6. Evaluación Rigurosa Out-of-Sample
    logger.info("Evaluando modelos sobre el conjunto de test...")
    eval_metrics = classifier.evaluate(
        X_test=X_test,
        y_test_global=test_df["churn_binary"],
        y_test_30d=test_df["churn_30d"],
        y_test_60d=test_df["churn_60d"],
        y_test_90d=test_df["churn_90d"],
    )

    # 7. Motor Prescriptivo de Decisión Financiera
    logger.info("Ejecutando motor prescriptivo y asignación de cuadrantes en test...")
    test_probs = classifier.predict_probabilities(X_test)
    median_clv = float(train_df["clv_estimated"].median())
    prescriptive_engine = PrescriptiveDecisionEngine(median_clv=median_clv)

    test_with_actions = prescriptive_engine.batch_evaluate(
        test_df.copy(),
        test_probs["global"],
    )

    # Resumen financiero en test
    total_saved = test_with_actions["expected_saved_revenue_usd"].sum()
    total_cost = test_with_actions["action_cost_usd"].sum()
    total_net = test_with_actions["expected_net_value_usd"].sum()
    overall_roi = ((total_saved - total_cost) / max(1.0, total_cost)) * 100.0

    logger.info("--- IMPACTO FINANCIERO ESTIMADO EN CONJUNTO DE PRUEBA (N=%d) ---", len(test_df))
    logger.info(f"Ingresos recurrentes protegidos esperados: ${total_saved:,.2f} USD")
    logger.info(f"Coste total de campañas de retención:      ${total_cost:,.2f} USD")
    logger.info(f"Valor Neto Esperado (Beneficio Puro):       ${total_net:,.2f} USD")
    logger.info("ROI Global Proyectado de Retención:         %.1f%%", overall_roi)

    # 8. Explicabilidad SHAP
    logger.info("Ajustando motor SHAP TreeExplainer...")
    explainer = ChurnExplainer(classifier.champion_model_, classifier.feature_names_)
    global_importance = explainer.get_global_importance(X_test.iloc[:200])

    # 9. Persistencia de Modelos y Artefactos
    logger.info("Guardando artefactos en el directorio models/...")
    models_dir = settings.MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(engineer, models_dir / "feature_engineer.joblib")
    classifier.save_artifacts(models_dir)
    joblib.dump(km, models_dir / "kaplan_meier_estimator.joblib")
    joblib.dump(weibull, models_dir / "weibull_survival_model.joblib")
    joblib.dump(prescriptive_engine, models_dir / "prescriptive_engine.joblib")
    joblib.dump(explainer, models_dir / "shap_explainer.joblib")

    # Guardar métricas en JSON
    metrics_export = {
        k: {
            "model_name": m.model_name,
            "target": m.target_name,
            "roc_auc": m.roc_auc,
            "pr_auc": m.pr_auc,
            "brier_score": m.brier_score,
            "lift_top_10pct": m.lift_top_10pct,
            "lift_top_20pct": m.lift_top_20pct,
            "accuracy": m.accuracy,
            "macro_f1": m.macro_f1,
        }
        for k, m in eval_metrics.items()
    }
    metrics_export["financial_summary"] = {
        "expected_saved_revenue_usd": round(total_saved, 2),
        "retention_cost_usd": round(total_cost, 2),
        "expected_net_value_usd": round(total_net, 2),
        "overall_roi_pct": round(overall_roi, 1),
    }

    with open(models_dir / "pipeline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2)

    # 10. Generar Exportación para Tableau / BI
    logger.info("Generando exportación completa para Tableau en data/processed/tableau_churn_executive_export.csv...")
    # Añadir probabilidades multi-horizonte al dataset de prueba
    test_with_actions["prob_churn_30d"] = test_probs["30d"]
    test_with_actions["prob_churn_60d"] = test_probs["60d"]
    test_with_actions["prob_churn_90d"] = test_probs["90d"]
    test_with_actions["prob_churn_global"] = test_probs["global"]
    test_with_actions["prob_churn_logistic"] = test_probs["baseline_logistic"]

    tableau_path = settings.PROCESSED_DATA_PATH / "tableau_churn_executive_export.csv"
    test_with_actions.to_csv(tableau_path, index=False)
    logger.info("Exportación ejecutiva lista para Tableau: %s (%d filas)", tableau_path, len(test_with_actions))

    logger.info("=" * 75)
    logger.info("   PIPELINE COMPLETADO CON ÉXITO")
    logger.info("=" * 75)
    return metrics_export


if __name__ == "__main__":
    run_pipeline()
