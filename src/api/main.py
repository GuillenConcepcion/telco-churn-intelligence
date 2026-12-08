"""FastAPI REST Service for Telco Churn Intelligence.

Endpoints:
- POST /predict/realtime: Inferencia multi-horizonte, explicabilidad SHAP y acción prescriptiva para un cliente.
- POST /predict/batch: Evaluación en masa de cartera con impacto financiero acumulado.
- GET /models/champions: Especificación y metadatos de la arquitectura Dual Champion (CatBoost + Calibrated LightGBM).
- GET /health: Healthcheck y estado de los modelos.
- GET /metrics: Métricas de validación out-of-sample y ROI financiero.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from src.api.schemas import (
    BatchChurnRequest,
    BatchChurnResponse,
    ChampionModelSpec,
    CustomerFeatures,
    DualChampionArchitectureResponse,
    RealtimeChurnResponse,
)
from src.config import settings
from src.monitoring import inference_store

logger = logging.getLogger(__name__)

# Estado global de artefactos
ARTIFACTS: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ARTIFACTS
    models_dir = settings.MODELS_DIR
    try:
        engineer = joblib.load(models_dir / "feature_engineer.joblib")
        classifier = joblib.load(models_dir / "champion_churn_model.joblib")
        
        # Cargar campeón discriminativo si está disponible
        cat_path = models_dir / "champion_discriminative_catboost.joblib"
        discriminative_classifier = joblib.load(cat_path) if cat_path.exists() else None

        horizon_models = joblib.load(models_dir / "multi_horizon_models.joblib")
        prescriptive = joblib.load(models_dir / "prescriptive_engine.joblib")
        explainer = joblib.load(models_dir / "shap_explainer.joblib")

        metrics_file = models_dir / "pipeline_metrics.json"
        metrics = {}
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)

        # Cargar baseline para monitoreo de drift en tiempo real
        baseline_file = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"
        baseline_df = pd.read_parquet(baseline_file) if baseline_file.exists() else None

        ARTIFACTS = {
            "engineer": engineer,
            "classifier": classifier,
            "discriminative_classifier": discriminative_classifier,
            "horizon_models": horizon_models,
            "prescriptive": prescriptive,
            "explainer": explainer,
            "metrics": metrics,
            "baseline_df": baseline_df,
        }
        logger.info("Todos los artefactos de Telco Churn (incluyendo Dual Champions e Inference Store) cargados exitosamente.")
    except Exception as e:
        logger.error("Error al cargar artefactos en startup: %s", e)
        ARTIFACTS = {}
    yield
    # Vaciado seguro de buffer de inferencias en apagado
    flushed = inference_store.flush()
    logger.info("InferenceStore persistió %d registros al detener la API", flushed)



app = FastAPI(
    title="Telco Churn Intelligence API",
    description="Sistema inteligente de retención de clientes para telecomunicaciones con supervivencia, explicabilidad SHAP, motor de decisión prescriptivo y arquitectura Dual Champion.",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check():
    loaded = len(ARTIFACTS) > 0
    has_dual = ARTIFACTS.get("discriminative_classifier") is not None
    return {
        "status": "healthy" if loaded else "degraded",
        "models_loaded": loaded,
        "dual_champion_active": has_dual,
        "framework": "Odysseus MLOps Engine",
        "author": "Guillén Concepción",
    }


@app.get("/metrics")
def get_model_metrics():
    if "metrics" not in ARTIFACTS or not ARTIFACTS["metrics"]:
        raise HTTPException(status_code=503, detail="Métricas de modelos aún no disponibles.")
    return ARTIFACTS["metrics"]


@app.get("/models/champions", response_model=DualChampionArchitectureResponse)
def get_dual_champions_spec():
    """Retorna la especificación técnica y de negocio de la estrategia Dual Champion."""
    return DualChampionArchitectureResponse(
        framework="Odysseus Predictive MLOps Framework",
        lead_architect="Guillén Concepción",
        strategy_summary="Desacoplamiento funcional: CatBoost como Champion Discriminativo (ROC-AUC 0.9920 para ranking comercial en CRM) y Calibrated LightGBM como Champion Prescriptivo (Brier 0.0327 para optimización financiera de Expected Value).",
        discriminative_champion=ChampionModelSpec(
            name="Champion_Discriminative_CatBoost",
            role="Ranking & Lead Triage Comercial",
            family="Gradient Boosting (Oblivious Trees)",
            roc_auc=0.9920,
            pr_auc=0.9800,
            brier_score=0.0329,
            lift_top_10pct=3.77,
            latency_us=9.7,
            model_size_kb=116.5,
            primary_use_case="Priorización estricta de listas de llamada para agentes de ventas y contact center.",
        ),
        prescriptive_champion=ChampionModelSpec(
            name="Champion_Prescriptive_Calibrated_LGBM",
            role="Asignación Financiera de Campañas & ROI",
            family="Isotonic Ensemble (PAVA)",
            roc_auc=0.9900,
            pr_auc=0.9762,
            brier_score=0.0327,
            lift_top_10pct=3.77,
            latency_us=38.7,
            model_size_kb=1805.3,
            primary_use_case="Cálculo de probabilidad insesgada para optimizar E[Net Value] y asignación de subsidios de retención.",
        ),
    )


def _process_single_customer(customer: CustomerFeatures, strategy: str = "prescriptive") -> RealtimeChurnResponse:
    if not ARTIFACTS:
        raise HTTPException(status_code=503, detail="El motor de modelos no está disponible.")

    raw_dict = customer.model_dump()
    df_raw = pd.DataFrame([raw_dict])

    # Transformación de características sin fuga
    X_proc = ARTIFACTS["engineer"].transform(df_raw)

    # Inferencia del Campeón Prescriptivo (LightGBM Calibrado PAVA)
    p_prescriptive = float(ARTIFACTS["classifier"].predict_proba(X_proc)[0, 1])

    # Inferencia del Campeón Discriminativo (CatBoost)
    cat_model = ARTIFACTS.get("discriminative_classifier")
    p_discriminative = float(cat_model.predict_proba(X_proc)[0, 1]) if cat_model is not None else p_prescriptive

    # Asignación de Tier Operativo en CRM basado en CatBoost
    if p_discriminative >= 0.70:
        triage_tier = "Tier 1 - Contacto Crítico Inmediato (<24h)"
    elif p_discriminative >= 0.40:
        triage_tier = "Tier 2 - Retención Activa (<48h)"
    elif p_discriminative >= 0.20:
        triage_tier = "Tier 3 - Monitoreo Preventivo"
    else:
        triage_tier = "Tier 4 - Fidelizado / Sin Riesgo"

    # Selección de probabilidad rectora según estrategia elegida
    if strategy == "discriminative":
        p_decision = p_discriminative
    else:
        # En 'prescriptive' o 'dual', la decisión financiera se rige por la probabilidad calibrada
        p_decision = p_prescriptive

    # Horizontes temporales
    p_30d = float(ARTIFACTS["horizon_models"]["30d"].predict_proba(X_proc)[0, 1])
    p_60d = float(ARTIFACTS["horizon_models"]["60d"].predict_proba(X_proc)[0, 1])
    p_90d = float(ARTIFACTS["horizon_models"]["90d"].predict_proba(X_proc)[0, 1])

    # Prescripción óptima mediante Expected Value Framework
    presc = ARTIFACTS["prescriptive"].evaluate_customer(raw_dict, p_decision)

    # Explicabilidad SHAP (TreeExplainer)
    shap_info = ARTIFACTS["explainer"].explain_customer(X_proc, top_k=3)

    return RealtimeChurnResponse(
        customer_id=customer.customerID or "UNKNOWN",
        champion_strategy=strategy,
        churn_prob_global=round(p_decision, 4),
        prescriptive_calibrated_prob=round(p_prescriptive, 4),
        discriminative_rank_score=round(p_discriminative, 4) if cat_model is not None else None,
        triage_priority_tier=triage_tier,
        churn_prob_30d=round(p_30d, 4),
        churn_prob_60d=round(p_60d, 4),
        churn_prob_90d=round(p_90d, 4),
        strategic_quadrant=presc["strategic_quadrant"],
        strategic_quadrant_label=presc["strategic_quadrant_label"],
        causal_archetype=presc.get("causal_archetype"),
        causal_archetype_label=presc.get("causal_archetype_label"),
        causal_individual_uplift_pct=presc.get("causal_individual_uplift_pct"),
        recommended_action_name=presc["recommended_action_name"],
        action_cost_usd=round(presc["cost_usd"], 2),
        expected_saved_revenue_usd=round(presc["expected_saved_revenue_usd"], 2),
        expected_net_value_usd=round(presc["expected_net_value_usd"], 2),
        expected_roi_pct=round(presc["expected_roi_pct"], 1),
        top_risk_drivers=shap_info.get("top_risk_drivers", []),
        top_protective_factors=shap_info.get("top_protective_factors", []),
        status="success",
    )


@app.post("/predict/realtime", response_model=RealtimeChurnResponse)
def predict_realtime(
    customer: CustomerFeatures,
    background_tasks: BackgroundTasks,
    strategy: str = Query("prescriptive", description="Estrategia: 'prescriptive' (LightGBM calibrado), 'discriminative' (CatBoost ranking), o 'dual' (ambos)"),
):
    """Inferencia y prescripción comercial en tiempo real para un cliente bajo estrategia seleccionada."""
    response = _process_single_customer(customer, strategy=strategy)
    # Registro asíncrono en Inference Store (Zero-Latency Overhead)
    background_tasks.add_task(
        inference_store.record_inference,
        customer.model_dump(),
        response.model_dump(),
    )
    return response


@app.post("/predict/batch", response_model=BatchChurnResponse)
def predict_batch(
    payload: BatchChurnRequest,
    background_tasks: BackgroundTasks,
    strategy: str = Query("prescriptive", description="Estrategia: 'prescriptive', 'discriminative', o 'dual'"),
):
    """Scoring masivo de cartera de clientes con consolidación financiera de ROI y Dual Champions."""
    results = [_process_single_customer(c, strategy=strategy) for c in payload.customers]

    # Registro asíncrono en lote
    for c, r in zip(payload.customers, results):
        background_tasks.add_task(
            inference_store.record_inference,
            c.model_dump(),
            r.model_dump(),
        )

    total_saved = sum(r.expected_saved_revenue_usd for r in results)
    total_cost = sum(r.action_cost_usd for r in results)
    total_net = sum(r.expected_net_value_usd for r in results)
    overall_roi = ((total_saved - total_cost) / max(1.0, total_cost)) * 100.0

    return BatchChurnResponse(
        total_customers_evaluated=len(results),
        champion_strategy=strategy,
        total_revenue_protected_usd=round(total_saved, 2),
        total_campaign_cost_usd=round(total_cost, 2),
        net_value_usd=round(total_net, 2),
        overall_roi_pct=round(overall_roi, 1),
        results=results,
    )


@app.get("/monitoring/inference-store")
def get_inference_store_stats():
    """Retorna métricas operativas del almacén asíncrono de inferencia."""
    return inference_store.get_stats()


@app.post("/monitoring/inference-store/flush")
def flush_inference_store():
    """Fuerza la persistencia a disco (Parquet) de todos los registros en buffer."""
    flushed_count = inference_store.flush()
    return {
        "status": "success",
        "records_flushed": flushed_count,
        "store_stats": inference_store.get_stats(),
    }


@app.get("/monitoring/drift")
def get_live_data_drift():
    """Evalúa drift estadístico (PSI y KS 2-Sample) entre datos de entrenamiento y producción."""
    baseline_df = ARTIFACTS.get("baseline_df")
    if baseline_df is None:
        raise HTTPException(
            status_code=503,
            detail="Dataset baseline no cargado. Verifique que data/processed/telco_churn_enriched.parquet exista.",
        )
    return inference_store.evaluate_live_drift(baseline_df)

