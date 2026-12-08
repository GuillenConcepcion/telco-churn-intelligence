"""Daily Retention Campaign Dispatcher & Prescriptive Decision Runner.

Genera el plan de acción operativo diario para los equipos de retención:
1. Segmentación en 4 cuadrantes estratégicos (Riesgo vs CLV).
2. Asignación de canal de contacto y scripts comerciales personalizados:
   - Canal Outbound VIP: Gestores Senior para clientes White-Glove.
   - Canal Digital: Disparador automático de SMS/Push para retención digital.
   - Canal Soporte Técnico: Despacho prioritario para incidencias de red.
3. Consolidación de ingresos protegidos y métricas de ROI para el C-Level.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
import os
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# Rutas del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.models.prescriptive_engine import PrescriptiveDecisionEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RetentionCampaignDispatcher")


def generate_daily_retention_plan():
    logger.info("=" * 75)
    logger.info("   INICIANDO DISPACHADOR DE CAMPAÑAS DE RETENCIÓN DIARIA")
    logger.info("   Lead Architect: Guillén Concepción")
    logger.info("=" * 75)

    # 1. Cargar dataset procesado más reciente
    data_path = settings.PROCESSED_DATA_PATH / "tableau_churn_executive_export.csv"
    if not data_path.exists():
        data_path = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"
        if not data_path.exists():
            raise FileNotFoundError(f"No se encontró dataset procesado en: {data_path}")
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)

    # 2. Cargar modelos y motores
    models_dir = settings.MODELS_DIR
    engineer = joblib.load(models_dir / "feature_engineer.joblib")
    classifier = joblib.load(models_dir / "champion_churn_model.joblib")
    horizon_models = joblib.load(models_dir / "multi_horizon_models.joblib")
    prescriptive = joblib.load(models_dir / "prescriptive_engine.joblib")
    explainer = joblib.load(models_dir / "shap_explainer.joblib")

    # Inferencia en caso de que falten probabilidades
    if "prob_churn_global" not in df.columns:
        X_feats = engineer.transform(df)
        df["prob_churn_global"] = classifier.predict_proba(X_feats)[:, 1]
        df["prob_churn_30d"] = horizon_models["30d"].predict_proba(X_feats)[:, 1]
        df["prob_churn_60d"] = horizon_models["60d"].predict_proba(X_feats)[:, 1]
        df["prob_churn_90d"] = horizon_models["90d"].predict_proba(X_feats)[:, 1]

    # 3. Filtrar clientes que requieren intervención comercial (Alto riesgo o fallo técnico)
    # Excluir cuadrante de monitoreo pasivo (sin acción)
    df_actionable = df[df["recommended_action"] != "Sin Intervención Comercial"].copy()
    df_actionable = df_actionable.sort_values(by="expected_net_value_usd", ascending=False)

    reports_dir = settings.REPORTS_DIR / "campaigns"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 4. Generación de Listas de Despacho por Canal

    # CANAL A: GESTORES VIP OUTBOUND (White-Glove)
    vip_leads = df_actionable[df_actionable["strategic_quadrant"] == "Q1_WHITE_GLOVE_PRIORITY"].copy()
    vip_leads["canal_contacto"] = "Llamada Saliente Gestor VIP"
    vip_leads["script_argumentario"] = (
        "Ofrecer descuento exclusivo del 20% durante 3 meses por fidelidad + revisión de plan. "
        "Enfocar en resolución prioritaria de quejas pendientes."
    )
    vip_file = reports_dir / "leads_vip_white_glove.csv"
    vip_leads.to_csv(vip_file, index=False)
    logger.info("Canal VIP generado: %d clientes prioritarios guardados en %s", len(vip_leads), vip_file.name)

    # CANAL B: RETENCIÓN DIGITAL AUTOMATIZADA (Push / SMS / App)
    digital_leads = df_actionable[df_actionable["strategic_quadrant"] == "Q2_DIGITAL_AUTOMATED"].copy()
    digital_leads["canal_contacto"] = "Notificación Push en App & SMS"
    digital_leads["script_argumentario"] = "Disparo de bono gratuito de +30GB o 2 meses de streaming con activación en 1 click."
    digital_file = reports_dir / "leads_digital_automated.csv"
    digital_leads.to_csv(digital_file, index=False)
    logger.info("Canal Digital generado: %d clientes guardados en %s", len(digital_leads), digital_file.name)

    # CANAL C: DESPACHO TÉCNICO PRIORITARIO (Resolución de fallas de red)
    tech_leads = df_actionable[df_actionable["recommended_action"].str.contains("Técnico|Router", case=False, na=False)].copy()
    tech_leads["canal_contacto"] = "Soporte Técnico Especializado / Visita Domiciliaria"
    tech_leads["script_argumentario"] = "Sustitución gratuita de router Wi-Fi 6 o auditoría de línea por caídas de red recurrentes."
    tech_file = reports_dir / "leads_technical_priority.csv"
    tech_leads.to_csv(tech_file, index=False)
    logger.info("Canal Técnico generado: %d clientes guardados en %s", len(tech_leads), tech_file.name)

    # 5. Resumen Financiero Ejecutivo de la Campaña
    total_protected = df_actionable["expected_saved_revenue_usd"].sum()
    total_cost = df_actionable["action_cost_usd"].sum()
    net_value = df_actionable["expected_net_value_usd"].sum()
    roi = ((total_protected - total_cost) / max(1.0, total_cost)) * 100.0

    summary_plan = {
        "fecha_generacion": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_clientes_cartera": len(df),
        "total_clientes_intervenidos": len(df_actionable),
        "cobertura_intervencion_pct": round((len(df_actionable) / len(df)) * 100, 1),
        "leads_vip_white_glove": len(vip_leads),
        "leads_retencion_digital": len(digital_leads),
        "leads_despacho_tecnico": len(tech_leads),
        "ingresos_protegidos_usd": round(float(total_protected), 2),
        "coste_campana_usd": round(float(total_cost), 2),
        "beneficio_neto_usd": round(float(net_value), 2),
        "roi_proyectado_pct": round(float(roi), 1),
    }

    summary_file = reports_dir / "resumen_ejecutivo_campana.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        import json
        json.dump(summary_plan, f, indent=2, ensure_ascii=False)

    logger.info("=" * 75)
    logger.info("   RESUMEN EJECUTIVO DE CAMPAÑA:")
    logger.info("   • Clientes Intervenidos: %d de %d (%.1f%%)", len(df_actionable), len(df), summary_plan["cobertura_intervencion_pct"])
    logger.info(f"   • Ingresos Protegidos:   ${total_protected:,.2f} USD")
    logger.info(f"   • Coste de Campaña:      ${total_cost:,.2f} USD")
    logger.info(f"   • Beneficio Neto:        ${net_value:,.2f} USD")
    logger.info(f"   • ROI Esperado:          {roi:.1f}%")
    logger.info("=" * 75)

    return summary_plan


if __name__ == "__main__":
    generate_daily_retention_plan()
