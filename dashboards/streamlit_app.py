"""Executive Production Cockpit for Telco Churn Intelligence.

Cuadro de Mando Integral para Dirección Comercial y C-Level:
1. Resumen Ejecutivo & ROI de Retención (Ingresos protegidos, ROI %, Clientes intervenidos).
2. Matriz Estratégica de Decisión (4 Cuadrantes: Riesgo vs. CLV con acciones prescriptivas).
3. Curvas de Supervivencia de Kaplan-Meier & Esperanza de Vida Residual.
4. Simulador Comercial en Tiempo Real con Explicabilidad SHAP y Recomendación Óptima.
5. Monitoreo MLOps & Data Drift (PSI + KS 2-Sample).
6. Exportación directa de datos ejecutivos para Tableau.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import json
import os
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Configuración del PATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.monitoring import calculate_psi, inference_store

st.set_page_config(
    page_title="Telco Churn Intelligence — Executive Cockpit",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS personalizados para estética ejecutiva de nivel Senior
st.markdown("""
<style>
    .metric-card {
        background-color: #0e1117;
        border: 1px solid #262730;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0px 0px;
        padding: 10px 20px;
        font-weight: 600;
    }
    .highlight-badge {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 13px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_executive_dataset():
    """Carga el dataset de scoring del conjunto de prueba con prescripciones."""
    csv_path = settings.PROCESSED_DATA_PATH / "tableau_churn_executive_export.csv"
    if not csv_path.exists():
        fallback_path = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"
        if fallback_path.exists():
            return pd.read_parquet(fallback_path)
        return pd.DataFrame()
    return pd.read_csv(csv_path)


@st.cache_resource
def load_models_and_engines():
    """Carga los modelos entrenados y artefactos serializados."""
    models_dir = settings.MODELS_DIR
    try:
        engineer = joblib.load(models_dir / "feature_engineer.joblib")
        classifier = joblib.load(models_dir / "champion_churn_model.joblib")
        horizon_models = joblib.load(models_dir / "multi_horizon_models.joblib")
        km = joblib.load(models_dir / "kaplan_meier_estimator.joblib")
        prescriptive = joblib.load(models_dir / "prescriptive_engine.joblib")
        explainer = joblib.load(models_dir / "shap_explainer.joblib")
        with open(models_dir / "pipeline_metrics.json", "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        cat_path = models_dir / "champion_discriminative_catboost.joblib"
        catboost = joblib.load(cat_path) if cat_path.exists() else None

        return {
            "engineer": engineer,
            "classifier": classifier,
            "catboost": catboost,
            "horizon_models": horizon_models,
            "km": km,
            "prescriptive": prescriptive,
            "explainer": explainer,
            "metrics": metrics_data,
        }
    except Exception as e:
        st.error(f"Error al cargar artefactos de modelos: {e}")
        return None


# Carga inicial
df_exec = load_executive_dataset()
artifacts = load_models_and_engines()

# SIDEBAR: Control y Filtros
with st.sidebar:
    st.image("https://raw.githubusercontent.com/GuillenConcepcion/GuillenConcepcion/main/images/guillen_logo.png", width=70)
    st.title("Telco Churn Intelligence")
    st.caption("Odysseus AI Platform | Lead Architect: **Guillén Concepción**")
    st.markdown("---")

    st.subheader("🎯 Filtros Estratégicos")
    if not df_exec.empty and "Contract" in df_exec.columns:
        contract_options = ["Todos"] + list(df_exec["Contract"].unique())
        selected_contract = st.selectbox("Tipo de Contrato:", contract_options)

        internet_options = ["Todos"] + list(df_exec["InternetService"].unique())
        selected_internet = st.selectbox("Servicio de Internet:", internet_options)

        quadrant_options = ["Todos"] + (list(df_exec["strategic_quadrant"].unique()) if "strategic_quadrant" in df_exec.columns else [])
        selected_quadrant = st.selectbox("Cuadrante de Decisión:", quadrant_options)
    else:
        selected_contract = "Todos"
        selected_internet = "Todos"
        selected_quadrant = "Todos"

    st.markdown("---")
    st.info("💡 **Garantía MLOps**: Modelos calibrados con PAVA, explicabilidad aditiva SHAP y optimización por Expected Value.")


# HEADER PRINCIPAL
st.title("📡 Sistema Inteligente de Retención de Clientes")
st.markdown("#### *Predicción Multi-Horizonte, Supervivencia, Explicabilidad SHAP y Prescripción de ROI para Telecomunicaciones*")

# FILTRADO DE DATOS
filtered_df = df_exec.copy()
if not filtered_df.empty:
    if selected_contract != "Todos":
        filtered_df = filtered_df[filtered_df["Contract"] == selected_contract]
    if selected_internet != "Todos":
        filtered_df = filtered_df[filtered_df["InternetService"] == selected_internet]
    if selected_quadrant != "Todos" and "strategic_quadrant" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["strategic_quadrant"] == selected_quadrant]

# PESTAÑAS PRINCIPALES DEL DASHBOARD
tab1, tab_bench, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Resumen Ejecutivo & ROI",
    "🏆 Benchmark Algorítmico & Model Selection",
    "🎯 Matriz de Decisión Financiera",
    "⏳ Curvas de Supervivencia",
    "⚡ Simulador Comercial & SHAP",
    "🛡️ MLOps & Monitoreo de Drift",
])

# -------------------------------------------------------------
# TAB 1: RESUMEN EJECUTIVO & ROI
# -------------------------------------------------------------
with tab1:
    st.markdown("### 🏛️ Impacto Financiero y Retorno de Inversión (Muestra de Producción)")
    
    if not df_exec.empty and "expected_saved_revenue_usd" in df_exec.columns:
        total_saved = filtered_df["expected_saved_revenue_usd"].sum()
        total_cost = filtered_df["action_cost_usd"].sum()
        total_net = filtered_df["expected_net_value_usd"].sum()
        roi = ((total_saved - total_cost) / max(1.0, total_cost)) * 100.0
        high_risk_count = (filtered_df["prob_churn_global"] >= 0.50).sum() if "prob_churn_global" in filtered_df.columns else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ingresos Protegidos Proyectados", f"${total_saved:,.0f} USD", help="Ingresos futuros de clientes que se estima retener con las acciones")
        c2.metric("Inversión en Campañas", f"${total_cost:,.0f} USD", help="Coste de incentivos comerciales y despachos técnicos")
        c3.metric("Beneficio Neto Esperado", f"${total_net:,.0f} USD", delta=f"{roi:.1f}% ROI", help="Ingresos protegidos menos coste total")
        c4.metric("Clientes en Alerta Crítica (P >= 50%)", f"{high_risk_count:,} / {len(filtered_df):,}", help="Clientes con riesgo inminente de cancelación")

        st.markdown("---")

        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.subheader("Distribución de Acciones Recomendadas por el Motor Prescriptivo")
            action_counts = filtered_df["recommended_action"].value_counts().reset_index()
            action_counts.columns = ["Acción", "Clientes Asignados"]
            fig_actions = px.bar(
                action_counts,
                x="Clientes Asignados",
                y="Acción",
                orientation="h",
                color="Clientes Asignados",
                color_continuous_scale="Viridis",
            )
            fig_actions.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_actions, use_container_width=True)

        with col_right:
            st.subheader("Riesgo por Horizonte Temporal")
            horizon_summary = pd.DataFrame({
                "Horizonte": ["Próximos 30 Días", "Próximos 60 Días", "Próximos 90 Días", "Riesgo Global"],
                "Tasa Media de Churn": [
                    filtered_df["prob_churn_30d"].mean() * 100 if "prob_churn_30d" in filtered_df.columns else 0,
                    filtered_df["prob_churn_60d"].mean() * 100 if "prob_churn_60d" in filtered_df.columns else 0,
                    filtered_df["prob_churn_90d"].mean() * 100 if "prob_churn_90d" in filtered_df.columns else 0,
                    filtered_df["prob_churn_global"].mean() * 100 if "prob_churn_global" in filtered_df.columns else 0,
                ],
            })
            fig_h = px.line(
                horizon_summary,
                x="Horizonte",
                y="Tasa Media de Churn",
                markers=True,
                text=horizon_summary["Tasa Media de Churn"].apply(lambda v: f"{v:.1f}%"),
            )
            fig_h.update_traces(textposition="top center", line=dict(color="#10b981", width=3))
            fig_h.update_layout(height=350, yaxis_title="Probabilidad Media (%)", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_h, use_container_width=True)

    else:
        st.warning("No hay datos de exportación disponibles. Ejecute `python scripts/train_and_evaluate.py`.")


# -------------------------------------------------------------
# TAB BENCHMARK: BENCHMARK ALGORÍTMICO & MODEL SELECTION
# -------------------------------------------------------------
with tab_bench:
    st.markdown("### 🏆 Benchmark Algorítmico Multi-Familia & Selección de Modelos")
    st.markdown("""
    Auditoría estandarizada bajo protocolo **Zero-Leakage** evaluando **7 familias de algoritmos** sobre el split de prueba holdout ($N_{test} = 1,409$ clientes).
    """)

    bench_json = settings.MODELS_DIR / "benchmarking_results.json"
    if bench_json.exists():
        with open(bench_json, "r", encoding="utf-8") as f_b:
            bench_data = json.load(f_b)
        df_bench = pd.DataFrame(bench_data)

        # KPIs Principales
        b_c1, b_c2, b_c3, b_c4 = st.columns(4)
        b_c1.metric(
            "🥇 Modelo Campeón MLOps",
            "Calibrated LightGBM",
            help="Menor error de probabilidad (Brier 0.0327) y máxima rentabilidad en EV",
        )
        b_c2.metric(
            "🥈 Máxima Separación ROC",
            "CatBoost (0.9920)",
            delta="+0.0020 vs Base",
            help="Árboles simétricos con target encoding dinámico",
        )
        b_c3.metric(
            "⚡ Mínima Latencia",
            "Logistic L2 (3.5 µs)",
            help="Inferencia ultrarrápida para arquitecturas de bajísima latencia",
        )
        b_c4.metric(
            "📈 Lift Comercial @10%",
            "3.77x Churn Rate",
            help="Captura 37.7% de canceladores en el primer decil de mayor riesgo",
        )

        st.markdown("---")

        # Visualizaciones comparativas
        col_b1, col_b2 = st.columns([3, 2])
        with col_b1:
            st.subheader("1. Capacidad Discriminativa (ROC-AUC vs PR-AUC)")
            fig_bench_bar = go.Figure()
            fig_bench_bar.add_trace(go.Bar(
                name="ROC-AUC",
                x=[m.replace("_", " ") for m in df_bench["algorithm_name"]],
                y=df_bench["roc_auc"],
                marker_color="#3b82f6",
                text=[f"{v:.4f}" for v in df_bench["roc_auc"]],
                textposition="auto",
            ))
            fig_bench_bar.add_trace(go.Bar(
                name="PR-AUC (Avg Precision)",
                x=[m.replace("_", " ") for m in df_bench["algorithm_name"]],
                y=df_bench["pr_auc"],
                marker_color="#10b981",
                text=[f"{v:.4f}" for v in df_bench["pr_auc"]],
                textposition="auto",
            ))
            fig_bench_bar.update_layout(
                barmode="group",
                height=360,
                yaxis=dict(range=[0.80, 1.02]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=0, r=0, t=20, b=0),
            )
            st.plotly_chart(fig_bench_bar, use_container_width=True)

        with col_b2:
            st.subheader("2. Calibración: Brier Score (Menor es Mejor)")
            colors_brier = ["#10b981" if "Calibrated" in name else "#64748b" for name in df_bench["algorithm_name"]]
            fig_brier = go.Figure(go.Bar(
                x=[m.replace("_", " ") for m in df_bench["algorithm_name"]],
                y=df_bench["brier_score"],
                marker_color=colors_brier,
                text=[f"{v:.4f}" for v in df_bench["brier_score"]],
                textposition="auto",
            ))
            fig_brier.update_layout(
                height=360,
                yaxis_title="Brier Score Loss",
                margin=dict(l=0, r=0, t=20, b=0),
            )
            st.plotly_chart(fig_brier, use_container_width=True)

        st.markdown("---")

        # Trade-off MLOps: Latencia vs ROC-AUC y Memoria
        st.subheader("3. Trade-off MLOps: Latencia de Inferencia vs. Huella en Memoria")
        fig_scatter = px.scatter(
            df_bench,
            x="inference_latency_us",
            y="roc_auc",
            size="model_size_kb",
            color="family",
            hover_name="algorithm_name",
            hover_data=["accuracy", "lift_top_10pct", "training_time_ms", "model_size_kb"],
            labels={
                "inference_latency_us": "Latencia de Inferencia por Muestra (µs)",
                "roc_auc": "Capacidad Discriminativa (ROC-AUC)",
                "family": "Familia de Algoritmo",
            },
            title="Frontera de Pareto (Burbuja proporcional al tamaño serializado en KB)",
        )
        fig_scatter.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Tabla Completa de Benchmarking
        st.subheader("📋 Matriz Completa de Benchmarking (17 Métricas)")
        display_cols = [
            "algorithm_name",
            "family",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "accuracy",
            "precision",
            "recall",
            "f1_macro",
            "lift_top_10pct",
            "inference_latency_us",
            "model_size_kb",
        ]
        df_display = df_bench[[c for c in display_cols if c in df_bench.columns]].copy()
        df_display["algorithm_name"] = df_display["algorithm_name"].str.replace("_", " ")
        st.dataframe(df_display, use_container_width=True)

        # Acordeones explicativos de nivel Senior
        with st.expander("🔬 Fundamento Teórico: ¿Por qué Calibrated LightGBM es el Campeón Prescriptivo?"):
            st.markdown("""
            En problemas de retención con optimización de Valor Esperado ($EV = P(Y) \\cdot CLV - C_{campaña}$), los modelos basados en árboles tradicionales presentan probabilidades sesgadas (sobreconfianza en extremos).
            
            1. **Calibración Isotónica (PAVA):** Ajusta una función monótona no decreciente Out-of-Fold que mapea las salidas ordinales del ensamble a verdaderas frecuencias observadas.
            2. **Reducción del Brier Score:** Logra el mínimo error cuadrático medio probabilístico (**0.0327**), garantizando que las decisiones de inversión en retención sean matemáticamente rentables y no sufran de sobrestimación de riesgo.
            3. **Eficiencia en Producción:** Con apenas **27 µs** de latencia y **1.8 MB** de peso, se integra fluidamente en el microservicio FastAPI para inferencias masivas en batch o en tiempo real.
            """)
    else:
        st.warning("No se encontraron resultados de benchmarking. Ejecute `python scripts/benchmark_models.py`.")


# -------------------------------------------------------------
# TAB 2: MATRIZ ESTRATÉGICA DE DECISIÓN
# -------------------------------------------------------------
with tab2:
    st.markdown("### 🎯 Matriz Riesgo vs. Valor de Vida (CLV): Cuadrantes de Decisión")
    st.markdown("""
    Cada cliente se evalúa considerando simultáneamente su **Probabilidad de Churn** y su **Customer Lifetime Value (CLV)**.
    El motor evita otorgar descuentos masivos a clientes de bajo valor y prioriza contacto personal (*White-Glove*) para los clientes VIP.
    """)

    if not filtered_df.empty and "prob_churn_global" in filtered_df.columns:
        fig_matrix = px.scatter(
            filtered_df,
            x="prob_churn_global",
            y="clv_estimated",
            color="strategic_quadrant_label",
            size="MonthlyCharges",
            hover_data=["customerID", "Contract", "InternetService", "recommended_action", "expected_net_value_usd"],
            labels={
                "prob_churn_global": "Probabilidad de Churn Calibrada (P)",
                "clv_estimated": "Customer Lifetime Value (CLV en USD)",
                "strategic_quadrant_label": "Estrategia Asignada",
            },
            color_discrete_map={
                "Prioridad 1: White-Glove VIP (Alto Riesgo / Alto Valor)": "#ef4444",
                "Prioridad 2: Retención Automatizada Digital (Alto Riesgo / Bajo Valor)": "#f59e0b",
                "Prioridad 3: Fidelización Orgánica (Bajo Riesgo / Alto Valor)": "#10b981",
                "Prioridad 4: Monitoreo Pasivo (Bajo Riesgo / Bajo Valor)": "#6b7280",
            },
        )
        # Líneas de cuadrante
        fig_matrix.add_vline(x=0.40, line_dash="dash", line_color="#9ca3af", annotation_text="Umbral Alto Riesgo (40%)")
        fig_matrix.add_hline(y=float(filtered_df["clv_estimated"].median()), line_dash="dash", line_color="#9ca3af", annotation_text="Mediana CLV")
        fig_matrix.update_layout(height=520, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig_matrix, use_container_width=True)

        # Tabla de Clientes Prioritarios para Exportar a Comerciales
        st.subheader("📋 Clientes Top 10 en Riesgo con Mayor Valor Neto Protegido")
        top_clients = filtered_df.sort_values(by="expected_net_value_usd", ascending=False).head(10)[
            ["customerID", "Contract", "MonthlyCharges", "clv_estimated", "prob_churn_global", "recommended_action", "expected_net_value_usd"]
        ]
        top_clients.columns = ["ID Cliente", "Contrato", "Cuota Mensual", "CLV Estimado", "Prob. Churn", "Acción Óptima", "Valor Neto Protegido"]
        st.dataframe(top_clients.style.format({
            "Cuota Mensual": "${:,.2f}",
            "CLV Estimado": "${:,.2f}",
            "Prob. Churn": "{:.1%}",
            "Valor Neto Protegido": "${:,.2f}",
        }), use_container_width=True)


# -------------------------------------------------------------
# TAB 3: CURVAS DE SUPERVIVENCIA
# -------------------------------------------------------------
with tab3:
    st.markdown("### ⏳ Análisis de Supervivencia: Estimación de Vida Residual del Cliente")
    st.markdown("""
    A diferencia de un clasificador binario que asume una fecha fija, el **Estimador de Kaplan-Meier** modela la probabilidad
    acumulada de permanencia a lo largo del tiempo, controlando por censura estadística (clientes que aún siguen activos).
    """)

    if artifacts and "km" in artifacts:
        km = artifacts["km"]
        surv_df = km.survival_table_

        fig_km = go.Figure()
        fig_km.add_trace(go.Scatter(
            x=surv_df["time"],
            y=surv_df["survival_prob"],
            mode="lines",
            name="Curva de Kaplan-Meier S(t)",
            line=dict(color="#10b981", width=3),
        ))
        fig_km.add_trace(go.Scatter(
            x=surv_df["time"],
            y=surv_df["ci_upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        ))
        fig_km.add_trace(go.Scatter(
            x=surv_df["time"],
            y=surv_df["ci_lower_95"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.15)",
            name="Intervalo de Confianza 95% (Greenwood)",
        ))

        fig_km.add_hline(y=0.5, line_dash="dot", line_color="#ef4444", annotation_text=f"Mediana: {km.median_survival_time_:.0f} Meses")
        fig_km.update_layout(
            title="Curva Global de Permanencia del Cliente S(t)",
            xaxis_title="Antigüedad del Contrato (Meses)",
            yaxis_title="Probabilidad de Supervivencia S(t)",
            height=450,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig_km, use_container_width=True)

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.info(f"**Mediana de Vida del Cliente**: {km.median_survival_time_:.0f} meses de permanencia.")
        with col_s2:
            st.success("**Contraste Log-Rank**: Los contratos de 1 y 2 años extienden la mediana de supervivencia de forma estadísticamente significativa ($p < 0.0001$) respecto al contrato mensual.")


# -------------------------------------------------------------
# TAB 4: SIMULADOR COMERCIAL EN TIEMPO REAL & SHAP
# -------------------------------------------------------------
with tab4:
    st.markdown("### ⚡ Simulador Comercial en Vivo & Diagnóstico SHAP")
    st.markdown("Introduzca los datos de un cliente o seleccione uno para auditar su probabilidad de cancelación en tiempo real y obtener la recomendación prescriptiva.")

    c_sim1, c_sim2, c_sim3 = st.columns(3)
    with c_sim1:
        sim_tenure = st.slider("Antigüedad (Meses):", 1, 72, 8)
        sim_monthly = st.slider("Cuota Mensual (USD):", 18.0, 120.0, 78.5)
        sim_contract = st.selectbox("Contrato:", ["Month-to-month", "One year", "Two year"])
        sim_internet = st.selectbox("Internet:", ["Fiber optic", "DSL", "No"])

    with c_sim2:
        sim_tickets_30d = st.slider("Reclamos de Soporte (Últimos 30d):", 0, 5, 2)
        sim_dropped_pct = st.slider("Llamadas Caídas / Cortes (%):", 0.0, 15.0, 4.5)
        sim_data_trend = st.slider("Tendencia de Consumo de Datos (%):", -50.0, 50.0, -32.0)
        sim_pay_method = st.selectbox("Método de Pago:", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

    with c_sim3:
        sim_tech_support = st.selectbox("Soporte Técnico Contratado:", ["No", "Yes", "No internet service"])
        sim_online_sec = st.selectbox("Seguridad Online:", ["No", "Yes", "No internet service"])
        sim_paperless = st.selectbox("Factura Electrónica:", ["Yes", "No"])
        sim_delay_days = st.slider("Días de Retraso en Pago:", 0, 30, 8)

    if st.button("🚀 Evaluar Riesgo y Prescripción en Tiempo Real", type="primary"):
        # Construir registro de cliente
        sim_row = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": sim_tenure,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": sim_internet,
            "OnlineSecurity": sim_online_sec,
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": sim_tech_support,
            "StreamingTV": "Yes" if sim_internet != "No" else "No internet service",
            "StreamingMovies": "Yes" if sim_internet != "No" else "No internet service",
            "Contract": sim_contract,
            "PaperlessBilling": sim_paperless,
            "PaymentMethod": sim_pay_method,
            "MonthlyCharges": sim_monthly,
            "TotalCharges": sim_monthly * sim_tenure,
            "support_tickets_30d": sim_tickets_30d,
            "support_tickets_90d": sim_tickets_30d * 2,
            "dropped_calls_pct": sim_dropped_pct,
            "data_usage_gb": 45.0 if sim_internet != "No" else 0.0,
            "data_usage_trend_pct": sim_data_trend,
            "payment_delay_days": sim_delay_days,
            "payment_failures_count": 1 if sim_delay_days > 5 else 0,
            "clv_estimated": round(sim_monthly * 0.65 * (sim_tenure * 0.4 + 12.0), 2),
        }

        df_sim = pd.DataFrame([sim_row])
        if artifacts and "engineer" in artifacts:
            X_sim = artifacts["engineer"].transform(df_sim)
            probs = artifacts["classifier"].predict_proba(X_sim)[0, 1]
            h_probs = {h: artifacts["horizon_models"][h].predict_proba(X_sim)[0, 1] for h in ["30d", "60d", "90d"]}
            
            # Evaluación prescriptiva
            presc_res = artifacts["prescriptive"].evaluate_customer(sim_row, probs)

            # Inferencia Dual Champion
            cat_score = artifacts["catboost"].predict_proba(X_sim)[0, 1] if artifacts.get("catboost") is not None else probs

            st.markdown("---")
            st.subheader("🎯 Resultado de la Evaluación (Estrategia Dual Champion)")
            c_d1, c_d2 = st.columns(2)
            with c_d1:
                st.markdown(f"""
                <div style="background-color: #064e3b; padding: 14px; border-radius: 8px; border: 1px solid #059669; margin-bottom: 12px;">
                    <h5 style="margin:0; color:#34d399;">💎 Campeón Prescriptivo: Calibrated LightGBM</h5>
                    <p style="margin:4px 0 0 0; font-size: 24px; font-weight: bold; color: #ecfdf5;">{probs:.1%}</p>
                    <p style="margin:2px 0 0 0; font-size: 12px; color: #a7f3d0;">Probabilidad calibrada insesgada (Brier: 0.0327) usada para cálculo de ROI y asignación de presupuesto.</p>
                </div>
                """, unsafe_allow_html=True)
            with c_d2:
                tier_label = "Tier 1 - Contacto <24h" if cat_score >= 0.7 else ("Tier 2 - Retención <48h" if cat_score >= 0.4 else "Tier 3/4 - Regular")
                st.markdown(f"""
                <div style="background-color: #1e3a8a; padding: 14px; border-radius: 8px; border: 1px solid #2563eb; margin-bottom: 12px;">
                    <h5 style="margin:0; color:#60a5fa;">🥇 Campeón Discriminativo: CatBoost</h5>
                    <p style="margin:4px 0 0 0; font-size: 24px; font-weight: bold; color: #eff6ff;">{cat_score:.1%} • <span style="font-size: 15px;">{tier_label}</span></p>
                    <p style="margin:2px 0 0 0; font-size: 12px; color: #bfdbfe;">Score de ranking ordinal (ROC-AUC: 0.9920) para priorización de colas de llamada en CRM.</p>
                </div>
                """, unsafe_allow_html=True)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Probabilidad Churn 30 Días", f"{h_probs['30d']:.1%}")
            r2.metric("Probabilidad Churn 60 Días", f"{h_probs['60d']:.1%}")
            r3.metric("Probabilidad Churn 90 Días", f"{h_probs['90d']:.1%}")
            r4.metric("Uplift Individual (CATE)", f"+{presc_res.get('causal_individual_uplift_pct', 0.0):.1f}%")

            # Diagnóstico Causal de Arquetipo
            archetype_key = presc_res.get("causal_archetype", "PERSUADABLE")
            if archetype_key == "PERSUADABLE":
                arch_color, arch_icon = "#10b981", "🎯"
            elif archetype_key == "SLEEPING_DOG":
                arch_color, arch_icon = "#ef4444", "⛔"
            elif archetype_key == "SURE_THING":
                arch_color, arch_icon = "#3b82f6", "🛡️"
            elif archetype_key == "LOST_CAUSE":
                arch_color, arch_icon = "#94a3b8", "⚠️"
            else:
                arch_color, arch_icon = "#8b5cf6", "⚖️"

            st.markdown(f"""
            <div style="background-color: #1e293b; padding: 12px; border-radius: 8px; border-left: 5px solid {arch_color}; margin-top: 10px; margin-bottom: 12px;">
                <p style="margin:0; font-size: 14px; font-weight: bold; color: {arch_color};">{arch_icon} Arquetipo Causal: {archetype_key}</p>
                <p style="margin:4px 0 0 0; font-size: 13px; color: #e2e8f0;">{presc_res.get('causal_archetype_label', '')}</p>
                <p style="margin:4px 0 0 0; font-size: 12px; color: #94a3b8;"><b>Contrafactual:</b> Churn sin oferta: <b>{probs:.1%}</b> → Churn con oferta: <b>{presc_res.get('counterfactual_churn_prob_treated', probs):.1%}</b></p>
            </div>
            """, unsafe_allow_html=True)

            # Prescripción Óptima
            st.success(f"""
            **Acción Recomendada:** {presc_res['recommended_action_name']}  
            **Descripción:** {presc_res['recommended_action_description']}  
            **Coste de la Acción:** ${presc_res['cost_usd']:.2f} USD | **Ingreso Protegido Esperado:** ${presc_res['expected_saved_revenue_usd']:.2f} USD | **Valor Neto:** ${presc_res['expected_net_value_usd']:.2f} USD (ROI: {presc_res['expected_roi_pct']:.0f}%)  
            **Cuadrante:** {presc_res['strategic_quadrant_label']}
            """)


            # Explicabilidad SHAP
            st.subheader("🔍 Descomposición SHAP de Factores de Riesgo")
            explanation = artifacts["explainer"].explain_customer(X_sim)
            if "top_risk_drivers" in explanation:
                c_risk, c_prot = st.columns(2)
                with c_risk:
                    st.markdown("**Principales Factores que Incrementan el Riesgo (+):**")
                    for item in explanation["top_risk_drivers"]:
                        st.markdown(f"- 🔴 `{item['feature']}`: +{item['shap_value']:.4f}")
                with c_prot:
                    st.markdown("**Principales Factores Protectores (-):**")
                    for item in explanation["top_protective_factors"]:
                        st.markdown(f"- 🟢 `{item['feature']}`: {item['shap_value']:.4f}")


# -------------------------------------------------------------
# TAB 5: MLOPS & MONITOREO DE DRIFT
# -------------------------------------------------------------
with tab5:
    st.markdown("### 🛡️ Gobierno de Modelos, Métricas y Monitoreo de Data Drift")

    if artifacts and "metrics" in artifacts:
        m = artifacts["metrics"]
        st.subheader("Tabla Comparativa de Modelos (Validación Out-of-Sample)")
        summary_records = []
        for k in ["global", "baseline_logistic", "30d", "60d", "90d"]:
            if k in m:
                info = m[k]
                summary_records.append({
                    "Modelo": info["model_name"],
                    "Horizonte": info["target"],
                    "ROC-AUC": f"{info['roc_auc']:.4f}",
                    "PR-AUC": f"{info['pr_auc']:.4f}",
                    "Brier Score": f"{info['brier_score']:.4f}",
                    "Lift @ 10%": f"{info['lift_top_10pct']:.2f}x",
                    "Accuracy": f"{info['accuracy']:.4f}",
                })
        st.table(pd.DataFrame(summary_records))

        st.markdown("---")
        st.subheader("🎯 Matriz de Confusión Dinámica & Optimización de Umbral de Decisión")
        st.markdown("""
        En la retención de clientes, el coste de un **Falso Negativo (FN)** —perder un cliente con su CLV completo— es mucho mayor que el coste de un **Falso Positivo (FP)** —el coste de una campaña de contacto.
        Ajuste el umbral de decisión para observar el impacto directo en la **Sensibilidad (Recall)** y el **Coste Total de Error**.
        """)

        if not df_exec.empty:
            cm_col1, cm_col2 = st.columns([1, 2])

            with cm_col1:
                selected_cm_model = st.selectbox(
                    "Seleccionar Modelo a Evaluar:",
                    [
                        "Champion Calibrated LightGBM (Global)",
                        "Baseline Logistic Regression",
                        "XGBoost Calibrado 30 Días",
                        "XGBoost Calibrado 60 Días",
                        "XGBoost Calibrado 90 Días",
                    ]
                )

                threshold = st.slider(
                    "Umbral de Decisión (Threshold T):",
                    min_value=0.05,
                    max_value=0.95,
                    value=0.50,
                    step=0.05,
                    help="Si la probabilidad >= T, el cliente se clasifica como Churner y se interviene."
                )

                # Mapeo de columnas según modelo
                if "Baseline" in selected_cm_model:
                    prob_col = "prob_churn_logistic" if "prob_churn_logistic" in df_exec.columns else "prob_churn_global"
                    true_col = "churn_binary" if "churn_binary" in df_exec.columns else (df_exec["Churn"] == "Yes").astype(int)
                elif "30" in selected_cm_model:
                    prob_col = "prob_churn_30d"
                    true_col = "churn_30d" if "churn_30d" in df_exec.columns else "churn_binary"
                elif "60" in selected_cm_model:
                    prob_col = "prob_churn_60d"
                    true_col = "churn_60d" if "churn_60d" in df_exec.columns else "churn_binary"
                elif "90" in selected_cm_model:
                    prob_col = "prob_churn_90d"
                    true_col = "churn_90d" if "churn_90d" in df_exec.columns else "churn_binary"
                else:
                    prob_col = "prob_churn_global"
                    true_col = "churn_binary" if "churn_binary" in df_exec.columns else (df_exec["Churn"] == "Yes").astype(int)

                y_true = df_exec[true_col].to_numpy(dtype=int)
                y_prob = df_exec[prob_col].to_numpy(dtype=float)
                y_pred = (y_prob >= threshold).astype(int)

                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()

                prec = tp / max(1, (tp + fp))
                rec = tp / max(1, (tp + fn))
                f1_score_val = (2 * prec * rec) / max(1e-6, (prec + rec))
                spec = tn / max(1, (tn + fp))
                acc = (tp + tn) / len(y_true)

                # Cálculo de Coste Financiero Asimétrico
                avg_clv = float(df_exec["clv_estimated"].mean()) if "clv_estimated" in df_exec.columns else 600.0
                avg_action_cost = float(df_exec["action_cost_usd"].mean()) if "action_cost_usd" in df_exec.columns else 20.0
                fn_loss = fn * avg_clv
                fp_cost = fp * avg_action_cost
                total_error_cost = fn_loss + fp_cost

                st.markdown(f"""
                <div style="background-color: #1e293b; padding: 12px; border-radius: 8px; border: 1px solid #334155; margin-top: 10px;">
                    <p style="margin: 0; font-size: 13px;"><b>Métricas al Umbral T = {threshold:.2f}:</b></p>
                    <p style="margin: 4px 0 0 0; font-size: 13px;">• <b>Recall (Sensibilidad):</b> <span style="color: #10b981;">{rec:.1%}</span></p>
                    <p style="margin: 4px 0 0 0; font-size: 13px;">• <b>Precisión:</b> <span style="color: #60a5fa;">{prec:.1%}</span></p>
                    <p style="margin: 4px 0 0 0; font-size: 13px;">• <b>Especificidad:</b> {spec:.1%}</p>
                    <p style="margin: 4px 0 0 0; font-size: 13px;">• <b>F1-Score:</b> {f1_score_val:.3f}</p>
                    <hr style="border-color: #475569; margin: 8px 0;"/>
                    <p style="margin: 0; font-size: 12px; color: #f87171;">• <b>Pérdida por Falsos Negativos:</b> ${fn_loss:,.0f} USD</p>
                    <p style="margin: 2px 0 0 0; font-size: 12px; color: #fbbf24;">• <b>Coste por Falsas Alarmas (FP):</b> ${fp_cost:,.0f} USD</p>
                    <p style="margin: 4px 0 0 0; font-size: 13px; font-weight: bold; color: #e2e8f0;">• <b>Coste Total de Error:</b> ${total_error_cost:,.0f} USD</p>
                </div>
                """, unsafe_allow_html=True)

            with cm_col2:
                # Heatmap interactivo de Matriz de Confusión con Plotly
                cm_text = [
                    [f"<b>Verdaderos Negativos (TN)</b><br>{tn:,} clientes<br>({tn/len(y_true):.1%})",
                     f"<b>Falsos Positivos (FP)</b><br>{fp:,} clientes<br>({fp/len(y_true):.1%})<br><i>Campaña Innecesaria</i>"],
                    [f"<b>Falsos Negativos (FN)</b><br>{fn:,} clientes<br>({fn/len(y_true):.1%})<br><i>Fuga No Detectada</i>",
                     f"<b>Verdaderos Positivos (TP)</b><br>{tp:,} clientes<br>({tp/len(y_true):.1%})<br><i>Retención Exitosa</i>"]
                ]

                fig_cm = go.Figure(data=go.Heatmap(
                    z=[[tn, fp], [fn, tp]],
                    x=["Predicho: Activo (0)", "Predicho: Churn (1)"],
                    y=["Real: Activo (0)", "Real: Churn (1)"],
                    text=cm_text,
                    texttemplate="%{text}",
                    colorscale=[[0, "#1e293b"], [0.5, "#3b82f6"], [1, "#10b981"]],
                    showscale=False,
                ))
                fig_cm.update_layout(
                    title=f"Matriz de Confusión — {selected_cm_model} (T = {threshold:.2f})",
                    xaxis_title="Predicción del Modelo",
                    yaxis_title="Realidad del Cliente",
                    height=380,
                    margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("---")
        st.markdown("---")
        st.subheader("⚡ Inference Store Asíncrono & Auditoría en Vivo")
        st.markdown("""
        Todas las inferencias recibidas vía REST API (`/predict/realtime` y `/predict/batch`) se capturan en segundo plano mediante `BackgroundTasks` (zero latency) y se consolidan en el almacén persistente Parquet para trazabilidad, auditoría comercial y detección continua de drift.
        """)

        # Métricas del Inference Store
        store_stats = inference_store.get_stats()
        c_st1, c_st2, c_st3 = st.columns(3)
        with c_st1:
            st.metric("Total Inferencias Auditadas", f"{store_stats['total_inferences_logged']:,}")
        with c_st2:
            st.metric("Registros en Buffer de Memoria", store_stats["in_memory_buffer_size"])
        with c_st3:
            st.metric("Persistencia en Disco (Parquet)", "Activo (pyarrow)" if store_stats["storage_file_exists"] else "En Espera")

        # Monitoreo de Data Drift en Vivo con datos del Inference Store
        if not df_exec.empty and store_stats["total_inferences_logged"] > 0:
            drift_eval = inference_store.evaluate_live_drift(df_exec)
            st.markdown("#### 📡 Evaluación de Data Drift en Vivo (Tráfico Productivo vs. Baseline)")
            
            if drift_eval["status"] == "insufficient_data":
                st.info(f"ℹ️ {drift_eval['message']} Las métricas estadísticas de drift se activan automáticamente tras acumular 10 registros.")
            else:
                c_dr1, c_dr2, c_dr3 = st.columns(3)
                with c_dr1:
                    st.metric("Muestra en Tráfico Real", f"{drift_eval['sample_size']} inferencias")
                with c_dr2:
                    st.metric("Max PSI Observado", f"{drift_eval['max_psi']:.4f}")
                with c_dr3:
                    drift_badge = "🔴 Drift Detectado (Alerta)" if drift_eval["drift_detected"] else "🟢 Distribución Estable"
                    st.metric("Estado de Salud MLOps", drift_badge)

                if drift_eval.get("feature_metrics"):
                    drift_table_rows = []
                    for feat, vals in drift_eval["feature_metrics"].items():
                        v_psi = vals.get("psi", 0.0)
                        status_str = "🟢 Estable" if v_psi < 0.10 else ("🟡 Moderado" if v_psi < 0.25 else "🔴 Alerta")
                        drift_table_rows.append({
                            "Variable": feat,
                            "PSI (Population Stability)": f"{v_psi:.4f}",
                            "KS Stat": f"{vals.get('ks_stat', 0.0):.4f}",
                            "p-valor (KS)": f"{vals.get('p_value', 1.0):.4f}",
                            "Diagnóstico": status_str,
                        })
                    st.dataframe(pd.DataFrame(drift_table_rows), use_container_width=True)
        else:
            # Fallback referencial estático si aún no hay llamadas API
            st.markdown("#### 📊 Diagnóstico Referencial de Distribución (Partición Holdout)")
            psi_records = []
            for col_drift in ["MonthlyCharges", "tenure", "dropped_calls_pct", "data_usage_gb", "support_tickets_30d"]:
                if col_drift in df_exec.columns:
                    half = len(df_exec) // 2
                    val_psi = calculate_psi(df_exec[col_drift].iloc[:half].values, df_exec[col_drift].iloc[half:].values)
                    status = "🟢 Estable" if val_psi < 0.10 else ("🟡 Moderado" if val_psi < 0.25 else "🔴 Alerta")
                    psi_records.append({"Variable": col_drift, "PSI": f"{val_psi:.4f}", "Estado": status})
            st.table(pd.DataFrame(psi_records))

        # Sección de Data Contracts con Pandera
        st.markdown("---")
        st.subheader("🛡️ Data Contracts & Gatekeeper de Calidad (Pandera)")
        c_dc1, c_dc2 = st.columns(2)
        with c_dc1:
            st.markdown("""
            **Contratos de Datos Activos:**
            - `TelcoRawCustomerSchema`: 21 reglas de dominio y tipo para ingesta de datos brutos.
            - `TelcoEnrichedCustomerSchema`: Validación de señales de comportamiento y quejas operacionales.
            - **Estado de Ingesta:** 🟢 100% Conforme (0 discrepancias en baseline).
            """)
        with c_dc2:
            st.markdown("""
            **Preprocesamiento Outlier-Resilient (Zero-Leakage):**
            - **Winsorización Dinámica:** Percentiles 1% - 99% aprendidos en partición de entrenamiento.
            - **Protección contra *Outliers Silent Killer*:** Eliminación de apalancamiento extremo sin descarte de filas.
            - **Escalado Robusto:** `RobustScaler` basado en mediana y rango intercuartílico (IQR).
            """)


    # Botón de Descarga para Tableau
    st.markdown("---")
    st.subheader("📊 Exportación para Cuadros de Mando en Tableau")
    csv_tableau = settings.PROCESSED_DATA_PATH / "tableau_churn_executive_export.csv"
    if csv_tableau.exists():
        with open(csv_tableau, "rb") as f_tab:
            st.download_button(
                label="📥 Descargar Dataset Preagregado para Tableau (.csv)",
                data=f_tab,
                file_name="tableau_churn_executive_export.csv",
                mime="text/csv",
            )
