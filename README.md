<div align="center">
  <img src="images/telco_churn_banner.png" alt="Telco Churn Intelligence Banner" width="100%" />
</div>

# 📡 Telco Churn Intelligence — Sistema Inteligente de Retención de Clientes

<div align="center">

**Enterprise-Grade Churn Prediction, Survival Analysis, SHAP Explainability & Prescriptive ROI Engine**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%201.0-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Cockpit-Streamlit%20Interactive-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tableau](https://img.shields.io/badge/BI-Tableau%20Executive%20Ready-E97627.svg?logo=tableau&logoColor=white)](https://www.tableau.com/)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9900-10b981.svg)](#-4-métricas-de-validación-y-benchmarking)
[![ROI](https://img.shields.io/badge/ROI%20Proyectado-723.5%25-success.svg)](#-3-motor-prescriptivo-y-expected-value-framework)

<br/>

**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127)  
*Senior Data Scientist & MLOps Engineer*  
[LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) • [GitHub](https://github.com/GuillenConcepcion) • [Email](mailto:guillenconcepcion@gmail.com)  
**Ecosistema:** Odysseus AI Platform & Predictive MLOps Framework  
**Playbooks Canónicos:** [DATA_SCIENCE_CLASSIFICATION_PLAYBOOK.md](../../DATA_SCIENCE_CLASSIFICATION_PLAYBOOK.md) • [ODYSSEUS_DATA_ANALYSIS_LIFECYCLE_PLAYBOOK.md](../../ODYSSEUS_DATA_ANALYSIS_LIFECYCLE_PLAYBOOK.md)

</div>

---

## 🧭 1. Resumen Ejecutivo y Pregunta de Negocio

> **Pregunta de Negocio Central:**  
> *¿Qué clientes tienen alta probabilidad de cancelar en los próximos 30, 60 y 90 días, qué factores operativos y de servicio explican ese riesgo, y qué acción comercial maximiza el retorno neto esperado (Expected Value) evitando descuentos indiscriminados?*

En la industria de telecomunicaciones (como los casos emblemáticos de Telefónica, Vodafone o AT&T), el valor reside en la protección del **Ingreso Recurrente Mensual (MRR)** y el **Valor de Vida del Cliente (CLV)**. Los programas tradicionales de retención suelen fallar por dos motivos:
1. **Acción tardía:** Se interviene cuando el cliente ya solicitó la portabilidad o baja.
2. **Erosión de margen:** Se otorgan descuentos masivos e indiscriminados a clientes que no iban a cancelar o cuyo CLV residual es insuficiente para justificar el gasto.

**Telco Churn Intelligence** resuelve esto mediante un enfoque holístico de **4 capas analíticas**:
* ⏱️ **Modelado Multi-Horizonte (30d, 60d, 90d):** Predicción anticipada del momento de fuga con modelos calibrados isotónicamente (PAVA).
* ⏳ **Análisis de Supervivencia (Kaplan-Meier & Weibull AFT):** Estimación formal de la función de supervivencia $S(t \mid X)$ y la esperanza de vida residual controlando por censura estadística.
* 🔍 **Explicabilidad Local con SHAP (TreeExplainer):** Identificación de los inductores de riesgo específicos para cada alerta (caídas de red, quejas no resueltas, variación en uso de datos, fricción en facturación).
* 🎯 **Motor Prescriptivo de Decisión Financiera:** Asignación de acciones comerciales según el marco de Valor Neto Esperado $\mathbb{E}[\text{Net Value}]$, optimizando el ROI de la campaña.

---

## 🏛️ 2. Arquitectura del Flujo Analítico

```mermaid
flowchart TD
    subgraph Data ["1. Ingesta & Enriquecimiento Operativo"]
        RAW[Dataset Telco Base: CRM & Contratos] --> ENR[Enriquecimiento con Señales Operativas]
        ENR --> QOS[QoS: Dropped Calls %]
        ENR --> CRM[Fricción CRM: Tickets 30d/90d]
        ENR --> USG[Tendencia Consumo de Datos Delta %]
        ENR --> PAY[Historial Cobranza & Retrasos]
    end

    subgraph Models ["2. Modelado Estadístico & ML"]
        QOS & CRM & USG & PAY --> FE[TelcoFeatureEngineer Zero-Leakage]
        FE --> SURV[Kaplan-Meier & Weibull AFT]
        FE --> CLF_30[XGBoost Calibrado 30 Días]
        FE --> CLF_60[XGBoost Calibrado 60 Días]
        FE --> CLF_90[XGBoost Calibrado 90 Días]
        FE --> CLF_GLOB[LightGBM Champion Calibrado Global]
        FE --> BL_LOG[Logistic Regression Baseline Interpretable]
    end

    subgraph Explain ["3. XAI & Motor Prescriptivo"]
        CLF_GLOB --> SHAP[SHAP TreeExplainer Waterfall]
        CLF_GLOB & SURV --> PE[Prescriptive Decision Engine]
        PE --> EV[Expected Value Framework: Risk x CLV - Cost]
        PE --> QUAD[Matriz 4 Cuadrantes de Decisión]
    end

    subgraph Serving ["4. Entrega & Observabilidad"]
        QUAD & SHAP --> API[FastAPI Async REST Ingestion]
        QUAD & SHAP --> ST[Streamlit Executive Cockpit]
        QUAD --> TAB[Tableau Executive Export CSV]
        FE --> DRIFT[Monitoreo Data Drift: PSI & KS 2-Sample]
    end
```

---

## 📐 3. Motor Prescriptivo y Expected Value Framework

El motor comercial no se limita a predecir si un cliente cancelará, sino que selecciona la acción de retención $a \in \mathcal{A}$ que maximiza el valor económico neto:

$$\mathbb{E}[\text{Net Value}(a, x)] = \underbrace{\hat{p}(x) \cdot \tau(a, x) \cdot \text{CLV}(x)}_{\text{Ingresos protegidos ponderados por uplift}} - \underbrace{C(a)}_{\text{Coste de la acción}}$$

Donde:
* $\hat{p}(x)$: Probabilidad de cancelación calibrada emitida por el ensamble.
* $\tau(a, x)$: *Uplift* o efecto heterogéneo de tratamiento de la oferta (e.g., asistencia técnica si hubo llamadas caídas, bonificación digital si el CLV es medio).
* $\text{CLV}(x)$: Valor de vida proyectado del cliente.
* $C(a)$: Coste directo de la intervención.

### Catálogo de Acciones y Cuadrantes Estratégicos

| Cuadrante | Rango de Riesgo / CLV | Acción Prescriptiva Óptima | Canal de Contacto | Coste | Uplift Base |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Q1: White-Glove VIP** | Riesgo $\ge 40\%$ & $\text{CLV} \ge \text{Mediana}$ | **Gestor Senior + Oferta Exclusiva 20%** | Llamada comercial VIP | $35 USD | $48\%$ |
| **Q2: Retención Digital** | Riesgo $\ge 40\%$ & $\text{CLV} < \text{Mediana}$ | **Bono Digital App (+30GB / Streaming)** | Notificación Push / SMS | $10 USD | $26\%$ |
| **Q3: Fidelización Orgánica** | Riesgo $< 40\%$ & $\text{CLV} \ge \text{Mediana}$ | **Reconocimiento de Lealtad (Sin Descuento)** | Correo de agradecimiento | $1 USD | $8\%$ |
| **Q4: Monitoreo Pasivo** | Riesgo $< 40\%$ & $\text{CLV} < \text{Mediana}$ | **Monitoreo Pasivo (Sin Acción)** | Ninguno | $0 USD | $0\%$ |
| **Especial: Falla Técnica** | Reclamos $> 0$ o Caídas $\ge 4\%$ | **Despacho Técnico & Cambio de Router Wi-Fi 6** | Despacho a domicilio | $45 USD | $55\%$ |

---

## 📊 4. Benchmark Algorítmico Exhaustivo y Validación Holdout

El proyecto audita de forma estricta y reproducible **7 familias de algoritmos** sobre el conjunto holdout de prueba ($N = 1.409$ clientes) evaluadas en 17 métricas de negocio, calibración probabilística y eficiencia MLOps:

| Algoritmo | Familia Teórica | ROC-AUC | PR-AUC | Brier Score (↓) | Accuracy | Macro F1 | Lift @10% | Latencia (µs) | Memoria (KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** | Gradient Boosting (Oblivious) | **0.9920** | **0.9800** | 0.0329 | **0.9560** | **0.9446** | **3.77x** | 8.4 µs | 116.5 KB |
| **Logistic Regression $L_2$** | Linear Regularized | 0.9919 | 0.9810 | 0.0342 | 0.9510 | 0.9384 | 3.77x | **3.5 µs** | **2.8 KB** |
| **XGBoost** | Gradient Boosting (Exact) | 0.9906 | 0.9772 | 0.0348 | 0.9510 | 0.9382 | 3.77x | 12.9 µs | 350.2 KB |
| **Champion Calibrated LGBM 🏆** | Isotonic Ensemble | 0.9900 | 0.9762 | **0.0327** | 0.9539 | 0.9403 | 3.77x | 27.1 µs | 1,805.3 KB |
| **Random Forest** | Bagging Ensemble | 0.9898 | 0.9741 | 0.0415 | 0.9524 | 0.9398 | 3.77x | 66.7 µs | 4,975.0 KB |
| **LightGBM** | Gradient Boosting (GOSS) | 0.9894 | 0.9756 | 0.0342 | 0.9503 | 0.9357 | 3.77x | 7.3 µs | 608.1 KB |
| **Extra Trees** | Randomized Trees | 0.9833 | 0.9627 | 0.0556 | 0.9446 | 0.9296 | 3.77x | 39.0 µs | 6,569.8 KB |

> 📘 **Reporte Canónico Completo:** Consulte el informe detallado en [MODEL_BENCHMARKING_REPORT.md](reports/MODEL_BENCHMARKING_REPORT.md) y la infografía en [model_benchmarking_comparison.png](reports/figures/model_benchmarking_comparison.png).

### Modelado Multi-Horizonte Temporal (XGBoost Calibrado)
* **XGBoost 30 Días:** ROC-AUC: **0.8716** | Lift @ Top 10%: **3.86x** | Brier Score: 0.0382
* **XGBoost 60 Días:** ROC-AUC: **0.9163** | Lift @ Top 10%: **4.46x** | Brier Score: 0.0710
* **XGBoost 90 Días:** ROC-AUC: **0.9435** | Lift @ Top 10%: **3.89x** | Brier Score: 0.0890

### Impacto Financiero en el Test Set ($N = 1.409$)
* 💰 **Ingresos Recurrentes Protegidos Proyectados:** **$140.174,34 USD**
* 📉 **Coste Total de Campañas de Retención:** **$17.022,00 USD**
* 💎 **Valor Neto Esperado (Beneficio Puro):** **$123.152,34 USD**
* 🚀 **Retorno de Inversión (ROI Proyectado):** **723.5%**

---

## ⏳ 5. Análisis de Supervivencia (Survival Analysis)

* **Mediana Global de Permanencia del Cliente:** **108.0 meses** ($\sim 9$ años de ciclo de vida).
* **Contraste Log-Rank (Contratos Mensuales vs. Plazo Fijo):**
  $$\chi^2 = 1.876,25, \quad p\text{-valor} = 0.0000 \implies \text{Diferencia Altamente Significativa}$$
  Los contratos de 1 y 2 años actúan como fuerte ancla de permanencia, reduciendo el riesgo instantáneo en más de un 65%.
* **Modelo Paramétrico de Weibull:** Parámetro de forma $\gamma = 1.616$ ($\gamma > 1$ indica riesgo creciente en los primeros meses si no se estabiliza la calidad del servicio).

---

## 🚀 6. Guía de Ejecución Rápida

### Requisitos Previos
* Python 3.11+
* Dependencias fijadas en `requirements.txt`

### 1. Ejecución del Pipeline de Entrenamiento y Modelado
Entrena todos los modelos, calibra probabilidades, ajusta el motor de supervivencia, evalúa métricas y exporta los datos para Tableau:
```bash
python scripts/train.py
# o también: python scripts/train_and_evaluate.py
```

### 2. Ejecución de la Suite de Benchmarking Algorítmico (7 Modelos)
Compara rigurosamente 7 algoritmos en 17 métricas, genera infografías y reportes:
```bash
python scripts/benchmark_models.py
# o evaluación rápida: python scripts/evaluate.py --benchmark
```

### 3. Ejecución de Campaña Prescriptiva y Monitoreo de Drift
```bash
# Simular ejecución de campaña comercial y asignación presupuestaria
python scripts/run_prescriptive_campaign.py

# Monitorear estabilidad de datos en producción (PSI + KS 2-Sample)
python scripts/monitor_production_drift.py
```

### 4. Lanzar el Cockpit Interactivo en Streamlit
Inicia el cuadro de mando ejecutivo con matriz de confusión y benchmarking (Puerto 8501):
```bash
streamlit run dashboards/streamlit_app.py
```

### 5. Lanzar la API REST de Inferencia en FastAPI
Inicia el microservicio asíncrono en FastAPI (Puerto 8000):
```bash
python scripts/serve.py
# o uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
* **Swagger UI:** `http://localhost:8000/docs`
* **Health Check:** `http://localhost:8000/health`
* **Métricas de Modelos:** `http://localhost:8000/metrics`
* **Inferencia en Tiempo Real:** `POST http://localhost:8000/predict/realtime`

### 6. Ejecutar la Suite de Pruebas Unitarias
```bash
python -m pytest tests/test_pipeline.py -v
```

### 7. Integración con Tableau
El pipeline genera automáticamente el archivo listo para importar en Tableau Desktop / Server:
```
data/processed/tableau_churn_executive_export.csv
```

---

## 📁 7. Estructura Organizada del Proyecto

```
experiments/telco_churn_intelligence/
├── dashboards/
│   └── streamlit_app.py              # Cockpit interactivo con 6 pestañas analíticas
├── data/
│   ├── raw/                          # Dataset base Telco Customer Churn (7,043 registros)
│   ├── processed/                    # Dataset enriquecido con telemetría y exportación Tableau
│   └── inference_logs/               # Inference Store Parquet persistente para auditoría y drift
├── models/                           # Artefactos serializados joblib y JSON de métricas
│   ├── champion_churn_model.joblib   # Champion Calibrated LightGBM (Isotonic PAVA)
│   ├── champion_discriminative_catboost.joblib # Champion Discriminativo CatBoost
│   ├── multi_horizon_models.joblib   # Modelos XGBoost 30d, 60d, 90d
│   ├── benchmarking_results.json     # Resultados del benchmark de 7 modelos
│   └── prescriptive_engine.joblib    # Motor financiero de asignación en 4 cuadrantes
├── notebooks/                        # Cuadernos analíticos precalculados de nivel Senior
│   ├── 01_telco_churn_masterclass_eda_and_outliers.ipynb   # Masterclass EDA, MCAR y Outliers
│   └── 02_eda_univariate_and_bivariate_analysis.ipynb      # Análisis Univariante y Bivariante
├── reports/                          # Informes ejecutivos canónicos e infografías
│   ├── EXECUTIVE_CHURN_INTELLIGENCE_REPORT.md             # Reporte ejecutivo estratégico
│   ├── MODEL_BENCHMARKING_REPORT.md                       # Informe técnico de benchmarking
│   └── figures/                      # Gráficas en alta resolución (DPI 300)
├── scripts/                          # Entrypoints ejecutables estandarizados
│   ├── benchmark_models.py           # Suite ejecutable de benchmarking de 7 modelos
│   ├── train.py                      # Master training CLI
│   ├── evaluate.py                   # Master evaluation & benchmark CLI
│   ├── train_and_evaluate.py         # Pipeline integral de entrenamiento y evaluación
│   ├── run_prescriptive_campaign.py  # Ejecutor de campañas prescriptivas
│   ├── monitor_production_drift.py   # Auditor de estabilidad distribucional (PSI/KS)
│   └── serve.py                      # Launcher de microservicio FastAPI
├── src/                              # Código fuente modular y desacoplado
│   ├── api/                          # Endpoints FastAPI y schemas Pydantic
│   ├── data/                         # Data Contracts (Pandera), cleaner (MCAR) y enricher
│   │   ├── contracts.py              # TelcoRawCustomerSchema & TelcoEnrichedCustomerSchema
│   │   ├── cleaner.py                # Little's MCAR test e imputación
│   │   └── enricher.py               # Generador determinista de señales operacionales
│   ├── features/                     # TelcoFeatureEngineer Zero-Leakage con Winsorización
│   ├── models/                       # Clasificadores, calibradores, supervivencia y Causal Uplift
│   │   ├── causal_uplift.py          # T-Learner, X-Learner, arquetipos causales y AUUC
│   │   ├── churn_classifier.py       # MultiHorizonChurnClassifier (CatBoost + LightGBM PAVA)
│   │   ├── prescriptive_engine.py    # Expected Value Framework con salvaguardas causales
│   │   └── survival_engine.py        # Kaplan-Meier y Weibull AFT
│   └── monitoring/                   # Detector de data drift (PSI y KS) e Inference Store
│       ├── drift_detector.py         # Cálculo de Population Stability Index y KS 2-Sample
│       └── inference_store.py        # Almacén asíncrono con BackgroundTasks y persistencia Parquet
└── tests/
    └── test_pipeline.py              # Suite de 9 tests unitarios e integración (100% pass)
```

