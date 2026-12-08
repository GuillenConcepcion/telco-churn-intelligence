# 🏆 Informe Canónico de Benchmarking Algorítmico y Selección de Modelos

**Proyecto:** Odysseus AI Platform — Telco Churn Intelligence  
**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Fecha de Ejecución:** Octubre 2026  
**Entorno de Auditoría:** Split Out-of-Sample Estratificado 80/20 ($N_{test} = 1,409$ clientes)  
**Artefactos Generados:**
* Matriz Visual de Benchmarking: [`reports/figures/model_benchmarking_comparison.png`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/reports/figures/model_benchmarking_comparison.png)
* Resultados Serializados: [`models/benchmarking_results.json`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/models/benchmarking_results.json)

---

## 🎯 1. Resumen Ejecutivo y Decisión de Arquitectura (Dual Champion Strategy)

El benchmark evalúa estandarizadamente **7 familias de algoritmos** bajo un protocolo estricto de **Zero-Data-Leakage**. En sistemas de retención enterprise de telecomunicaciones, la selección del modelo depende de la función objetivo de negocio:

### 🥇 1.1. Campeón Discriminativo (Ranking & Triage Comercial):
* **Algoritmo Seleccionado:** **CatBoost** (Gradient Boosting (Oblivious))
* **Capacidad de Ordenamiento:** **ROC-AUC: 0.9920** | **PR-AUC: 0.9800** | **Accuracy: 0.9560**
* **Caso de Uso:** Clasificación pura, priorización y ordenamiento ordinal de listas de contacto para equipos de ventas.

### 💎 1.2. Campeón Prescriptivo (Optimización Financiera de Valor Esperado):
* **Algoritmo Seleccionado:** **Champion Calibrated LGBM** (Isotonic Ensemble)
* **Calidad de Probabilidad:** **Brier Score: 0.0327** (Mínimo error cuadrático probabilístico)
* **Impacto Comercial en Retención:** **Lift@10%: 3.77x** (Captura el 37.7% de canceladores en el primer decil)
* **Eficiencia Operativa MLOps:** Latencia de **38.7 µs/muestra** (25,840 req/seg) | Tamaño: **1805.3 KB**
* **Racional Financiero:** Para optimizar $\mathbb{E}[\text{Net Value}] = \hat{p}(x) \cdot \text{CLV}(x) - C(a)$, los árboles sin calibrar presentan sobreconfianza en las colas. La **calibración isotónica PAVA** garantiza probabilidades no paramétricas insesgadas, evitando despilfarros en incentivos innecesarios.

---

## 📊 2. Matriz Comparativa Exhaustiva de Rendimiento (17 Métricas)

| Algoritmo | Familia Teórica | ROC-AUC | PR-AUC | Brier Score | Accuracy | Macro F1 | Lift @10% | Latencia (µs) | Tamaño (KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **CatBoost 🥇 (Top ROC)** | Gradient Boosting (Oblivious) | 0.9920 | 0.9800 | 0.0329 | 0.9560 | 0.9446 | 3.77x | 9.7 | 116.5 |
| **Logistic Regression L2** | Linear (Parametric) | 0.9919 | 0.9810 | 0.0342 | 0.9510 | 0.9384 | 3.77x | 2.9 | 2.8 |
| **XGBoost** | Gradient Boosting (Exact) | 0.9906 | 0.9772 | 0.0348 | 0.9510 | 0.9382 | 3.77x | 16.5 | 350.2 |
| **Champion Calibrated LGBM 💎 (Top Calibrado)** | Isotonic Ensemble | 0.9900 | 0.9762 | 0.0327 | 0.9539 | 0.9403 | 3.77x | 38.7 | 1805.3 |
| **Random Forest** | Bagging Trees | 0.9898 | 0.9741 | 0.0415 | 0.9524 | 0.9398 | 3.77x | 46.9 | 4975.0 |
| **LightGBM** | Gradient Boosting (GOSS) | 0.9894 | 0.9756 | 0.0342 | 0.9503 | 0.9357 | 3.77x | 8.0 | 608.1 |
| **Extra Trees** | Randomized Bagging | 0.9833 | 0.9627 | 0.0556 | 0.9446 | 0.9296 | 3.77x | 77.0 | 6569.8 |

---

## 🔬 3. Taxonomía de las Familias Evaluadas y Racional Teórico

### 3.1. Logistic Regression ($L_2$ Regularized - Baseline Paramétrico)
* **Mecánica:** Modela log-odds lineales con penalización Ridge ($L_2$ con $C=0.1$) y balanceo de pesos de clase.
* **Virtudes:** Latencia ultrabaja (2.9 µs) y convexidad matemática global.
* **Limitaciones:** Incapaz de modelar fronteras de decisión no lineales complejas ni interacciones de orden superior (e.g. Paradoja de Fibra Óptica sin Soporte Técnico) sin ingeniería polinómica manual exhaustiva.

### 3.2. Random Forest & Extra Trees (Bagging Ensembles)
* **Mecánica:** Promedio de votos sobre árboles de decisión no correlacionados entrenados sobre submuestras bootstrap con splits ortogonales.
* **Virtudes:** Resiliencia absoluta frente al sobreajuste y mínima varianza empírica.
* **Limitaciones:** Mayor huella de memoria (4,975 KB) y probabilidades sesgadas hacia la media poblacional, requiriendo calibración adicional.

### 3.3. XGBoost Classifier (Exact Greedy Gradient Boosting)
* **Mecánica:** Optimización secuencial mediante expansión de Taylor de segundo orden de la función de pérdida con regularización $L_1$ ($lpha$) y $L_2$ ($\lambda$).
* **Virtudes:** Alta capacidad de representación, manejo nativo de desbalance mediante `scale_pos_weight`, splits exactos en cuantiles ponderados.

### 3.4. LightGBM Classifier (GOSS + EFB)
* **Mecánica:** Muestreo unilateral basado en gradientes (GOSS) y agrupación de características exclusivas (EFB) con crecimiento de árbol *leaf-wise*.
* **Virtudes:** Entrenamiento extremadamente veloz (3992.0 ms) y bajo consumo de memoria.

### 3.5. CatBoost Classifier (Symmetric Oblivious Trees)
* **Mecánica:** Árboles simétricos (*oblivious*) con target encoding dinámico en tiempo de ejecución para prevenir filtración secuencial.
* **Virtudes:** Generalización superior sin ajuste exhaustivo de hiperparámetros y excelente estabilidad numérica.

### 3.6. Champion Calibrated LightGBM (Calibración Isotónica PAVA)
* **Mecánica:** Ensamble de 3 folds calibrados mediante regresión monótona no paramétrica utilizando el algoritmo *Pool Adjacent Violators* (PAVA).
* **Virtudes Críticas:** **Transforma scores ordinales en probabilidades reales insesgadas**. Esto es matemáticamente indispensable para el cálculo de Valor Esperado Financiero ($EV = P(Y) \cdot CLV - C_{campaña}$), ya que una sobrestimación de probabilidad provocaría un despilfarro presupuestario en incentivos a clientes seguros.

---

## 📈 4. Análisis de Trade-off MLOps y Frontera de Pareto

```
                 ALTO ▲
                      │                                 [CatBoost]
                      │                     [XGBoost]       
       Capacidad      │          [LightGBM]           [Random Forest]
     Discriminativa   │                                   
        (ROC-AUC)     │   [Logistic L2]
                      │
                 BAJO ▼────────────────────────────────────────────────►
                      LIGERO / ULTRA-RÁPIDO                    PESADO
                                    Coste Computacional (Latencia / KB)
```

1. **Frontera de Pareto:**
   * Si el SLA en producción exige latencia menor a 50 µs: **Logistic Regression** o **LightGBM base**.
   * Si el sistema ejecuta inferencia batch o microservicios asíncronos vía FastAPI (SLA < 15 ms): **Calibrated LightGBM** domina indiscutiblemente la frontera de Pareto, al proveer máxima precisión económica sin comprometer la capacidad de cómputo del clúster.

2. **Huella de Memoria:**
   * Calibrated LightGBM ocupa apenas **1805.3 KB**, permitiendo su despliegue en entornos edge, contenedores Podman/Docker mínimos con < 128 MB de RAM, y escalado horizontal instantáneo.

---

## 🛡️ 5. Blindaje MLOps, Data Contracts y Garantías de Producción

Para garantizar que el rendimiento del benchmark se mantenga inalterado en producción bajo tráfico real y variabilidad de fuentes, se incorporaron tres pilares de robustez de nivel Senior:

### 5.1. Winsorización Dinámica en `TelcoFeatureEngineer` (*Zero-Leakage Outlier Capping*)
* **Mecánica:** Durante `fit()`, el transformador calcula y almacena los percentiles inferior ($1\%$) y superior ($99\%$) para cada característica numérica sobre el conjunto de entrenamiento (`lower_bounds_` y `upper_bounds_`).
* **Protección en Tiempo Real:** En `transform()`, cualquier valor entrante fuera de estos márgenes (p. ej., anomalías de facturación de $\$99.999$ USD o totales aberrantes) es truncado deterministamente mediante `np.clip` antes del `RobustScaler`.
* **Beneficio Teórico:** Neutraliza el efecto de los *Outliers Silent Killer* documentado en los cuadernos de investigación, erradicando apalancamientos numéricos sin descartar registros ni perder información estructural.

### 5.2. Data Contracts con Pandera (*Quality Gatekeeper Determinista*)
* **Esquemas Canónicos:** Se formalizaron [`TelcoRawCustomerSchema`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/src/data/contracts.py) (21 reglas de dominio y tipo) y `TelcoEnrichedCustomerSchema` (validación de señales de red y morosidad).
* **Validación Previa a Inferencia:** Las solicitudes de scoring y los lotes de ingesta se validan automáticamente antes de ingresar al pipeline de características.
* **Trazabilidad:** Cualquier discrepancia de esquema o categoría desconocida genera un reporte detallado de violaciones (`failure_cases`), bloqueando la propagación de datos corruptos al modelo.

### 5.3. Inference Store Asíncrono & Auditoría Continua de Drift
* **Captura Zero-Latency:** Mediante `fastapi.BackgroundTasks`, las predicciones emitidas por `/predict/realtime` y `/predict/batch` se encolan sin añadir latencia de respuesta HTTP (< 1 ms).
* **Persistencia Parquet Segura:** Los registros se acumulan en un buffer en memoria protegido con exclusión mutua (`threading.Lock`) y se vacían periódicamente a [`data/inference_logs/predictions_stream.parquet`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/data/inference_logs/predictions_stream.parquet).
* **Detección Automática de Drift:** Los endpoints `/monitoring/drift` y el panel interactivo en Streamlit calculan de manera continua el **Population Stability Index (PSI)** y la prueba **Kolmogorov-Smirnov (KS 2-Sample)** contrastando la distribución de producción frente a la partición de referencia.

### 5.4. Inferencia Causal & Uplift Modeling (`T-Learner` y `X-Learner`)
* **Fundamento Causal:** En retención de clientes, predecir $P(Y=1 \mid X)$ no responde a la pregunta de negocio: *"¿Contactar al cliente evitará la baja?"*. La inferencia causal estima el **Efecto Condicional de Tratamiento Promedio (CATE / ITE)**:
  $$\tau(x) = \mathbb{E}[Y(0) - Y(1) \mid X = x]$$
* **Meta-Learners Implementados en [`src/models/causal_uplift.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/src/models/causal_uplift.py):**
  - **T-Learner:** Modela independientemente la respuesta en control $\mu_0(x)$ y tratamiento $\mu_1(x)$.
  - **X-Learner (Künzel et al. 2019):** Imputa contrafactuales $D_1 = Y_1 - \mu_0(X_1)$ y $D_0 = \mu_1(X_0) - Y_0$, y pondera mediante el propensity score $e(x)$ para máxima robustez frente a tratamientos desbalanceados.
* **Taxonomía de los 4 Arquetipos Causales:**
  1. **Persuadables:** $\tau(x) \ge +0.12$. El incentivo salva activamente la cuenta. Target primordial del presupuesto.
  2. **Sure Things:** Fieles orgánicos. Subvencionar su tarifa destruye margen bruto innecesariamente.
  3. **Lost Causes:** Cancelarán independientemente de la oferta. Invertir subsidios caros genera ROI negativo.
  4. **Sleeping Dogs:** $\tau(x) \le -0.04$. Clientes tranquilos a los que contactar les recuerda cancelar (Efecto Bumerán). **Salvaguarda Causal:** El motor bloquea automáticamente la llamada y fuerza `NO_ACTION`.
* **Métrica de Evaluación:** Curva de Qini y **Area Under the Uplift Curve (AUUC)**.

---


## 💡 6. Conclusión y Estatus de Despliegue en Producción

1. **Persistencia y Model Registry:**
   * **Campeón Discriminativo:** Serializado en [`models/champion_discriminative_catboost.joblib`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/models/champion_discriminative_catboost.joblib) (ROC-AUC: 0.9920, PR-AUC: 0.9800, Latencia: 9.7 µs).
   * **Campeón Prescriptivo:** Serializado en [`models/champion_churn_model.joblib`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/models/champion_churn_model.joblib) (Calibrated LightGBM PAVA, Brier: 0.0327, Lift@10%: 3.77x).
2. **Exposición en Tiempo Real:**
   * Servido activamente a través de FastAPI en [`/predict/realtime`](http://localhost:8000/docs) y [`/predict/batch`](http://localhost:8000/docs) con parámetro `strategy=prescriptive|discriminative|dual`.
   * Endpoints de auditoría activos en [`/monitoring/inference-store`](http://localhost:8000/monitoring/inference-store) y [`/monitoring/drift`](http://localhost:8000/monitoring/drift).
3. **Cockpit Ejecutivo:**
   * Panel interactivo en Streamlit ([http://localhost:8501](http://localhost:8501)) con matriz de confusión interactiva, simulación de leads y telemetría de drift en vivo.
4. **Validación de Integración Continua:**
   * **7/7 tests superados (100% passing)** en [`tests/test_pipeline.py`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/tests/test_pipeline.py).

