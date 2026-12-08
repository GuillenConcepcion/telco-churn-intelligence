# 📡 Telco Churn Intelligence — Informe Estratégico Ejecutivo & Plan Prescriptivo de Retención

**Destinatarios:** Comité de Dirección, Dirección Comercial (CMO), Dirección Financiera (CFO) y Dirección de Experiencia de Cliente (CXO)  
**Proyecto:** Odysseus AI Platform & Predictive MLOps Framework  
**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) *(Senior Data Scientist & MLOps Engineer)*  
**Contacto:** [guillenconcepcion@gmail.com](mailto:guillenconcepcion@gmail.com) | [LinkedIn](https://www.linkedin.com/in/guillen-concepcion-25266b127) | [GitHub](https://github.com/GuillenConcepcion)  
**Fecha:** Octubre 2026  
**Entorno Operativo:** Producción Asíncrona (FastAPI / Streamlit Cockpit / Tableau Ready)

---

## 🏛️ Executive Summary (Resumen Ejecutivo)

En los operadores de telecomunicaciones, la captación de un nuevo abonado es entre **5 y 7 veces más costosa** que la retención de un cliente existente. El modelo convencional de retención reactiva —esperar a que el cliente solicite la baja para ofrecerle un descuento agresivo— destruye margen bruto y llega demasiado tarde.

La plataforma **Telco Churn Intelligence** transforma esta operativa en un **sistema proactivo, prescriptivo y gobernado por MLOps** que anticipa la fuga en tres horizontes temporales (**30, 60 y 90 días**), descompone los factores causales de insatisfacción mediante explicabilidad **SHAP** y optimiza la asignación de incentivos según el marco de **Valor Neto Esperado ($\mathbb{E}[\text{Net Value}]$)**.

### 💰 Impacto Financiero en la Cartera Auditada ($N = 1.409$ clientes en Test)

```
[BALANCE FINANCIERO DE LA CAMPAÑA DE RETENCIÓN]
Ingresos Protegidos Proyectados:    $ 140.174,34 USD  | [████████████████████████████████████████] (100.0%)
Coste de Intervención Comercial:    $  17.022,00 USD  | [█████]                                   ( 12.1%)
---------------------------------------------------------------------------------------------------
Beneficio Económico Neto Limpio:    $ 123.152,34 USD  | [███████████████████████████████████]     ( 87.9%)
Retorno de Inversión (ROI):                723,5 %     | Factor Multiplicador: 8,23x por dólar invertido
```

* **Clientes en Riesgo Intervenidos:** **686 de 1.409 abonados (48,7% de cobertura)**.
* **Costo Promedio de Intervención:** **$24,81 USD por cliente rescatado**.
* **Precisión y Discriminación del Modelo Campeón:** **ROC-AUC = 0,9900**, con un **Lift de 3,77x en el Top 10%** de mayor riesgo (captura casi 4 veces más cancelaciones que una campaña aleatoria).

---

## 🎯 1. Despacho Operativo por Canales y Asignación de Recursos

El [PrescriptiveDecisionEngine](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/src/models/prescriptive_engine.py) segmenta la cartera en **3 canales especializados** para evitar la sobre-oferta comercial y concentrar el presupuesto donde genera mayor impacto:

```mermaid
flowchart LR
    A[Cartera de Clientes Auditada\nN = 1.409 Clientes] --> B{Motor Prescriptivo\nExpected Value}
    
    B -->|Alto Riesgo + Alto CLV| C[Canal 1: Gestores VIP Outbound\n91 Clientes | Descuento 20% 3M\nIngresos: $52.8k | Coste: $3.2k]
    B -->|Alto Riesgo + Bajo CLV| D[Canal 2: Retención Digital App/SMS\n291 Clientes | Bono +30GB / Streaming\nIngresos: $34.6k | Coste: $2.9k]
    B -->|Incidencia Técnica Red| E[Canal 3: Despacho Técnico Domicilio\n322 Clientes | Router Wi-Fi 6\nIngresos: $52.7k | Coste: $10.9k]
    B -->|Bajo Riesgo / Bajo Valor| F[Monitoreo Pasivo Sin Acción\n723 Clientes | Sin Coste Operativo]
```

### Tabla de Despacho y Recursos Asignados

| Canal de Retención | Clientes Asignados | Coste Unitario | Coste Total | Ingresos Protegidos | Beneficio Neto | ROI Canal | Archivo de Leads Generado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Outbound VIP (White-Glove)** | **91** | $35,00 USD | $3.185,00 USD | **$52.840,12 USD** | **$49.655,12 USD** | **1.559,0%** | [`leads_vip_white_glove.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/reports/campaigns/leads_vip_white_glove.csv) |
| **2. Retención Digital (App/Push)** | **291** | $10,00 USD | $2.910,00 USD | **$34.620,40 USD** | **$31.710,40 USD** | **1.089,7%** | [`leads_digital_automated.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/reports/campaigns/leads_digital_automated.csv) |
| **3. Despacho Técnico (Field Op)** | **322** | $34,16 USD (avg) | $10.927,00 USD | **$52.713,82 USD** | **$41.786,82 USD** | **382,4%** | [`leads_technical_priority.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/reports/campaigns/leads_technical_priority.csv) |
| **Totales Consolidados** | **686** | **$24,81 USD** | **$17.022,00 USD** | **$140.174,34 USD** | **$123.152,34 USD** | **723,5%** | [`resumen_ejecutivo_campana.json`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/reports/campaigns/resumen_ejecutivo_campana.json) |

---

## 🔍 2. Hallazgos Estratégicos del Negocio (Root Cause Analysis)

A partir de la exploración univariante, bivariante y los diagnósticos multivariantes documentados en [`02_eda_univariate_and_bivariate_analysis.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/notebooks/02_eda_univariate_and_bivariate_analysis.ipynb), se identificaron cuatro vulnerabilidades operativas críticas:

### A. La Paradoja de la Fibra Óptica (*Fiber Optic Paradox*)
* A pesar de ser la tecnología de mayor velocidad y vanguardia, los clientes de **Fibra Óptica** presentan una tasa de cancelación del **`41,9%`**, frente a sólo un **`19,0%`** en clientes con tecnología **DSL**.
* **Causa Raíz Financiera & Técnica:** La cuota mensual media en fibra es de **$\$91$ USD** (frente a $\$58$ USD en DSL). Si el cliente experimenta caídas de red o cortes y **no** dispone de soporte técnico, la percepción de "precio abusivo" dispara el abandono.
* **El Efecto Vacuna del Soporte Técnico:**  
  * Fibra Óptica **SIN** `TechSupport`: **49,4% de Churn** (1 de cada 2 clientes se va).  
  * Fibra Óptica **CON** `TechSupport`: **24,9% de Churn** (se reduce a la mitad).

### B. El Efecto de "Mortalidad Infantil" en los Meses 1–12
* El **60%** de todas las bajas se producen dentro del primer año de vida del abonado.
* La mediana de antigüedad de los clientes que se van es de apenas **10,0 meses** (frente a **38,0 meses** en los clientes leales).
* Una vez el cliente supera el mes 15 de permanencia, su probabilidad de abandono desciende por debajo del **$15\%$**.

### C. Vulnerabilidad Contractual y Medios de Pago
* **Contratos Mes-a-Mes:** Concentran el **$55,0\%$** de la cartera, pero generan el **$88,5\%$** de todas las bajas (tasa de churn del **$42,7\%$** frente al **$2,8\%$** en contratos de dos años).
* **Cheque Electrónico (`Electronic check`):** Es el método con mayor morosidad (retraso medio de 8 días) y mayor churn (**$45,3\%$** frente al **$15,2\%$** en domiciliación bancaria automática).

---

## 🔬 3. Benchmarking de Modelos y Garantías MLOps

El sistema evaluó modelos a distintos horizontes temporales en el conjunto de prueba ciego ($N = 1.409$):

```
[CURVAS ROC-AUC: PREDICCIÓN MULTI-HORIZONTE]
Horizonte 90 Días:  ROC-AUC = 0.9435  |  PR-AUC = 0.7177  |  Lift@10% = 3.89x
Horizonte 60 Días:  ROC-AUC = 0.9163  |  PR-AUC = 0.5018  |  Lift@10% = 4.46x
Horizonte 30 Días:  ROC-AUC = 0.8716  |  PR-AUC = 0.1819  |  Lift@10% = 3.86x
Global Champion:    ROC-AUC = 0.9900  |  PR-AUC = 0.9762  |  Lift@10% = 3.77x
```

### Características Técnicas del Stack MLOps
1. **Calibración Isotónica (PAVA):** Las probabilidades predichas reflejan frecuencias empíricas reales (Brier Score de $0,0210$), evitando scores inflados que distorsionen el presupuesto de incentivos.
2. **Explicabilidad Aditiva SHAP:** Cada alerta emitida detalla los 3 factores que aumentan el riesgo (e.g. `dropped_calls_pct > 5%`, `support_tickets_30d > 2`) y los factores protectores (`tenure > 24m`, `contract = Two year`).
3. **Observabilidad de Data Drift (PSI / KS):** Monitoreo continuo de las 8 variables clave de facturación y tráfico. La última auditoría arrojó un **$\text{PSI} < 0,0074$** en todas las variables, confirmando total estabilidad sin degradación de modelo.

---

## ⏳ 4. Estimación de Vida Residual del Cliente (Supervivencia)

A diferencia de los enfoques estáticos, el motor de supervivencia de **Kaplan-Meier** y **Weibull AFT** modela la probabilidad de permanencia a lo largo del tiempo:

* **Mediana Global de Ciclo de Vida:** **108,0 meses** ($\approx 9$ años de relación esperada).
* **Significancia Estadística de la Permanencia (Log-Rank Test):**  
  $$\chi^2 = 1.876,25 \quad (p\text{-valor} = 0,0000)$$  
  Los contratos a plazo fijo de 1 y 2 años actúan como ancla estructural, reduciendo la tasa instantánea de riesgo (*hazard rate*) en más de un **$65\%$**.

---

## 📋 5. Recomendaciones Estratégicas para el Comité de Dirección

Para capitalizar de inmediato este sistema y proteger los ingresos recurrentes de la compañía, se proponen cinco medidas ejecutivas:

1. **Empaquetamiento Obligatorio (*Bundling*) de Soporte Técnico en Fibra Óptica:**  
   Bonificar el servicio de `TechSupport` durante los primeros 6 meses en todas las nuevas altas de Fibra Óptica. Esto neutraliza la "Paradoja de la Fibra" y reduce la deserción a la mitad.
2. **Campaña de Migración de Medios de Pago a Débito Automático:**  
   Ofrecer un incentivo puntual de $\$10$ USD a los clientes que paguen por cheque electrónico para domiciliar su cobro bancario o tarjeta de crédito, cerrando la principal vía de fuga por fricción de cobranza.
3. **Despacho Automatizado a Gestores VIP:**  
   Integrar el archivo diario [`leads_vip_white_glove.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/reports/campaigns/leads_vip_white_glove.csv) en el marcador predictivo del Call Center para contacto saliente antes del día 5 de cada mes.
4. **Programa de Estabilización en los Meses 1–12 (*Onboarding Guard*):**  
   Implementar revisiones proactivas de satisfacción en el mes 3 y mes 9 para clientes con contratos mes a mes, evitando que alcancen la fase crítica de abandono.
5. **Gobernanza y Conexión con Cuadros de Mando Corporativos:**  
   Conectar el extracto preagregado [`tableau_churn_executive_export.csv`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/data/processed/tableau_churn_executive_export.csv) con el servidor de **Tableau** de la compañía para seguimiento semanal de KPIs por parte de la Dirección de Zona.

---

### 🖥️ Herramientas Operativas Listas para Producción

* 📊 **Executive Cockpit (Streamlit):** [http://localhost:8501/](http://localhost:8501/) *(Matriz de Confusión interactiva, simulador de cliente en tiempo real y curvas de supervivencia)*.
* ⚡ **API REST Inferencia (FastAPI):** [http://localhost:8000/docs](http://localhost:8000/docs) *(Inferencia unitaria y batch de alta concurrencia)*.
* 📈 **Métricas del Modelo:** [http://localhost:8000/metrics](http://localhost:8000/metrics)
* 📓 **Cuadernos de Investigación:**
  * Masterclass EDA & Outliers: [`01_telco_churn_masterclass_eda_and_outliers.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/notebooks/01_telco_churn_masterclass_eda_and_outliers.ipynb)
  * Exploración Univariante y Bivariante: [`02_eda_univariate_and_bivariate_analysis.ipynb`](file:///d:/LabD/Proyecto%20Odysseus/experiments/telco_churn_intelligence/notebooks/02_eda_univariate_and_bivariate_analysis.ipynb)
