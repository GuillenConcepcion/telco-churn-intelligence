"""Pydantic schemas for Telco Churn Intelligence REST API.

Validación estricta de contratos de datos para inferencia en tiempo real y batch,
soportando arquitectura Dual Champion (CatBoost discriminativo + LightGBM prescriptivo).

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Esquema de entrada para auditoría de retención de un cliente."""
    customerID: Optional[str] = "CUST-TEST-001"
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = Field(8, ge=1, le=100, description="Antigüedad del contrato en meses")
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = Field(78.50, ge=10.0, le=200.0)
    TotalCharges: Optional[float] = 628.0
    support_tickets_30d: int = Field(2, ge=0, le=20)
    support_tickets_90d: int = Field(4, ge=0, le=40)
    dropped_calls_pct: float = Field(4.5, ge=0.0, le=50.0)
    data_usage_gb: float = Field(45.0, ge=0.0, le=1000.0)
    data_usage_trend_pct: float = Field(-32.0, ge=-100.0, le=200.0)
    payment_delay_days: int = Field(8, ge=0, le=90)
    payment_failures_count: int = Field(1, ge=0, le=10)
    clv_estimated: Optional[float] = Field(680.0, ge=0.0)


class RealtimeChurnResponse(BaseModel):
    """Respuesta prescriptiva y explicable en tiempo real bajo estrategia Dual Champion."""
    customer_id: str
    champion_strategy: str = Field("prescriptive", description="Estrategia seleccionada: prescriptive, discriminative, o dual")
    churn_prob_global: float = Field(..., description="Probabilidad de decisión utilizada por el sistema")
    prescriptive_calibrated_prob: float = Field(..., description="Probabilidad calibrada monótona PAVA (LightGBM)")
    discriminative_rank_score: Optional[float] = Field(None, description="Score ordinal de ranking para CRM (CatBoost)")
    triage_priority_tier: Optional[str] = Field(None, description="Prioridad operativa en CRM basada en CatBoost ranking")
    churn_prob_30d: float
    churn_prob_60d: float
    churn_prob_90d: float
    strategic_quadrant: str
    strategic_quadrant_label: str
    causal_archetype: Optional[str] = Field(None, description="Arquetipo causal: PERSUADABLE, SURE_THING, LOST_CAUSE, o SLEEPING_DOG")
    causal_archetype_label: Optional[str] = Field(None, description="Interpretación prescriptiva del arquetipo causal")
    causal_individual_uplift_pct: Optional[float] = Field(None, description="Efecto de tratamiento individualizado CATE (% de reducción de fuga)")
    recommended_action_name: str
    action_cost_usd: float
    expected_saved_revenue_usd: float
    expected_net_value_usd: float
    expected_roi_pct: float
    top_risk_drivers: List[Dict[str, Any]]
    top_protective_factors: List[Dict[str, Any]]
    status: str = "success"



class BatchChurnRequest(BaseModel):
    """Payload de entrada para evaluación masiva de cartera."""
    customers: List[CustomerFeatures]


class BatchChurnResponse(BaseModel):
    total_customers_evaluated: int
    champion_strategy: str
    total_revenue_protected_usd: float
    total_campaign_cost_usd: float
    net_value_usd: float
    overall_roi_pct: float
    results: List[RealtimeChurnResponse]


class ChampionModelSpec(BaseModel):
    """Especificación técnica de un modelo campeón."""
    name: str
    role: str
    family: str
    roc_auc: float
    pr_auc: float
    brier_score: float
    lift_top_10pct: float
    latency_us: float
    model_size_kb: float
    primary_use_case: str


class DualChampionArchitectureResponse(BaseModel):
    """Metadatos de la arquitectura Dual Champion en producción."""
    framework: str = "Odysseus Predictive MLOps Framework"
    lead_architect: str = "Guillén Concepción"
    strategy_summary: str
    discriminative_champion: ChampionModelSpec
    prescriptive_champion: ChampionModelSpec
