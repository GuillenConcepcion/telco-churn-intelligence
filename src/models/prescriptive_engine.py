"""Prescriptive Decision Engine for Telco Customer Retention.

Implementa el Expected Value Framework y optimización de ROI comercial:
E[Net Value(a, x)] = P(Churn | x) * Uplift(a, x) * CLV(x) - Cost(a)

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.models.causal_uplift import CausalCustomerArchetype, classify_causal_archetype

logger = logging.getLogger(__name__)


@dataclass
class RetentionAction:
    action_id: str
    name: str
    description: str
    cost_usd: float
    base_uplift: float  # Proporción de clientes rescatados sobre el total en riesgo


CATALOG_ACTIONS: Dict[str, RetentionAction] = {
    "VIP_WHITE_GLOVE": RetentionAction(
        action_id="VIP_WHITE_GLOVE",
        name="Gestor Senior + Oferta Exclusiva 20%",
        description="Contacto telefónico proactivo por gestor VIP y descuento del 20% durante 3 meses.",
        cost_usd=35.0,
        base_uplift=0.48,
    ),
    "TECH_PRIORITY_DISPATCH": RetentionAction(
        action_id="TECH_PRIORITY_DISPATCH",
        name="Despacho Técnico Prioritario & Sustitución de Router",
        description="Soporte técnico in situ o reemplazo gratuito de equipamiento Wi-Fi 6.",
        cost_usd=45.0,
        base_uplift=0.55,
    ),
    "TARIFF_OPTIMIZATION": RetentionAction(
        action_id="TARIFF_OPTIMIZATION",
        name="Ajuste Proactivo de Tarifa a Consumo Real",
        description="Recomendación de tarifa optimizada para reducir factura mensual sin pérdida de línea.",
        cost_usd=8.0,
        base_uplift=0.38,
    ),
    "DIGITAL_LOYALTY_PERK": RetentionAction(
        action_id="DIGITAL_LOYALTY_PERK",
        name="Bono Digital App (+30GB o Streaming 2 Meses)",
        description="Beneficio digital automatizado por notificación push o SMS sin coste de personal.",
        cost_usd=10.0,
        base_uplift=0.26,
    ),
    "ORGANIC_NURTURING": RetentionAction(
        action_id="ORGANIC_NURTURING",
        name="Fidelización Orgánica (Reconocimiento de Lealtad)",
        description="Agradecimiento por antigüedad y beneficios de club de fidelización sin descuento en cuota.",
        cost_usd=1.0,
        base_uplift=0.08,
    ),
    "NO_ACTION": RetentionAction(
        action_id="NO_ACTION",
        name="Sin Intervención Comercial",
        description="Monitoreo pasivo sin incurrir en costes de contacto ni de oferta.",
        cost_usd=0.0,
        base_uplift=0.0,
    ),
}


class PrescriptiveDecisionEngine:
    """Motor prescriptivo de asignación óptima de acciones de retención guiado por Causal Uplift."""

    def __init__(self, median_clv: float = 650.0, high_risk_threshold: float = 0.40):
        self.median_clv = median_clv
        self.high_risk_threshold = high_risk_threshold

    def calculate_action_uplift(self, action_id: str, row: Dict[str, Any], churn_prob: float = 0.5) -> float:
        """Modula el Individual Treatment Effect (CATE) según las características del cliente."""
        action = CATALOG_ACTIONS.get(action_id, CATALOG_ACTIONS["NO_ACTION"])
        if action_id == "NO_ACTION":
            return 0.0

        uplift = action.base_uplift

        # Detección Causal: Efecto Bumerán / Sleeping Dogs
        # Clientes fieles con contratos estables y 0 quejas que se molestan si se les contacta comercialmente
        tenure = float(row.get("tenure", 12))
        tickets = float(row.get("support_tickets_30d", 0))
        dropped = float(row.get("dropped_calls_pct", 0.0))
        contract = str(row.get("Contract", "Month-to-month"))

        if churn_prob < 0.20 and tenure >= 24 and contract in ["One year", "Two year"] and tickets == 0:
            if action_id in ["VIP_WHITE_GLOVE", "TARIFF_OPTIMIZATION"]:
                # Provoca re-evaluación del gasto: Efecto Bumerán
                return -0.06

        # Detección Causal: Causas Perdidas (Fricción irreversible)
        usage_drop = float(row.get("data_usage_trend_pct", 0.0))
        if dropped >= 10.0 and tickets >= 4 and usage_drop <= -40.0:
            return min(0.08, uplift * 0.20)  # Uplift colapsado: cancelará de todos modos

        # Detección Causal: Persuadables (Sensibilidad positiva a la solución de su fricción específica)
        if action_id == "TECH_PRIORITY_DISPATCH":
            if tickets > 0 or dropped >= 4.0:
                uplift = min(0.70, uplift * 1.35)
            else:
                uplift = 0.10  # Ineficaz si el problema no era técnico

        elif action_id == "TARIFF_OPTIMIZATION":
            monthly = float(row.get("MonthlyCharges", 50.0))
            if monthly > 75.0:
                uplift = min(0.60, uplift * 1.25)

        elif action_id == "VIP_WHITE_GLOVE":
            clv = float(row.get("clv_estimated", 500.0))
            if clv >= self.median_clv * 1.5:
                uplift = min(0.65, uplift * 1.20)

        return float(uplift)

    def evaluate_customer(self, customer_data: Dict[str, Any], churn_prob: float) -> Dict[str, Any]:
        """Calcula el valor esperado para todas las acciones con salvaguardas causales de arquetipo."""
        clv = float(customer_data.get("clv_estimated", 600.0))
        evaluations: List[Dict[str, Any]] = []

        for action_id, action in CATALOG_ACTIONS.items():
            if action_id == "NO_ACTION":
                expected_saved = 0.0
                net_value = 0.0
                roi_pct = 0.0
                eff_uplift = 0.0
            else:
                eff_uplift = self.calculate_action_uplift(action_id, customer_data, churn_prob)
                if eff_uplift <= 0.0:
                    expected_saved = 0.0
                    net_value = -action.cost_usd
                    roi_pct = -100.0
                else:
                    expected_saved = churn_prob * eff_uplift * clv
                    net_value = expected_saved - action.cost_usd
                    roi_pct = ((expected_saved - action.cost_usd) / max(0.01, action.cost_usd)) * 100.0

            evaluations.append({
                "action_id": action_id,
                "action_name": action.name,
                "description": action.description,
                "cost_usd": action.cost_usd,
                "effective_uplift": round(float(eff_uplift), 3),
                "expected_saved_revenue_usd": round(float(expected_saved), 2),
                "expected_net_value_usd": round(float(net_value), 2),
                "roi_percentage": round(float(roi_pct), 1),
            })

        # Ordenar por Net Value descendente
        evaluations.sort(key=lambda x: x["expected_net_value_usd"], reverse=True)
        best = evaluations[0]

        # Evaluación Causal Contrafactual para las acciones de retención
        active_evals = [e for e in evaluations if e["action_id"] != "NO_ACTION"]
        min_uplift = min((float(e["effective_uplift"]) for e in active_evals), default=0.0)
        max_uplift = max((float(e["effective_uplift"]) for e in active_evals), default=0.0)

        if min_uplift <= -0.04:
            # Efecto Bumerán / Sleeping Dog: La intervención proactiva desestabiliza la fidelidad del cliente
            top_uplift = min_uplift
            p_treated_counterfactual = float(np.clip(churn_prob - min_uplift, 0.01, 1.0))
            archetype = CausalCustomerArchetype.SLEEPING_DOG
            archetype_label = (
                "Efecto Bumerán (Sleeping Dog): Contactar al cliente aumenta su propensión de fuga. PROHIBIDO contactar."
            )
        else:
            top_uplift = max(0.0, max_uplift)
            p_treated_counterfactual = float(np.clip(churn_prob - top_uplift, 0.01, 1.0))
            archetype, archetype_label = classify_causal_archetype(
                p_control=churn_prob,
                p_treated=p_treated_counterfactual,
            )


        # Salvaguardas Causales en la Decisión Final:
        if archetype == CausalCustomerArchetype.SLEEPING_DOG:
            # PROHIBIDO contactar a perros dormidos
            best_action_id = "NO_ACTION"
            best_action_obj = CATALOG_ACTIONS["NO_ACTION"]
            quadrant = "Q4_PASSIVE_MONITORING"
            quadrant_label = "Prioridad 4: Monitoreo Pasivo (Sleeping Dog - Contacto Prohibido)"
            best["expected_saved_revenue_usd"] = 0.0
            best["expected_net_value_usd"] = 0.0
            best["roi_percentage"] = 0.0
        elif best["expected_net_value_usd"] <= 0.0 and churn_prob < self.high_risk_threshold:
            best_action_id = "NO_ACTION"
            best_action_obj = CATALOG_ACTIONS["NO_ACTION"]
            quadrant = "Q4_PASSIVE_MONITORING"
            quadrant_label = "Prioridad 4: Monitoreo Pasivo (Bajo Riesgo / Bajo Valor)"
        else:
            best_action_id = best["action_id"]
            best_action_obj = CATALOG_ACTIONS[best_action_id]
            is_high_risk = churn_prob >= self.high_risk_threshold
            is_high_clv = clv >= self.median_clv

            if is_high_risk and is_high_clv:
                quadrant = "Q1_WHITE_GLOVE_PRIORITY"
                quadrant_label = "Prioridad 1: White-Glove VIP (Alto Riesgo / Alto Valor)"
            elif is_high_risk and not is_high_clv:
                quadrant = "Q2_DIGITAL_AUTOMATED"
                quadrant_label = "Prioridad 2: Retención Automatizada Digital (Alto Riesgo / Bajo Valor)"
            elif not is_high_risk and is_high_clv:
                quadrant = "Q3_ORGANIC_NURTURING"
                quadrant_label = "Prioridad 3: Fidelización Orgánica (Bajo Riesgo / Alto Valor)"
            else:
                quadrant = "Q4_PASSIVE_MONITORING"
                quadrant_label = "Prioridad 4: Monitoreo Pasivo (Bajo Riesgo / Bajo Valor)"

        return {
            "recommended_action_id": best_action_id,
            "recommended_action_name": best_action_obj.name,
            "recommended_action_description": best_action_obj.description,
            "cost_usd": best_action_obj.cost_usd,
            "expected_saved_revenue_usd": best["expected_saved_revenue_usd"],
            "expected_net_value_usd": best["expected_net_value_usd"],
            "expected_roi_pct": best["roi_percentage"],
            "strategic_quadrant": quadrant,
            "strategic_quadrant_label": quadrant_label,
            "causal_archetype": archetype.value,
            "causal_archetype_label": archetype_label,
            "causal_individual_uplift_pct": round(float(top_uplift * 100.0), 1),
            "counterfactual_churn_prob_treated": round(float(p_treated_counterfactual), 4),
            "all_action_options": evaluations,
        }


    def batch_evaluate(self, df_customers: pd.DataFrame, churn_probs: np.ndarray) -> pd.DataFrame:
        """Aplica la prescripción en masa para una cartera de clientes."""
        records = []
        for i, (_, row) in enumerate(df_customers.iterrows()):
            prob = float(churn_probs[i])
            res = self.evaluate_customer(row.to_dict(), prob)
            records.append({
                "recommended_action": res["recommended_action_name"],
                "action_cost_usd": res["cost_usd"],
                "expected_saved_revenue_usd": res["expected_saved_revenue_usd"],
                "expected_net_value_usd": res["expected_net_value_usd"],
                "expected_roi_pct": res["expected_roi_pct"],
                "strategic_quadrant": res["strategic_quadrant"],
                "strategic_quadrant_label": res["strategic_quadrant_label"],
            })
        return pd.concat([df_customers.reset_index(drop=True), pd.DataFrame(records)], axis=1)
