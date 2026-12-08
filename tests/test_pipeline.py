"""Unit and integration tests for Telco Churn Intelligence pipeline.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.data.cleaner import run_littles_mcar_test
from src.features.engineer import TelcoFeatureEngineer
from src.models.prescriptive_engine import PrescriptiveDecisionEngine
from src.models.survival_engine import KaplanMeierEstimator, run_logrank_test
from src.monitoring.drift_detector import calculate_psi


def test_littles_mcar_clean_data():
    """Valida que un dataset sin nulos devuelva is_mcar True."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    res = run_littles_mcar_test(df)
    assert res["is_mcar"] is True


def test_survival_engine_kaplan_meier():
    """Valida que el estimador de Kaplan-Meier calcule medianas y probabilidades monótonas."""
    durations = np.array([5, 10, 15, 20, 25, 30])
    events = np.array([1, 1, 0, 1, 0, 1])
    km = KaplanMeierEstimator()
    km.fit(durations, events)

    assert km.median_survival_time_ is not None
    assert km.median_survival_time_ > 0
    # S(t) debe ser monótona no creciente
    assert np.all(np.diff(km.survival_function_) <= 1e-6)

    # Predicción en tiempo específico
    s_val = km.predict_survival_at([12])[0]
    assert 0.0 <= s_val <= 1.0


def test_prescriptive_engine_expected_value():
    """Valida que el motor prescriptivo seleccione una acción con valor neto positivo."""
    engine = PrescriptiveDecisionEngine(median_clv=600.0, high_risk_threshold=0.40)
    customer = {
        "MonthlyCharges": 85.0,
        "clv_estimated": 950.0,
        "support_tickets_30d": 3,
        "dropped_calls_pct": 6.2,
    }
    # Para un cliente con 75% de riesgo y alto valor, debe recomendar acción prioritaria
    eval_res = engine.evaluate_customer(customer, churn_prob=0.75)
    assert eval_res["expected_net_value_usd"] > 0.0
    assert eval_res["strategic_quadrant"] == "Q1_WHITE_GLOVE_PRIORITY"
    assert eval_res["recommended_action_id"] in ["VIP_WHITE_GLOVE", "TECH_PRIORITY_DISPATCH"]


def test_psi_identical_distributions():
    """Valida que dos distribuciones idénticas tengan PSI cercano a cero."""
    data = np.random.normal(0, 1, 1000)
    psi = calculate_psi(data, data)
    assert psi < 0.05


def test_api_health_and_prediction():
    """Valida los endpoints /health y /predict/realtime de FastAPI."""
    with TestClient(app) as client:
        # Health check
        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        assert resp_health.json()["status"] == "healthy"

        # Predicción en tiempo real
        payload = {
            "customerID": "CUST-TEST-999",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 6,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 89.5,
            "TotalCharges": 537.0,
            "support_tickets_30d": 2,
            "support_tickets_90d": 4,
            "dropped_calls_pct": 5.0,
            "data_usage_gb": 40.0,
            "data_usage_trend_pct": -35.0,
            "payment_delay_days": 10,
            "payment_failures_count": 1,
            "clv_estimated": 750.0,
        }
        # Test endpoint de arquitectura Dual Champion
        resp_champs = client.get("/models/champions")
        assert resp_champs.status_code == 200
        champs_data = resp_champs.json()
        assert "discriminative_champion" in champs_data
        assert "prescriptive_champion" in champs_data
        assert champs_data["discriminative_champion"]["name"] == "Champion_Discriminative_CatBoost"

        # Predicción en tiempo real con estrategia dual
        resp_dual = client.post("/predict/realtime?strategy=dual", json=payload)
        assert resp_dual.status_code == 200
        dual_data = resp_dual.json()
        assert dual_data["champion_strategy"] == "dual"
        assert "prescriptive_calibrated_prob" in dual_data
        assert "discriminative_rank_score" in dual_data
        assert "triage_priority_tier" in dual_data

        # Test endpoints de Monitoreo e Inference Store
        resp_store = client.get("/monitoring/inference-store")
        assert resp_store.status_code == 200
        store_stats = resp_store.json()
        assert "total_inferences_logged" in store_stats

        resp_flush = client.post("/monitoring/inference-store/flush")
        assert resp_flush.status_code == 200
        assert resp_flush.json()["status"] == "success"

        resp_drift = client.get("/monitoring/drift")
        assert resp_drift.status_code == 200
        drift_data = resp_drift.json()
        assert "drift_detected" in drift_data


def test_feature_engineer_dynamic_winsorization():
    """Valida que la Winsorización dinámica aprenda límites y neutralice outliers extremos."""
    df_train = pd.DataFrame({
        "gender": ["Male", "Female"] * 50,
        "Partner": ["Yes", "No"] * 50,
        "Dependents": ["No", "Yes"] * 50,
        "PhoneService": ["Yes", "Yes"] * 50,
        "MultipleLines": ["No", "Yes"] * 50,
        "InternetService": ["DSL", "Fiber optic"] * 50,
        "OnlineSecurity": ["No", "Yes"] * 50,
        "OnlineBackup": ["Yes", "No"] * 50,
        "DeviceProtection": ["No", "No"] * 50,
        "TechSupport": ["No", "Yes"] * 50,
        "StreamingTV": ["No", "Yes"] * 50,
        "StreamingMovies": ["No", "No"] * 50,
        "Contract": ["Month-to-month", "One year"] * 50,
        "PaperlessBilling": ["Yes", "No"] * 50,
        "PaymentMethod": ["Electronic check", "Mailed check"] * 50,
        "tenure": np.random.uniform(1, 72, 100),
        "MonthlyCharges": np.random.uniform(20, 100, 100),
        "TotalCharges": np.random.uniform(50, 5000, 100),
        "support_tickets_30d": np.random.randint(0, 5, 100),
        "support_tickets_90d": np.random.randint(0, 10, 100),
        "dropped_calls_pct": np.random.uniform(0, 10, 100),
        "data_usage_gb": np.random.uniform(5, 50, 100),
        "data_usage_trend_pct": np.random.uniform(-30, 20, 100),
        "payment_delay_days": np.random.randint(0, 15, 100),
        "payment_failures_count": np.random.randint(0, 3, 100),
    })

    engineer = TelcoFeatureEngineer(winsorize=True, winsorize_limits=(0.01, 0.99))
    engineer.fit(df_train)

    assert hasattr(engineer, "lower_bounds_")
    assert hasattr(engineer, "upper_bounds_")
    assert "MonthlyCharges" in engineer.upper_bounds_

    # Crear muestra con outlier extremo en MonthlyCharges ($99,999) y TotalCharges ($5,000,000)
    df_outlier = df_train.head(1).copy()
    df_outlier["MonthlyCharges"] = 99999.0
    df_outlier["TotalCharges"] = 5000000.0

    transformed = engineer.transform(df_outlier)
    assert not transformed.isna().any().any()
    assert np.all(np.isfinite(transformed.values))


def test_data_contracts_pandera_gate():
    """Valida que los contratos de datos de Pandera aprueben datos válidos y rechacen corruptos."""
    from src.data.contracts import validate_raw_telco_data

    valid_df = pd.DataFrame([{
        "customerID": "TEST-01",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12.0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 45.5,
        "TotalCharges": 546.0,
    }])

    is_valid, errs = validate_raw_telco_data(valid_df)
    assert is_valid is True
    assert errs is None

    # Datos corruptos: género inválido y tenure negativo
    invalid_df = valid_df.copy()
    invalid_df["gender"] = "InvalidGender"
    invalid_df["tenure"] = -99.0

    is_valid_bad, errs_bad = validate_raw_telco_data(invalid_df)
    assert is_valid_bad is False
    assert errs_bad is not None
    assert len(errs_bad) >= 2


def test_causal_uplift_learners():
    """Valida el ajuste e inferencia de T-Learner, X-Learner y la métrica AUUC."""
    from src.models.causal_uplift import TLearner, XLearner, compute_auuc_score

    n_samples = 150
    n_features = 8
    rng = np.random.default_rng(42)

    X = rng.normal(size=(n_samples, n_features))
    # Tratamiento asignado al 40%
    treatment = rng.binomial(1, 0.4, size=n_samples)
    # Efecto causal sintético: tratamiento reduce churn
    true_tau = 0.25 * (X[:, 0] > 0)
    baseline_churn_prob = 1.0 / (1.0 + np.exp(-X[:, 1]))
    treated_churn_prob = np.clip(baseline_churn_prob - true_tau, 0.0, 1.0)
    prob_real = np.where(treatment == 1, treated_churn_prob, baseline_churn_prob)
    y = rng.binomial(1, prob_real)

    # 1. T-Learner
    t_learner = TLearner(random_state=42)
    t_learner.fit(X, y, treatment)
    tau_t = t_learner.predict_cate(X)
    assert len(tau_t) == n_samples
    assert np.all(np.isfinite(tau_t))

    # 2. X-Learner
    x_learner = XLearner(random_state=42)
    x_learner.fit(X, y, treatment)
    tau_x = x_learner.predict_cate(X)
    assert len(tau_x) == n_samples
    assert np.all(np.isfinite(tau_x))

    # 3. Métrica AUUC
    auuc = compute_auuc_score(y, treatment, tau_x)
    assert auuc >= 0.0


def test_prescriptive_engine_causal_safeguards():
    """Valida la clasificación de arquetipos y la protección estricta contra Sleeping Dogs."""
    from src.models.prescriptive_engine import PrescriptiveDecisionEngine

    engine = PrescriptiveDecisionEngine()

    # Caso 1: Persuadable con problemas de red
    cust_persuadable = {
        "MonthlyCharges": 85.0,
        "clv_estimated": 900.0,
        "support_tickets_30d": 3,
        "dropped_calls_pct": 5.5,
        "tenure": 8,
        "Contract": "Month-to-month",
    }
    res_pers = engine.evaluate_customer(cust_persuadable, churn_prob=0.70)
    assert res_pers["causal_archetype"] == "PERSUADABLE"
    assert res_pers["recommended_action_id"] in ["VIP_WHITE_GLOVE", "TECH_PRIORITY_DISPATCH"]
    assert res_pers["causal_individual_uplift_pct"] > 10.0

    # Caso 2: Sleeping Dog (Cliente leal, 2 años de contrato, 0 quejas, bajo riesgo de churn)
    cust_sleeping_dog = {
        "MonthlyCharges": 45.0,
        "clv_estimated": 800.0,
        "support_tickets_30d": 0,
        "dropped_calls_pct": 0.5,
        "tenure": 48,
        "Contract": "Two year",
    }
    res_sleep = engine.evaluate_customer(cust_sleeping_dog, churn_prob=0.10)
    assert res_sleep["causal_archetype"] == "SLEEPING_DOG"
    # Salvaguarda: PROHIBIDO contactar a perros dormidos
    assert res_sleep["recommended_action_id"] == "NO_ACTION"
    assert res_sleep["expected_net_value_usd"] == 0.0


