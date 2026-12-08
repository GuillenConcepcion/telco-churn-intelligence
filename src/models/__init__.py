"""Models module for training, evaluation, benchmarking, survival, and XAI explainability.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
from .benchmark import BenchmarkRecord, ModelBenchmarkSuite
from .causal_uplift import (
    CausalCustomerArchetype,
    TLearner,
    XLearner,
    classify_causal_archetype,
    compute_auuc_score,
)
from .churn_classifier import MultiHorizonChurnClassifier, compute_lift_at_k
from .evaluator import ModelEvaluator
from .explainer import ChurnExplainer
from .prescriptive_engine import PrescriptiveDecisionEngine
from .survival_engine import KaplanMeierEstimator, WeibullSurvivalModel, run_logrank_test
from .trainer import ModelTrainer

__all__ = [
    "MultiHorizonChurnClassifier",
    "ModelTrainer",
    "ModelEvaluator",
    "ModelBenchmarkSuite",
    "BenchmarkRecord",
    "ChurnExplainer",
    "PrescriptiveDecisionEngine",
    "KaplanMeierEstimator",
    "WeibullSurvivalModel",
    "compute_lift_at_k",
    "run_logrank_test",
    "TLearner",
    "XLearner",
    "CausalCustomerArchetype",
    "classify_causal_archetype",
    "compute_auuc_score",
]
