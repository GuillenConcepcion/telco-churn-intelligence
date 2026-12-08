"""Master Evaluation and Benchmarking CLI for Telco Churn Intelligence.

Permite evaluar el modelo campeón en producción o ejecutar la suite de benchmarking
comparativo de 7 algoritmos.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import argparse
import json
import logging
import sys
from pathlib import Path

# Configurar encoding UTF-8 en consola de Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.features.engineer import TelcoFeatureEngineer
from src.models.evaluator import ModelEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EvaluateCLI")


def main():
    parser = argparse.ArgumentParser(description="Evaluación del Sistema Inteligente de Retención Telco Churn")
    parser.add_argument("--benchmark", action="store_true", help="Ejecutar benchmarking comparativo completo de 7 modelos")
    parser.add_argument("--threshold", type=float, default=0.50, help="Umbral de decisión para métricas binarias")
    args = parser.parse_args()

    if args.benchmark:
        logger.info("Flag --benchmark detectado. Ejecutando scripts/benchmark_models.py...")
        from scripts.benchmark_models import main as run_benchmark
        run_benchmark()
        return

    logger.info("Iniciando evaluación formal del modelo campeón...")
    model_path = settings.MODELS_DIR / "champion_churn_model.joblib"
    engineer_path = settings.MODELS_DIR / "feature_engineer.joblib"
    processed_path = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"

    if not model_path.exists() or not engineer_path.exists():
        logger.error("No se encontraron los artefactos del modelo en %s. Ejecute scripts/train.py primero.", settings.MODELS_DIR)
        sys.exit(1)

    model = joblib.load(model_path)
    engineer = joblib.load(engineer_path)
    df = pd.read_parquet(processed_path)

    _, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=settings.RANDOM_STATE,
        stratify=df["churn_binary"],
    )

    X_test = engineer.transform(test_df)
    y_test = test_df["churn_binary"]

    metrics = ModelEvaluator.evaluate(model, X_test, y_test, threshold=args.threshold)

    print("\n" + "=" * 65)
    print("   REPORTE DE EVALUACIÓN FORMAL — MODELO CAMPEÓN (LIGHTGBM CALIBRADO)")
    print("=" * 65)
    for k, v in metrics.items():
        print(f"  • {k:<25}: {v}")
    print("=" * 65)


if __name__ == "__main__":
    main()
