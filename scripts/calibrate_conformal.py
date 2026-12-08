"""Calibrate Conformal Prediction Engine on holdout test partition.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.models.conformal import ConformalClassificationEngine


def main():
    print("Iniciando calibración de Conformal Prediction Engine...")
    parquet_path = settings.PROCESSED_DATA_PATH / "telco_churn_enriched.parquet"
    df = pd.read_parquet(parquet_path)

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=settings.RANDOM_STATE,
        stratify=df["churn_binary"],
    )

    engineer = joblib.load(settings.MODELS_DIR / "feature_engineer.joblib")
    classifier = joblib.load(settings.MODELS_DIR / "champion_churn_model.joblib")

    X_test = engineer.transform(test_df)
    y_test = test_df["churn_binary"].to_numpy(dtype=int)
    probs_test = classifier.predict_proba(X_test)[:, 1]

    engine = ConformalClassificationEngine(default_alpha=0.10)
    engine.fit(y_test, probs_test)
    saved_path = engine.save()

    eval_stats = engine.evaluate_coverage(y_test, probs_test)
    print(f"Engine guardado exitosamente en: {saved_path}")
    print(f"N Calibración: {engine.n_cal_samples_}")
    print(f"Estadísticas de Evaluación Conforme: {eval_stats}")


if __name__ == "__main__":
    main()
