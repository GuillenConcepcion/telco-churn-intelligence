"""Master Training CLI for Telco Churn Intelligence.

Ejecuta el ciclo de vida completo de entrenamiento:
1. Enriquecimiento de datos y feature engineering.
2. Estimación de supervivencia (Kaplan-Meier, Weibull).
3. Entrenamiento de clasificadores multi-horizonte (30d, 60d, 90d, global).
4. Calibración isotónica (PAVA).
5. Explicabilidad SHAP y segmentación prescriptiva en 4 cuadrantes.

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
import argparse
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

from scripts.train_and_evaluate import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainCLI")


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento del Sistema Inteligente de Retención Telco Churn")
    parser.add_argument("--force-enrich", action="store_true", help="Forzar re-enriquecimiento de datos sintéticos y de red")
    args = parser.parse_args()

    logger.info("Iniciando pipeline de entrenamiento oficial...")
    if args.force_enrich:
        logger.info("Flag --force-enrich detectado. Se regenerará el dataset procesado.")
        from src.data.enricher import enrich_telco_dataset
        enrich_telco_dataset()

    run_pipeline()
    logger.info("[OK] Proceso de entrenamiento finalizado exitosamente.")


if __name__ == "__main__":
    main()
