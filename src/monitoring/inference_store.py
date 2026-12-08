"""Asynchronous Inference Store & Audit Log for Telco Churn Intelligence.

Registra en segundo plano todas las inferencias en tiempo real y por lotes:
- Payload de características del cliente
- Probabilidad de Churn calibrada (Champion Prescriptivo - LightGBM)
- Score de ranking y triage (Champion Discriminativo - CatBoost)
- Acción comercial prescrita, costo y Expected Net Value
- Auditoría temporal y detección de Population Stability Index (PSI) en tiempo real

Lead Architect: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from src.config import settings
from src.monitoring.drift_detector import calculate_psi, check_feature_drift

logger = logging.getLogger(__name__)


class InferenceStore:
    """Almacén persistente y seguro para auditoría de inferencia y monitoreo de drift."""

    def __init__(
        self,
        storage_dir: Optional[Path] = None,
        flush_threshold: int = 25,
    ):
        self.storage_dir = storage_dir or settings.INFERENCE_LOGS_PATH
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.parquet_path = self.storage_dir / "predictions_stream.parquet"
        self.flush_threshold = flush_threshold
        self._buffer: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._total_logged: int = 0
        self._initialize_from_disk()

    def _initialize_from_disk(self) -> None:
        if self.parquet_path.exists():
            try:
                df = pd.read_parquet(self.parquet_path)
                self._total_logged = len(df)
                logger.info(
                    "InferenceStore inicializado con %d registros previos desde %s",
                    self._total_logged,
                    self.parquet_path.name,
                )
            except Exception as e:
                logger.warning("No se pudo leer parquet de inferencia previo: %s", e)
                self._total_logged = 0

    def record_inference(
        self,
        customer_features: Dict[str, Any],
        prediction_response: Dict[str, Any],
    ) -> None:
        """Encola un registro de inferencia de forma segura y eficiente (non-blocking)."""
        now_utc = datetime.now(timezone.utc).isoformat()
        
        record = {
            "timestamp_utc": now_utc,
            "customer_id": str(customer_features.get("customerID") or prediction_response.get("customer_id") or "UNKNOWN"),
            # Características numéricas críticas para monitoreo de drift
            "tenure": float(customer_features.get("tenure", 0.0)),
            "MonthlyCharges": float(customer_features.get("MonthlyCharges", 0.0)),
            "TotalCharges": float(customer_features.get("TotalCharges", 0.0)),
            "support_tickets_30d": float(customer_features.get("support_tickets_30d", 0.0)),
            "support_tickets_90d": float(customer_features.get("support_tickets_90d", 0.0)),
            "dropped_calls_pct": float(customer_features.get("dropped_calls_pct", 0.0)),
            "data_usage_gb": float(customer_features.get("data_usage_gb", 0.0)),
            "payment_delay_days": float(customer_features.get("payment_delay_days", 0.0)),
            # Salidas de los Dual Champions
            "champion_strategy": str(prediction_response.get("champion_strategy", "prescriptive")),
            "churn_prob_global": float(prediction_response.get("churn_prob_global", 0.0)),
            "prescriptive_calibrated_prob": float(prediction_response.get("prescriptive_calibrated_prob", 0.0)),
            "discriminative_rank_score": float(prediction_response.get("discriminative_rank_score") or 0.0),
            "triage_priority_tier": str(prediction_response.get("triage_priority_tier", "N/A")),
            # Prescripción, Causal Uplift y ROI
            "strategic_quadrant": str(prediction_response.get("strategic_quadrant", "N/A")),
            "causal_archetype": str(prediction_response.get("causal_archetype", "N/A")),
            "causal_individual_uplift_pct": float(prediction_response.get("causal_individual_uplift_pct") or 0.0),
            "recommended_action_name": str(prediction_response.get("recommended_action_name", "N/A")),
            "expected_net_value_usd": float(prediction_response.get("expected_net_value_usd", 0.0)),
        }


        with self._lock:
            self._buffer.append(record)
            self._total_logged += 1
            if len(self._buffer) >= self.flush_threshold:
                self._flush_locked()

    def flush(self) -> int:
        """Fuerza la persistencia en disco de los registros en buffer."""
        with self._lock:
            return self._flush_locked()

    def _flush_locked(self) -> int:
        if not self._buffer:
            return 0
        new_df = pd.DataFrame(self._buffer)
        try:
            if self.parquet_path.exists():
                existing_df = pd.read_parquet(self.parquet_path)
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            else:
                combined_df = new_df

            combined_df.to_parquet(self.parquet_path, index=False, engine="pyarrow")
            flushed_count = len(self._buffer)
            self._buffer.clear()
            logger.info("Persistidos %d registros de inferencia en %s", flushed_count, self.parquet_path)
            return flushed_count
        except Exception as e:
            logger.error("Error al persistir lote de inferencia a Parquet: %s", e)
            return 0

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estadísticas operacionales del Inference Store."""
        with self._lock:
            buffer_size = len(self._buffer)
            total = self._total_logged
        
        return {
            "total_inferences_logged": total,
            "in_memory_buffer_size": buffer_size,
            "storage_file": str(self.parquet_path),
            "storage_file_exists": self.parquet_path.exists(),
        }

    def get_logged_dataframe(self) -> pd.DataFrame:
        """Retorna el DataFrame consolidado de todas las inferencias registradas."""
        with self._lock:
            buffer_copy = list(self._buffer)

        dfs = []
        if self.parquet_path.exists():
            try:
                dfs.append(pd.read_parquet(self.parquet_path))
            except Exception as e:
                logger.warning("Error leyendo Parquet de inferencias: %s", e)

        if buffer_copy:
            dfs.append(pd.DataFrame(buffer_copy))

        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    def evaluate_live_drift(self, baseline_df: pd.DataFrame) -> Dict[str, Any]:
        """Calcula PSI y KS 2-Sample entre los datos de entrenamiento y las inferencias en producción."""
        live_df = self.get_logged_dataframe()
        if len(live_df) < 10:
            return {
                "status": "insufficient_data",
                "message": f"Se requieren al menos 10 inferencias registradas (actual: {len(live_df)}).",
                "sample_size": len(live_df),
                "drift_detected": False,
                "feature_metrics": {},
            }

        drift_results = check_feature_drift(baseline_df, live_df)
        drift_count = sum(1 for v in drift_results.values() if v.get("is_drift", False))
        max_psi = max((v.get("psi", 0.0) for v in drift_results.values()), default=0.0)

        return {
            "status": "evaluated",
            "sample_size": len(live_df),
            "drift_detected": drift_count > 0 or max_psi >= 0.25,
            "drifted_features_count": drift_count,
            "max_psi": round(float(max_psi), 4),
            "feature_metrics": drift_results,
        }


# Instancia Singleton compartida
inference_store = InferenceStore()
