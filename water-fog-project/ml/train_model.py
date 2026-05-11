# =============================================================================
# ml/train_model.py — Train Isolation Forest anomaly detector
# =============================================================================
# This module:
#   1. Generates (or loads) BattLeDIM-style training data
#   2. Trains an Isolation Forest model
#   3. Saves the model to MODEL_PATH (config.py)
#
# Run standalone:
#   python ml/train_model.py
# =============================================================================

import os
import sys
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODEL_PATH, ISOLATION_FOREST_CONT

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")


# ── BattLeDIM dataset loader ──────────────────────────────────────────────────

def load_battlediim_dataset() -> pd.DataFrame:
    """
    Load BattLeDIM CSV files if present in dataset/.
    BattLeDIM provides pressure and flow time-series from a real DMA network.
    Files expected:
        dataset/battledim_pressures.csv
        dataset/battledim_flows.csv
    If files are absent, synthetic data that mimics BattLeDIM statistics is
    generated automatically so the rest of the pipeline can run without the
    real download.
    """
    pressure_path = os.path.join(DATASET_DIR, "battledim_pressures.csv")
    flow_path     = os.path.join(DATASET_DIR, "battledim_flows.csv")

    if os.path.exists(pressure_path) and os.path.exists(flow_path):
        logger.info("Loading BattLeDIM dataset from CSV files …")
        pres_df = pd.read_csv(pressure_path, index_col=0, parse_dates=True)
        flow_df = pd.read_csv(flow_path,     index_col=0, parse_dates=True)

        # Flatten to feature matrix: mean pressure, mean flow, std pressure
        features = pd.DataFrame({
            "pressure": pres_df.mean(axis=1),
            "flow":     flow_df.mean(axis=1),
            "acoustic": np.random.normal(1.5, 0.3, len(pres_df)),  # synthetic proxy
            "pressure_std": pres_df.std(axis=1),
            "flow_std":     flow_df.std(axis=1),
        })
    else:
        logger.warning(
            "BattLeDIM CSV files not found in dataset/. "
            "Generating synthetic training data …"
        )
        features = _generate_synthetic_training_data()

    logger.info("Training dataset shape: %s", features.shape)
    return features


def _generate_synthetic_training_data(n_normal: int = 5000,
                                       n_anomaly: int = 250) -> pd.DataFrame:
    """
    Synthesise training data that approximates BattLeDIM network statistics:
    - Pressure: ~28–35 m (normal operating range)
    - Flow:     ~15–25 L/s
    - Acoustic: ~1–2 (dimensionless proxy for pipe vibration)

    Anomalous samples simulate leak conditions:
    - Lower pressure (sudden drop)
    - Higher flow    (unexpected demand)
    - Higher acoustic (pipe stress)
    """
    rng = np.random.default_rng(42)

    # Normal operation
    normal = pd.DataFrame({
        "pressure":     rng.normal(31.0, 1.5, n_normal),
        "flow":         rng.normal(20.0, 2.0, n_normal),
        "acoustic":     rng.normal(1.5,  0.3, n_normal),
        "pressure_std": rng.normal(0.2,  0.05, n_normal).clip(0),
        "flow_std":     rng.normal(0.5,  0.1,  n_normal).clip(0),
    })

    # Anomalous / leak conditions
    anomaly = pd.DataFrame({
        "pressure":     rng.normal(22.0, 3.0, n_anomaly),   # pressure drop
        "flow":         rng.normal(30.0, 4.0, n_anomaly),   # flow spike
        "acoustic":     rng.normal(4.0,  1.0, n_anomaly),   # vibration spike
        "pressure_std": rng.normal(1.5,  0.5, n_anomaly).clip(0),
        "flow_std":     rng.normal(2.0,  0.5, n_anomaly).clip(0),
    })

    return pd.concat([normal, anomaly], ignore_index=True)


# ── Feature engineering ───────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> np.ndarray:
    cols = ["pressure", "flow", "acoustic", "pressure_std", "flow_std"]
    return df[cols].fillna(df[cols].mean()).values


# ── Model training ────────────────────────────────────────────────────────────

def train_model(X: np.ndarray) -> Pipeline:
    """
    Build a Pipeline: StandardScaler → IsolationForest.
    IsolationForest is well-suited to unsupervised anomaly detection because:
    - It does not require labelled leak events
    - It isolates anomalies that differ from majority patterns
    - contamination parameter approximates known anomaly fraction
    """
    logger.info("Training IsolationForest (contamination=%.3f) …",
                ISOLATION_FOREST_CONT)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("iso",    IsolationForest(
            n_estimators=200,
            contamination=ISOLATION_FOREST_CONT,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X)
    logger.info("Training complete.")
    return pipeline


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(pipeline: Pipeline, path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Model saved → %s", path)


def load_model(path: str = MODEL_PATH) -> Pipeline:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}. Run ml/train_model.py first."
        )
    return joblib.load(path)


# ── Scoring helper (used by subscriber) ──────────────────────────────────────

def predict(pipeline: Pipeline,
            pressure: float, flow: float, acoustic: float,
            pressure_std: float = 0.2, flow_std: float = 0.5
            ) -> tuple[int, float]:
    """
    Returns (prediction, score):
        prediction:  1 = normal, -1 = anomaly
        score:       raw decision_function value (more negative = more anomalous)
    """
    X = np.array([[pressure, flow, acoustic, pressure_std, flow_std]])
    pred  = pipeline.predict(X)[0]
    score = pipeline.decision_function(X)[0]
    return int(pred), float(score)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_battlediim_dataset()
    X  = build_features(df)
    model = train_model(X)
    save_model(model)
    logger.info("✅  Model training complete. Ready for deployment.")
