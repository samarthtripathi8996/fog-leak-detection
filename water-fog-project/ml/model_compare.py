# =============================================================================
# ml/model_compare.py — Compare IsolationForest, RandomForest, OneClassSVM
# =============================================================================
# Trains three lightweight anomaly/classification models, evaluates them on
# a held-out test set, prints a comparison table, and saves results to CSV.
#
# All models are deliberately tuned to be fast on a laptop:
#   - capped training samples
#   - small n_estimators
#   - linear kernel for SVM (fastest)
#
# Run:
#   python ml/model_compare.py
#
# Output:
#   experiments/model_comparison.csv
#   ml/model.pkl        (best unsupervised model = IsolationForest)
#   ml/rf_model.pkl     (RandomForest, needs labels)
#   ml/svm_model.pkl    (OneClassSVM)
# =============================================================================

import os
import sys
import time
import logging
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              confusion_matrix, classification_report)

warnings.filterwarnings("ignore")   # suppress SVM convergence warnings on small data

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (MODEL_PATH, RF_MODEL_PATH, SVM_MODEL_PATH,
                    ISOLATION_FOREST_CONT, MAX_TRAIN_SAMPLES,
                    MODEL_COMPARE_CSV, EXPERIMENTS_DIR)
from ml.features import engineer_features, FEATURE_COLS

logger = logging.getLogger(__name__)


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_data(df: pd.DataFrame
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Engineer features, split into train/test.
    Returns X_train, X_test, y_train, y_test.
    label column: 0 = normal, 1 = leak/anomaly
    """
    df = engineer_features(df)

    # Cap samples for laptop speed
    if len(df) > MAX_TRAIN_SAMPLES:
        df = df.sample(MAX_TRAIN_SAMPLES, random_state=42)

    X = df[FEATURE_COLS].values
    y = df["label"].values if "label" in df.columns else np.zeros(len(df))

    return train_test_split(X, y, test_size=0.25, random_state=42,
                             stratify=y if y.sum() > 0 else None)


# ── Model builders ────────────────────────────────────────────────────────────

def build_isolation_forest() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  IsolationForest(
            n_estimators=100,           # 100 = good accuracy, fast on laptop
            contamination=ISOLATION_FOREST_CONT,
            random_state=42,
            n_jobs=1,                   # single job — avoids RAM spikes
        )),
    ])


def build_random_forest() -> Pipeline:
    """
    Supervised classifier — requires labelled data (label column in DataFrame).
    Very fast to train; handles class imbalance via class_weight.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  RandomForestClassifier(
            n_estimators=80,
            max_depth=8,                # shallow trees = fast + no overfitting
            class_weight="balanced",    # handles rare leak class
            random_state=42,
            n_jobs=1,
        )),
    ])


def build_one_class_svm() -> Pipeline:
    """
    Unsupervised, trains only on normal data.
    nu ≈ contamination fraction.  Linear kernel is fastest.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  OneClassSVM(
            kernel="rbf",
            nu=ISOLATION_FOREST_CONT,
            gamma="scale",
        )),
    ])


# ── Evaluation helpers ────────────────────────────────────────────────────────

def evaluate(name: str, y_true: np.ndarray,
             y_pred_raw: np.ndarray, train_sec: float) -> dict:
    """
    Convert raw model output to binary labels and compute metrics.
    IsolationForest / OneClassSVM output: +1 normal, -1 anomaly.
    RandomForest output: 0 normal, 1 anomaly.
    """
    # Normalise to 0/1
    if set(np.unique(y_pred_raw)).issubset({-1, 1}):
        y_pred = (y_pred_raw == -1).astype(int)   # -1 → anomaly → 1
    else:
        y_pred = y_pred_raw.astype(int)

    # Handle edge case: all predictions same class
    if len(np.unique(y_pred)) == 1:
        logger.warning("%s: only one class predicted — metrics unreliable.", name)

    prec  = precision_score(y_true, y_pred, zero_division=0)
    rec   = recall_score(   y_true, y_pred, zero_division=0)
    f1    = f1_score(       y_true, y_pred, zero_division=0)

    cm    = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    fpr   = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "model":     name,
        "precision": round(prec,  4),
        "recall":    round(rec,   4),
        "f1_score":  round(f1,    4),
        "fpr":       round(fpr,   4),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "train_sec": round(train_sec, 3),
    }


# ── Main comparison runner ────────────────────────────────────────────────────

def run_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Train all three models, evaluate, save, and return comparison DataFrame.
    """
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = prepare_data(df)
    logger.info("Train: %d rows | Test: %d rows | Leaks in test: %d",
                len(X_train), len(X_test), int(y_test.sum()))

    results = []

    # ── 1. Isolation Forest (unsupervised) ────────────────────────────────
    logger.info("Training IsolationForest …")
    t0 = time.time()
    iso = build_isolation_forest()
    iso.fit(X_train)
    iso_time = time.time() - t0
    y_iso = iso.predict(X_test)
    results.append(evaluate("IsolationForest", y_test, y_iso, iso_time))
    joblib.dump(iso, MODEL_PATH)
    logger.info("  IsolationForest saved → %s (%.2f s)", MODEL_PATH, iso_time)

    # ── 2. Random Forest (supervised — needs label column) ────────────────
    if y_train.sum() > 0:
        logger.info("Training RandomForest …")
        t0 = time.time()
        rf = build_random_forest()
        rf.fit(X_train, y_train)
        rf_time = time.time() - t0
        y_rf = rf.predict(X_test)
        results.append(evaluate("RandomForest", y_test, y_rf, rf_time))
        joblib.dump(rf, RF_MODEL_PATH)
        logger.info("  RandomForest saved → %s (%.2f s)", RF_MODEL_PATH, rf_time)
    else:
        logger.warning("No labelled leaks in training data — skipping RandomForest.")
        results.append({"model": "RandomForest", "precision": None,
                         "recall": None, "f1_score": None,
                         "fpr": None, "train_sec": 0,
                         "note": "no labels"})

    # ── 3. OneClassSVM (unsupervised, train on normal only) ───────────────
    logger.info("Training OneClassSVM …")
    normal_only = X_train[y_train == 0] if y_train.sum() > 0 else X_train
    t0 = time.time()
    svm = build_one_class_svm()
    svm.fit(normal_only)
    svm_time = time.time() - t0
    y_svm = svm.predict(X_test)
    results.append(evaluate("OneClassSVM", y_test, y_svm, svm_time))
    joblib.dump(svm, SVM_MODEL_PATH)
    logger.info("  OneClassSVM saved → %s (%.2f s)", SVM_MODEL_PATH, svm_time)

    # ── Save results ──────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    results_df.to_csv(MODEL_COMPARE_CSV, index=False)
    logger.info("Comparison results saved → %s", MODEL_COMPARE_CSV)

    # ── Pretty print ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  MODEL COMPARISON RESULTS")
    print("=" * 65)
    cols = ["model", "precision", "recall", "f1_score", "fpr", "train_sec"]
    print(results_df[cols].to_string(index=False))
    print("=" * 65)

    return results_df


# ── Confidence score helper ───────────────────────────────────────────────────

def get_confidence(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """
    Return a confidence score in [0, 1] for each sample being an anomaly.
    Works for all three pipeline types.
    """
    model = pipeline.named_steps["model"]
    scaler = pipeline.named_steps["scaler"]
    Xs = scaler.transform(X)

    if hasattr(model, "decision_function"):
        raw = model.decision_function(Xs)
        # Flip sign so higher = more anomalous; clip to [0,1]
        conf = np.clip(-raw / (np.abs(raw).max() + 1e-9) * 0.5 + 0.5, 0, 1)
    elif hasattr(model, "predict_proba"):
        conf = model.predict_proba(Xs)[:, 1]
    else:
        preds = model.predict(Xs)
        conf  = (preds == -1).astype(float)

    return conf


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    from simulation.data_generator import generate_synthetic_data
    logger.info("Generating synthetic training data …")
    df = generate_synthetic_data(n_sensors=20, n_samples=300)
    run_comparison(df)
