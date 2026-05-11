# =============================================================================
# ml/features.py — Feature engineering for sensor data
# =============================================================================
# Transforms raw sensor readings (pressure, flow, acoustic) into a richer
# feature set suitable for anomaly detection and leak classification.
#
# All features are computed from a pandas DataFrame with columns:
#   sensor_id, pressure, flow, acoustic, timestamp
#
# New features added per row:
#   pressure_diff          — change in pressure vs previous reading
#   rolling_pressure_mean  — mean pressure over ROLLING_WINDOW timesteps
#   rolling_pressure_std   — std of pressure over window (spike detection)
#   flow_change_rate       — absolute change in flow per second
#   acoustic_variance      — variance of acoustic over window
#   pressure_flow_ratio    — pressure / flow (drops sharply during leaks)
#   combined_anomaly_score — weighted composite of deviation metrics
#
# Run standalone to see a sample output:
#   python ml/features.py
# =============================================================================

import os
import sys
import logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ROLLING_WINDOW

logger = logging.getLogger(__name__)

# Final column order used by ALL models — must stay consistent
FEATURE_COLS = [
    "pressure",
    "flow",
    "acoustic",
    "pressure_diff",
    "rolling_pressure_mean",
    "rolling_pressure_std",
    "flow_change_rate",
    "acoustic_variance",
    "pressure_flow_ratio",
    "combined_anomaly_score",
]


# ── Core engineering function ─────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame,
                       window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """
    Given a DataFrame with columns [sensor_id, pressure, flow, acoustic,
    timestamp], return a copy with additional engineered features.

    The function operates per-sensor so rolling stats are sensor-local.
    This is important — a pressure drop at node_107 should not contaminate
    the rolling mean of node_169.

    Parameters
    ----------
    df     : raw sensor DataFrame
    window : rolling window size in timesteps

    Returns
    -------
    DataFrame with FEATURE_COLS plus sensor_id / timestamp / label (if present)
    """
    df = df.copy().sort_values(["sensor_id", "timestamp"]).reset_index(drop=True)
    result_parts = []

    for sid, group in df.groupby("sensor_id", sort=False):
        g = group.copy().reset_index(drop=True)

        # ── Pressure features ──────────────────────────────────────────────
        g["pressure_diff"] = g["pressure"].diff().fillna(0)
        g["rolling_pressure_mean"] = (
            g["pressure"].rolling(window, min_periods=1).mean()
        )
        g["rolling_pressure_std"] = (
            g["pressure"].rolling(window, min_periods=1).std().fillna(0)
        )

        # ── Flow features ──────────────────────────────────────────────────
        time_delta = g["timestamp"].diff().replace(0, 1).fillna(1)
        g["flow_change_rate"] = (g["flow"].diff().fillna(0) / time_delta).abs()

        # ── Acoustic features ──────────────────────────────────────────────
        g["acoustic_variance"] = (
            g["acoustic"].rolling(window, min_periods=1).var().fillna(0)
        )

        # ── Cross-signal features ──────────────────────────────────────────
        # Ratio drops sharply when pressure falls while flow spikes (leak)
        g["pressure_flow_ratio"] = (
            g["pressure"] / g["flow"].replace(0, 0.001)
        ).clip(upper=50)

        # Composite score: normalised deviations summed
        # Higher = more anomalous
        p_dev = (g["pressure"] - g["rolling_pressure_mean"]).abs()
        p_std_safe = g["rolling_pressure_std"].replace(0, 1)
        g["combined_anomaly_score"] = (
            (p_dev / p_std_safe) * 0.4 +
            g["flow_change_rate"] * 0.3 +
            g["acoustic_variance"] * 0.3
        ).clip(upper=10)

        result_parts.append(g)

    out = pd.concat(result_parts, ignore_index=True)
    # Fill any remaining NaNs with column medians
    for col in FEATURE_COLS:
        if col in out.columns:
            out[col] = out[col].fillna(out[col].median())

    logger.debug("Feature engineering complete: %d rows, %d feature cols",
                 len(out), len(FEATURE_COLS))
    return out


# ── Single-row inference helper ───────────────────────────────────────────────

def build_single_feature_vector(
        pressure: float, flow: float, acoustic: float,
        prev_pressure: float = None, prev_flow: float = None,
        rolling_p_mean: float = None, rolling_p_std: float = None,
        rolling_a_var: float = None,
) -> np.ndarray:
    """
    Build a feature vector for a single live reading from the MQTT stream.
    Previous-state values default to typical operating values when unavailable
    (cold-start situation).

    Returns a (1, len(FEATURE_COLS)) numpy array.
    """
    prev_p = prev_pressure if prev_pressure is not None else pressure
    prev_f = prev_flow     if prev_flow     is not None else flow
    r_mean = rolling_p_mean if rolling_p_mean is not None else pressure
    r_std  = rolling_p_std  if rolling_p_std  is not None else 0.2
    a_var  = rolling_a_var  if rolling_a_var  is not None else 0.1

    pressure_diff    = pressure - prev_p
    flow_change_rate = abs(flow - prev_f)
    pf_ratio         = min(pressure / max(flow, 0.001), 50)

    p_dev = abs(pressure - r_mean)
    combined = (
        (p_dev / max(r_std, 1)) * 0.4 +
        flow_change_rate * 0.3 +
        a_var * 0.3
    )
    combined = min(combined, 10)

    return np.array([[
        pressure, flow, acoustic,
        pressure_diff, r_mean, r_std,
        flow_change_rate, a_var,
        pf_ratio, combined,
    ]])


# ── Sensor state tracker for live streaming ───────────────────────────────────

class SensorStateTracker:
    """
    Maintains a rolling buffer of recent readings per sensor so that
    the MQTT subscriber can compute rolling features in real time without
    storing the entire history in memory.

    Usage (in subscriber):
        tracker = SensorStateTracker(window=5)
        ...
        vec = tracker.update_and_extract(sensor_id, pressure, flow, acoustic)
        pred, score = model.predict(vec)
    """

    def __init__(self, window: int = ROLLING_WINDOW):
        self._window = window
        # {sensor_id: deque of (pressure, flow, acoustic)}
        from collections import deque
        self._buffers: dict = {}
        self._deque_factory = deque

    def _get_buf(self, sensor_id: str):
        if sensor_id not in self._buffers:
            from collections import deque
            self._buffers[sensor_id] = deque(maxlen=self._window)
        return self._buffers[sensor_id]

    def update_and_extract(self, sensor_id: str,
                            pressure: float, flow: float,
                            acoustic: float) -> np.ndarray:
        """Push new reading and return feature vector as (1, 10) array."""
        buf = self._get_buf(sensor_id)

        prev_p = buf[-1][0] if buf else pressure
        prev_f = buf[-1][1] if buf else flow
        buf.append((pressure, flow, acoustic))

        pressures  = [x[0] for x in buf]
        acoustics  = [x[2] for x in buf]
        r_mean = float(np.mean(pressures))
        r_std  = float(np.std(pressures)) if len(pressures) > 1 else 0.2
        a_var  = float(np.var(acoustics))  if len(acoustics) > 1 else 0.1

        return build_single_feature_vector(
            pressure, flow, acoustic,
            prev_pressure=prev_p, prev_flow=prev_f,
            rolling_p_mean=r_mean, rolling_p_std=r_std,
            rolling_a_var=a_var,
        )


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from simulation.data_generator import generate_synthetic_data

    df = generate_synthetic_data(n_sensors=3, n_samples=20)
    enriched = engineer_features(df)
    print(enriched[["sensor_id", "timestamp"] + FEATURE_COLS].head(15).to_string())
    print(f"\nFeature columns: {FEATURE_COLS}")

    # Test live tracker
    tracker = SensorStateTracker()
    for _ in range(6):
        vec = tracker.update_and_extract("node_A", 30.0, 20.0, 1.5)
    print(f"\nLive feature vector shape: {vec.shape}")
    print(f"Values: {vec.round(4)}")
