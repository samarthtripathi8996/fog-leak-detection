# =============================================================================
# simulation/data_generator.py — Synthetic sensor data generator
# =============================================================================
# Generates realistic water network sensor time-series without needing WNTR
# or the BattLeDIM dataset.  Used as a fallback and for fast unit tests.
#
# Normal operating regime:
#   pressure  ~ N(31, 1.5) m
#   flow      ~ N(20, 2.0) L/s
#   acoustic  ~ N(1.5, 0.3)
#
# Leak events (probability = SYNTHETIC_LEAK_PROB per timestep):
#   pressure  drops ~30 %
#   flow      spikes ~50 %
#   acoustic  spikes ~3×
#   duration  3–8 timesteps
#
# Run standalone:
#   python simulation/data_generator.py
# =============================================================================

import os
import sys
import logging
import numpy as np
import pandas as pd
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (SYNTHETIC_N_SAMPLES, SYNTHETIC_LEAK_PROB,
                    SIMULATION_INTERVAL, NOISE_STDDEV, NUM_SENSORS)

logger = logging.getLogger(__name__)


# ── Core generator ────────────────────────────────────────────────────────────

def generate_synthetic_data(
        n_sensors:    int   = NUM_SENSORS,
        n_samples:    int   = SYNTHETIC_N_SAMPLES,
        leak_prob:    float = SYNTHETIC_LEAK_PROB,
        interval_sec: int   = SIMULATION_INTERVAL,
        noise_std:    float = NOISE_STDDEV,
        seed:         Optional[int] = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic sensor DataFrame.

    Parameters
    ----------
    n_sensors    : number of virtual sensor nodes
    n_samples    : time-steps per sensor
    leak_prob    : probability a given timestep starts a leak event
    interval_sec : seconds between timesteps
    noise_std    : Gaussian noise std applied to every reading
    seed         : random seed for reproducibility (None = random)

    Returns
    -------
    DataFrame with columns:
        sensor_id, pressure, flow, acoustic, timestamp, label
        label: 0 = normal, 1 = anomaly/leak
    """
    rng  = np.random.default_rng(seed)
    rows = []
    base_time = 1_700_000_000   # fixed epoch start for reproducibility

    for s_idx in range(n_sensors):
        sensor_id = f"node_{100 + s_idx}"
        in_leak   = False
        leak_remaining = 0

        # Slight per-sensor baseline variation (real networks differ by node)
        p_base = rng.uniform(28, 34)
        f_base = rng.uniform(17, 23)
        a_base = rng.uniform(1.2, 1.8)

        for t in range(n_samples):
            timestamp = base_time + t * interval_sec

            # ── Leak state machine ─────────────────────────────────────────
            if not in_leak and rng.random() < leak_prob:
                in_leak        = True
                leak_remaining = int(rng.integers(3, 9))

            label = 1 if in_leak else 0

            if in_leak:
                # Leak multipliers — pressure falls, flow and acoustic rise
                p_mult = rng.uniform(0.55, 0.75)
                f_mult = rng.uniform(1.35, 1.65)
                a_mult = rng.uniform(2.5,  4.0)
                leak_remaining -= 1
                if leak_remaining <= 0:
                    in_leak = False
            else:
                p_mult = f_mult = a_mult = 1.0

            # ── Add diurnal pattern (demand peaks at hour 8 and 18) ────────
            hour = (t % (86400 // interval_sec)) * (interval_sec / 3600)
            diurnal = 1.0 + 0.08 * (
                np.sin(2 * np.pi * (hour - 8)  / 24) +
                np.sin(2 * np.pi * (hour - 18) / 24)
            )

            pressure = max(0, p_base * p_mult * diurnal +
                           rng.normal(0, noise_std))
            flow     = max(0, f_base * f_mult * diurnal +
                           rng.normal(0, noise_std * 0.5))
            acoustic = max(0, a_base * a_mult +
                           rng.normal(0, noise_std * 0.2))

            rows.append({
                "sensor_id": sensor_id,
                "pressure":  round(pressure, 4),
                "flow":      round(flow,     4),
                "acoustic":  round(acoustic, 4),
                "timestamp": timestamp,
                "label":     label,
            })

    df = pd.DataFrame(rows)
    n_leak = df["label"].sum()
    logger.info(
        "Synthetic data: %d sensors × %d samples = %d rows | leaks: %d (%.1f%%)",
        n_sensors, n_samples, len(df), n_leak, 100 * n_leak / len(df)
    )
    return df


# ── Multi-leak scenario generator ────────────────────────────────────────────

def generate_multi_leak_scenario(
        n_sensors:  int = NUM_SENSORS,
        n_leaks:    int = 3,
        n_samples:  int = 500,
        seed:       Optional[int] = 7,
) -> pd.DataFrame:
    """
    Inject exactly n_leaks simultaneous events at random sensors/times.
    Useful for testing the fog decision engine's correlation rule.
    """
    rng  = np.random.default_rng(seed)
    df   = generate_synthetic_data(n_sensors, n_samples,
                                    leak_prob=0.0, seed=seed)  # all normal first

    sensor_ids = df["sensor_id"].unique().tolist()
    chosen     = rng.choice(sensor_ids, size=min(n_leaks, len(sensor_ids)),
                             replace=False)

    for sid in chosen:
        mask  = df["sensor_id"] == sid
        start = int(rng.integers(10, n_samples - 20))
        dur   = int(rng.integers(5, 15))
        idx   = df[mask].index[start: start + dur]

        df.loc[idx, "pressure"] *= rng.uniform(0.55, 0.70)
        df.loc[idx, "flow"]     *= rng.uniform(1.35, 1.65)
        df.loc[idx, "acoustic"] *= rng.uniform(2.5,  4.0)
        df.loc[idx, "label"]     = 1
        logger.info("Multi-leak: injected at %s [t=%d–%d]",
                    sid, start, start + dur)

    return df


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    df = generate_synthetic_data(n_sensors=4, n_samples=50)
    print(df.head(12).to_string())
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")

    df2 = generate_multi_leak_scenario(n_sensors=6, n_leaks=3, n_samples=100)
    print(f"\nMulti-leak scenario leaks: {df2['label'].sum()}")
