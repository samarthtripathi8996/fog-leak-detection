# =============================================================================
# simulation/sensor_stream.py — Convert WNTR output to a live sensor stream
# =============================================================================
# Provides an iterator / generator that yields one sensor reading per call,
# mimicking a real-time IoT data stream from the simulated network.
#
# Used by mqtt/publisher.py to feed the MQTT broker.
# =============================================================================

import time
import json
import logging
import itertools
import numpy as np
import pandas as pd
from typing import Iterator

logger = logging.getLogger(__name__)


class SensorStream:
    """
    Wraps a DataFrame of pre-simulated sensor readings and exposes them as a
    repeating infinite iterator.  Each next() call returns a JSON-serialisable
    dict that matches the MQTT message schema.

    Parameters
    ----------
    df : pd.DataFrame
        Output from wntr_simulator.simulate_network()
    loop : bool
        If True (default) the stream wraps around to the beginning once all
        readings have been emitted — simulating continuous operation.
    """

    def __init__(self, df: pd.DataFrame, loop: bool = True):
        self._df   = df.reset_index(drop=True)
        self._loop = loop
        self._iter = self._make_iter()
        logger.info("SensorStream ready: %d records, loop=%s",
                    len(df), loop)

    # ── Internal iterator factory ─────────────────────────────────────────────

    def _make_iter(self) -> Iterator[dict]:
        source = (
            itertools.cycle(range(len(self._df)))
            if self._loop
            else range(len(self._df))
        )
        for idx in source:
            row = self._df.iloc[idx]
            yield self._row_to_message(row)

    # ── Message builder ───────────────────────────────────────────────────────

    @staticmethod
    def _row_to_message(row: pd.Series) -> dict:
        """Convert a DataFrame row to the MQTT JSON message schema."""
        return {
            "sensor_id": str(row["sensor_id"]),
            "pressure":  float(round(row["pressure"],  4)),
            "flow":      float(round(row["flow"],      4)),
            "acoustic":  float(round(row["acoustic"],  4)),
            "timestamp": int(row["timestamp"]) if "timestamp" in row else int(time.time()),
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def next(self) -> dict:
        """Return the next sensor reading as a dict."""
        return next(self._iter)

    def next_json(self) -> str:
        """Return the next sensor reading as a JSON string."""
        return json.dumps(self.next())

    def stream(self, interval_sec: float = 2.0) -> Iterator[dict]:
        """
        Generator that yields readings at the given interval.
        Suitable for use in a background thread:

            for msg in stream.stream(interval_sec=2):
                client.publish("water/sensors", json.dumps(msg))
        """
        while True:
            msg = self.next()
            yield msg
            time.sleep(interval_sec)

    # ── Metadata ──────────────────────────────────────────────────────────────

    @property
    def sensor_ids(self) -> list[str]:
        return sorted(self._df["sensor_id"].unique().tolist())

    @property
    def num_records(self) -> int:
        return len(self._df)


# ── Standalone demo ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    logging.basicConfig(level=logging.INFO)

    from simulation.wntr_simulator import simulate_network
    df     = simulate_network()
    stream = SensorStream(df)

    print("Streaming 5 sample messages:")
    for i, msg in enumerate(stream.stream(interval_sec=0.5)):
        print(json.dumps(msg, indent=2))
        if i >= 4:
            break
