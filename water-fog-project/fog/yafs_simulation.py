# =============================================================================
# fog/yafs_simulation.py — Fog-layer topology & decision engine
# =============================================================================
# Models the IoT → Edge → Fog → Cloud hierarchy using NetworkX graphs
# (YAFS-compatible topology format) and simulates realistic routing latency.
#
# Also implements the Fog Decision Engine that:
#   - Aggregates alerts from multiple edge nodes
#   - Applies correlation logic to confirm/dismiss detections
#   - Promotes confirmed leaks to cloud-level incident records
#
# Run standalone:
#   python fog/yafs_simulation.py
# =============================================================================

import os
import sys
import time
import json
import logging
import random
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from typing import Optional

import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (FOG_LATENCY_EDGE_MS, FOG_LATENCY_FOG_MS,
                    FOG_LATENCY_CLOUD_MS, NUM_SENSORS)

logger = logging.getLogger(__name__)


# ── Topology builder ──────────────────────────────────────────────────────────

def build_fog_topology(num_sensors: int = NUM_SENSORS) -> nx.DiGraph:
    """
    Build a directed graph representing the Fog–Edge hierarchy:

        IoT sensors (leaf nodes)
            ↓
        Edge nodes   (1 per 3 sensors)
            ↓
        Fog node     (1 per system)
            ↓
        Cloud node   (1 global)

    Node attributes:
        type      — 'iot' | 'edge' | 'fog' | 'cloud'
        latency   — processing latency in ms
        capacity  — max concurrent tasks

    Edge weights represent transmission latency (ms).
    """
    G = nx.DiGraph()

    # Cloud
    G.add_node("cloud", type="cloud",
               latency=FOG_LATENCY_CLOUD_MS, capacity=1000)

    # Fog node
    G.add_node("fog_0", type="fog",
               latency=FOG_LATENCY_FOG_MS, capacity=100)
    G.add_edge("fog_0", "cloud", latency=50)

    # Edge nodes (1 per 3 sensors)
    num_edges = max(1, num_sensors // 3)
    for e in range(num_edges):
        en = f"edge_{e}"
        G.add_node(en, type="edge",
                   latency=FOG_LATENCY_EDGE_MS, capacity=20)
        G.add_edge(en, "fog_0", latency=FOG_LATENCY_FOG_MS)

    # IoT sensor nodes
    for s in range(num_sensors):
        sn = f"iot_{s}"
        edge_id = s // 3
        en = f"edge_{min(edge_id, num_edges - 1)}"
        G.add_node(sn, type="iot", latency=1, capacity=1)
        G.add_edge(sn, en, latency=5)

    logger.info("Fog topology: %d nodes, %d edges",
                G.number_of_nodes(), G.number_of_edges())
    return G


def simulate_routing_latency(G: nx.DiGraph,
                              source: str,
                              target: str = "cloud") -> float:
    """
    Compute end-to-end latency (ms) along the shortest path from source to
    target, summing both node processing latency and link transmission latency.
    """
    try:
        path = nx.shortest_path(G, source=source, target=target,
                                weight="latency")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return float("inf")

    total = 0.0
    for node in path:
        total += G.nodes[node].get("latency", 0)
    for u, v in zip(path[:-1], path[1:]):
        total += G.edges[u, v].get("latency", 0)

    # Add small random jitter (±10 %)
    jitter = random.uniform(-0.1, 0.1) * total
    return round(total + jitter, 2)


# ── Alert data structures ─────────────────────────────────────────────────────

@dataclass
class FogAlert:
    sensor_id: str
    severity:  str
    score:     float
    pressure:  float
    flow:      float
    acoustic:  float
    timestamp: int
    latency_ms: float = 0.0
    confirmed: bool   = False


# ── Fog Decision Engine ───────────────────────────────────────────────────────

class FogDecisionEngine:
    """
    Aggregates alerts arriving from edge nodes and applies two rules:

    1. **Threshold rule**: A single 'leak' severity alert is immediately
       promoted as a confirmed incident.

    2. **Correlation rule**: Two or more 'anomaly' alerts from different
       sensors within a 60-second window are promoted as a confirmed incident.

    Confirmed incidents are written to the database and optionally forwarded
    to the cloud (simulated here as a log entry with routing latency).
    """

    CORRELATION_WINDOW_SEC = 60

    def __init__(self, topology: nx.DiGraph):
        self._topo      = topology
        self._buffer    = deque()     # (timestamp, FogAlert)
        self._incidents = []          # confirmed incidents list
        self._lock      = threading.Lock()

        from database.db import init_db
        init_db()
        logger.info("FogDecisionEngine initialised.")

    def ingest(self, alert_dict: dict) -> Optional[FogAlert]:
        """
        Process one alert from an edge node.
        Returns a FogAlert if it was confirmed as an incident, else None.
        """
        # Estimate which IoT node this sensor maps to
        sensor_idx = _sensor_index(alert_dict.get("sensor_id", "iot_0"),
                                   NUM_SENSORS)
        iot_node   = f"iot_{sensor_idx}"
        latency    = simulate_routing_latency(self._topo, iot_node)

        alert = FogAlert(
            sensor_id  = alert_dict.get("sensor_id", "unknown"),
            severity   = alert_dict.get("severity",  "anomaly"),
            score      = float(alert_dict.get("score", 0)),
            pressure   = float(alert_dict.get("pressure", 30)),
            flow       = float(alert_dict.get("flow",     20)),
            acoustic   = float(alert_dict.get("acoustic", 1.5)),
            timestamp  = int(alert_dict.get("timestamp", time.time())),
            latency_ms = latency,
        )

        logger.info("FogEngine ingest: %s severity=%s latency=%.1f ms",
                    alert.sensor_id, alert.severity, latency)

        with self._lock:
            confirmed = self._evaluate(alert)

        if confirmed:
            self._record_incident(alert)
            return alert
        return None

    def _evaluate(self, alert: FogAlert) -> bool:
        """Apply correlation / threshold rules."""
        # Rule 1: Immediate confirmation for 'leak'
        if alert.severity == "leak":
            alert.confirmed = True
            logger.warning("⚡ INCIDENT confirmed (threshold rule): %s",
                           alert.sensor_id)
            return True

        # Rule 2: Correlation — look for other anomalies in window
        now = time.time()
        self._buffer.append((now, alert))

        # Evict old entries outside correlation window
        while (self._buffer and
               now - self._buffer[0][0] > self.CORRELATION_WINDOW_SEC):
            self._buffer.popleft()

        # Count distinct sensors with recent anomalies
        recent_sensors = {a.sensor_id
                          for _, a in self._buffer
                          if a.severity in ("anomaly", "leak")}
        if len(recent_sensors) >= 2:
            alert.confirmed = True
            logger.warning("⚡ INCIDENT confirmed (correlation rule): %s",
                           sorted(recent_sensors))
            return True

        return False

    def _record_incident(self, alert: FogAlert) -> None:
        """Persist confirmed incident and simulate cloud forwarding."""
        self._incidents.append(asdict(alert))
        cloud_latency = simulate_routing_latency(self._topo, "fog_0", "cloud")
        logger.warning(
            "📡 INCIDENT forwarded to cloud (%.1f ms): %s [%s]",
            cloud_latency, alert.sensor_id, alert.severity.upper()
        )

    @property
    def incidents(self) -> list[dict]:
        return list(self._incidents)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sensor_index(sensor_id: str, num_sensors: int) -> int:
    """Map 'node_XXX' or similar ID to [0, num_sensors)."""
    digits = "".join(c for c in sensor_id if c.isdigit())
    return int(digits) % num_sensors if digits else 0


# ── Topology visualisation helper ─────────────────────────────────────────────

def topology_summary(G: nx.DiGraph) -> str:
    lines = ["Fog Topology Summary", "=" * 40]
    for node_type in ("cloud", "fog", "edge", "iot"):
        nodes = [n for n, d in G.nodes(data=True) if d.get("type") == node_type]
        lines.append(f"  {node_type:6s}: {len(nodes)} nodes — {nodes[:5]}"
                     + (" …" if len(nodes) > 5 else ""))
    lines.append(f"  Total edges: {G.number_of_edges()}")
    return "\n".join(lines)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    G = build_fog_topology()
    print(topology_summary(G))

    # Simulate a few ingested alerts
    engine = FogDecisionEngine(G)

    test_alerts = [
        {"sensor_id": "node_107", "severity": "anomaly", "score": -0.08,
         "pressure": 22.0, "flow": 28.0, "acoustic": 3.5, "timestamp": int(time.time())},
        {"sensor_id": "node_169", "severity": "anomaly", "score": -0.09,
         "pressure": 23.0, "flow": 27.0, "acoustic": 3.2, "timestamp": int(time.time())},
        {"sensor_id": "node_200", "severity": "leak",    "score": -0.25,
         "pressure": 18.0, "flow": 35.0, "acoustic": 5.0, "timestamp": int(time.time())},
    ]

    for a in test_alerts:
        result = engine.ingest(a)
        print("Confirmed incident:", result)

    print("\nTotal incidents:", len(engine.incidents))
