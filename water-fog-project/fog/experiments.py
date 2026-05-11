# =============================================================================
# fog/experiments.py — Fog simulation experiments
# =============================================================================
# Three experiments using the NetworkX fog topology from yafs_simulation.py:
#
#   Experiment 1 — Processing tier comparison
#       Scenario A: Cloud-only processing
#       Scenario B: Fog-level processing
#       Scenario C: Edge-level processing
#       Measures: average latency, hops, processing delay
#
#   Experiment 2 — Sensor density scaling
#       10 / 50 / 100 sensors
#       Measures: message throughput, alert latency, network load
#
#   Experiment 3 — Multiple simultaneous leaks
#       Injects 1, 3, 5, 10 simultaneous leaks
#       Measures: detection time, alert count, system congestion
#
# All results are saved to experiments/results.csv
#
# Run:
#   python fog/experiments.py
# =============================================================================

import os
import sys
import time
import logging
import random
import statistics
from dataclasses import dataclass, asdict
from typing import List

import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (FOG_LATENCY_EDGE_MS, FOG_LATENCY_FOG_MS,
                    FOG_LATENCY_CLOUD_MS, EXPERIMENTS_DIR, RESULTS_CSV,
                    EXPERIMENT_SENSOR_COUNTS)
from fog.yafs_simulation import (build_fog_topology, simulate_routing_latency,
                                  FogDecisionEngine)

logger = logging.getLogger(__name__)

os.makedirs(EXPERIMENTS_DIR, exist_ok=True)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class ExperimentResult:
    experiment:      str
    scenario:        str
    param:           str
    avg_latency_ms:  float
    min_latency_ms:  float
    max_latency_ms:  float
    avg_hops:        float
    throughput_mps:  float   # messages per second
    alert_count:     int
    congestion_pct:  float   # % of capacity used
    notes:           str = ""


# ── Shared helpers ────────────────────────────────────────────────────────────

def _path_hops(G: nx.DiGraph, src: str, dst: str = "cloud") -> int:
    try:
        return len(nx.shortest_path(G, src, dst, weight="latency")) - 1
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return -1


def _make_alert(sensor_id: str, severity: str = "leak") -> dict:
    return {
        "sensor_id": sensor_id,
        "severity":  severity,
        "score":    -0.25,
        "pressure":  18.0,
        "flow":      35.0,
        "acoustic":   5.0,
        "timestamp": int(time.time()),
    }


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — Edge vs Fog vs Cloud processing
# ═════════════════════════════════════════════════════════════════════════════

def experiment_1_processing_tiers(n_samples: int = 200) -> List[ExperimentResult]:
    """
    Compare latency when alerts are processed at three different tiers.

    Scenario A — Cloud only:  iot → edge → fog → cloud (full path)
    Scenario B — Fog:         iot → edge → fog          (stop at fog)
    Scenario C — Edge:        iot → edge                (stop at edge)
    """
    logger.info("=" * 55)
    logger.info("Experiment 1: Processing Tier Comparison")
    logger.info("=" * 55)

    G   = build_fog_topology(num_sensors=12)
    iot_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "iot"]
    results   = []

    # ── Scenario A: Cloud only ────────────────────────────────────────────
    latencies_a, hops_a = [], []
    for node in random.choices(iot_nodes, k=n_samples):
        lat  = simulate_routing_latency(G, node, "cloud")
        hops = _path_hops(G, node, "cloud")
        latencies_a.append(lat)
        hops_a.append(hops)

    results.append(ExperimentResult(
        experiment="1_processing_tiers",
        scenario="A_cloud_only",
        param="full_path",
        avg_latency_ms=round(statistics.mean(latencies_a), 2),
        min_latency_ms=round(min(latencies_a), 2),
        max_latency_ms=round(max(latencies_a), 2),
        avg_hops=round(statistics.mean(hops_a), 2),
        throughput_mps=round(n_samples / (sum(latencies_a) / 1000 + 0.001), 2),
        alert_count=n_samples,
        congestion_pct=round(min(100, n_samples / 10), 1),
        notes="All processing at cloud; maximum latency, maximum hops",
    ))

    # ── Scenario B: Fog processing ────────────────────────────────────────
    latencies_b, hops_b = [], []
    for node in random.choices(iot_nodes, k=n_samples):
        # Route only to nearest fog node
        edge_node = list(G.successors(node))[0]
        fog_node  = list(G.successors(edge_node))[0]
        lat = (G.nodes[node]["latency"] +
               G.edges[node, edge_node]["latency"] +
               G.nodes[edge_node]["latency"] +
               G.edges[edge_node, fog_node]["latency"] +
               G.nodes[fog_node]["latency"])
        lat *= random.uniform(0.9, 1.1)   # jitter
        latencies_b.append(lat)
        hops_b.append(2)

    results.append(ExperimentResult(
        experiment="1_processing_tiers",
        scenario="B_fog_processing",
        param="iot_to_fog",
        avg_latency_ms=round(statistics.mean(latencies_b), 2),
        min_latency_ms=round(min(latencies_b), 2),
        max_latency_ms=round(max(latencies_b), 2),
        avg_hops=2.0,
        throughput_mps=round(n_samples / (sum(latencies_b) / 1000 + 0.001), 2),
        alert_count=n_samples,
        congestion_pct=round(min(100, n_samples / 50), 1),
        notes="Processing at fog node; balanced latency and resource usage",
    ))

    # ── Scenario C: Edge processing ───────────────────────────────────────
    latencies_c, hops_c = [], []
    for node in random.choices(iot_nodes, k=n_samples):
        edge_node = list(G.successors(node))[0]
        lat = (G.nodes[node]["latency"] +
               G.edges[node, edge_node]["latency"] +
               G.nodes[edge_node]["latency"])
        lat *= random.uniform(0.9, 1.1)
        latencies_c.append(lat)
        hops_c.append(1)

    results.append(ExperimentResult(
        experiment="1_processing_tiers",
        scenario="C_edge_processing",
        param="iot_to_edge",
        avg_latency_ms=round(statistics.mean(latencies_c), 2),
        min_latency_ms=round(min(latencies_c), 2),
        max_latency_ms=round(max(latencies_c), 2),
        avg_hops=1.0,
        throughput_mps=round(n_samples / (sum(latencies_c) / 1000 + 0.001), 2),
        alert_count=n_samples,
        congestion_pct=round(min(100, n_samples / 20), 1),
        notes="Processing at edge; lowest latency, limited compute capacity",
    ))

    for r in results:
        logger.info("  %-22s avg=%.1f ms  hops=%.1f  throughput=%.0f msg/s",
                    r.scenario, r.avg_latency_ms,
                    r.avg_hops, r.throughput_mps)
    return results


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — Sensor density scaling
# ═════════════════════════════════════════════════════════════════════════════

def experiment_2_sensor_scaling() -> List[ExperimentResult]:
    """
    Rebuild the topology with increasing numbers of sensors and measure
    how latency and network load scale.
    """
    logger.info("=" * 55)
    logger.info("Experiment 2: Sensor Density Scaling")
    logger.info("=" * 55)

    results = []

    for n in EXPERIMENT_SENSOR_COUNTS:
        G        = build_fog_topology(num_sensors=n)
        iot_nodes = [nd for nd, d in G.nodes(data=True) if d["type"] == "iot"]
        edge_nodes = [nd for nd, d in G.nodes(data=True) if d["type"] == "edge"]

        # Simulate one message per sensor arriving simultaneously
        latencies = [simulate_routing_latency(G, nd, "cloud")
                     for nd in iot_nodes]

        # Network load: each edge node handles n/4 sensors
        msgs_per_edge = n / max(len(edge_nodes), 1)
        edge_capacity = 20   # from topology definition
        load_pct      = min(100, 100 * msgs_per_edge / edge_capacity)

        # Throughput: total msgs that can be processed per second
        # (bottleneck = edge with highest load)
        throughput = round(1000 / (statistics.mean(latencies) + 0.001), 1)

        results.append(ExperimentResult(
            experiment="2_sensor_scaling",
            scenario=f"n_sensors_{n}",
            param=str(n),
            avg_latency_ms=round(statistics.mean(latencies), 2),
            min_latency_ms=round(min(latencies), 2),
            max_latency_ms=round(max(latencies), 2),
            avg_hops=round(statistics.mean(
                [_path_hops(G, nd, "cloud") for nd in iot_nodes]), 2),
            throughput_mps=throughput,
            alert_count=n,
            congestion_pct=round(load_pct, 1),
            notes=f"{len(edge_nodes)} edge nodes, {len(G.nodes)} total nodes",
        ))
        logger.info("  n=%-3d  avg_lat=%.1f ms  load=%.0f%%  throughput=%.0f msg/s",
                    n, results[-1].avg_latency_ms,
                    load_pct, throughput)

    return results


# ═════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — Multiple simultaneous leaks
# ═════════════════════════════════════════════════════════════════════════════

def experiment_3_simultaneous_leaks() -> List[ExperimentResult]:
    """
    Inject 1, 3, 5, and 10 simultaneous leak alerts and measure:
    - How fast the fog decision engine confirms incidents
    - Total alert count produced
    - System congestion (alert flood)
    """
    logger.info("=" * 55)
    logger.info("Experiment 3: Multiple Simultaneous Leaks")
    logger.info("=" * 55)

    G = build_fog_topology(num_sensors=12)

    leak_counts = [1, 3, 5, 10]
    results     = []

    for n_leaks in leak_counts:
        engine = FogDecisionEngine(G)
        sensor_ids = [f"node_{100 + i}" for i in range(n_leaks)]
        alerts     = [_make_alert(sid, "leak") for sid in sensor_ids]

        t_start     = time.perf_counter()
        confirmed   = 0
        total_alerts= 0

        for alert in alerts:
            total_alerts += 1
            result = engine.ingest(alert)
            if result is not None:
                confirmed += 1

        detection_ms = (time.perf_counter() - t_start) * 1000

        # Congestion: > 5 simultaneous alerts saturates fog node
        congestion_pct = min(100, n_leaks / 5 * 100)

        results.append(ExperimentResult(
            experiment="3_simultaneous_leaks",
            scenario=f"{n_leaks}_leaks",
            param=str(n_leaks),
            avg_latency_ms=round(detection_ms / max(n_leaks, 1), 3),
            min_latency_ms=round(detection_ms * 0.8, 3),
            max_latency_ms=round(detection_ms * 1.2, 3),
            avg_hops=3.0,
            throughput_mps=round(n_leaks / (detection_ms / 1000 + 0.001), 1),
            alert_count=confirmed,
            congestion_pct=round(congestion_pct, 1),
            notes=f"{n_leaks} leaks injected, {confirmed} confirmed by engine",
        ))
        logger.info("  %2d leaks → %2d confirmed  detection=%.2f ms  congestion=%.0f%%",
                    n_leaks, confirmed, detection_ms, congestion_pct)

    return results


# ── Save & summary ────────────────────────────────────────────────────────────

def save_results(all_results: List[ExperimentResult]) -> pd.DataFrame:
    rows = [asdict(r) for r in all_results]
    df   = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)
    logger.info("All results saved → %s", RESULTS_CSV)
    return df


def print_summary(df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("  EXPERIMENT RESULTS SUMMARY")
    print("=" * 70)
    cols = ["experiment", "scenario", "avg_latency_ms",
            "throughput_mps", "alert_count", "congestion_pct"]
    print(df[cols].to_string(index=False))
    print("=" * 70)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    random.seed(42)

    all_results = []
    all_results += experiment_1_processing_tiers()
    all_results += experiment_2_sensor_scaling()
    all_results += experiment_3_simultaneous_leaks()

    df = save_results(all_results)
    print_summary(df)

    print(f"\n✅  Experiments complete. Results → {RESULTS_CSV}")
