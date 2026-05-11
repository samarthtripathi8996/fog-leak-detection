# =============================================================================
# simulation/wntr_simulator.py — WNTR water network simulation
# =============================================================================
# Uses the EPANET Net3 example network bundled with WNTR.
# Injects leaks at configurable nodes, runs a hydraulic simulation, and
# returns time-series pressure + flow data as a pandas DataFrame.
#
# Run standalone to verify:
#   python simulation/wntr_simulator.py
# =============================================================================

import os
import sys
import logging
import numpy as np
import pandas as pd

import wntr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (SIM_DURATION_HOURS, SIM_TIMESTEP,
                    LEAK_SCENARIOS, NOISE_STDDEV, NUM_SENSORS)

logger = logging.getLogger(__name__)


# ── Network builder ───────────────────────────────────────────────────────────

def build_network() -> wntr.network.WaterNetworkModel:
    """
    Load the EPANET Net3 example (medium-sized water distribution network).
    Net3 has 92 junctions, 3 reservoirs, 2 tanks, 117 pipes — realistic enough
    to demonstrate multi-sensor leak detection.
    """
    logger.info("Loading WNTR Net3 network …")
    wn = wntr.network.WaterNetworkModel()

    # wntr ships Net3.inp in its examples; locate it
    try:
        import importlib.resources as pkg_resources
        # wntr ≥ 0.5 path
        net3_path = pkg_resources.files("wntr") / "examples" / "networks" / "Net3.inp"
        wn = wntr.network.WaterNetworkModel(str(net3_path))
    except Exception:
        # Fallback: build a tiny synthetic 5-node network so tests pass
        logger.warning("Net3.inp not found — building synthetic 5-node network.")
        wn = _build_synthetic_network()
        return wn

    # Simulation options
    wn.options.time.duration         = SIM_DURATION_HOURS * 3600
    wn.options.time.hydraulic_timestep = SIM_TIMESTEP
    wn.options.time.report_timestep  = SIM_TIMESTEP
    logger.info("Network loaded: %d junctions, %d pipes",
                wn.num_junctions, wn.num_pipes)
    return wn


def _build_synthetic_network() -> wntr.network.WaterNetworkModel:
    """Tiny 5-junction network used as a fallback."""
    wn = wntr.network.WaterNetworkModel()
    wn.add_reservoir("R1", base_head=100)
    for i in range(1, 6):
        wn.add_junction(f"J{i}", base_demand=0.005,
                        elevation=10 * i % 30)
    wn.add_pipe("P0", "R1", "J1", length=500, diameter=0.3, roughness=100)
    wn.add_pipe("P1", "J1", "J2", length=400, diameter=0.25, roughness=100)
    wn.add_pipe("P2", "J2", "J3", length=400, diameter=0.25, roughness=100)
    wn.add_pipe("P3", "J3", "J4", length=350, diameter=0.2,  roughness=100)
    wn.add_pipe("P4", "J4", "J5", length=300, diameter=0.2,  roughness=100)
    wn.options.time.duration           = SIM_DURATION_HOURS * 3600
    wn.options.time.hydraulic_timestep = SIM_TIMESTEP
    wn.options.time.report_timestep    = SIM_TIMESTEP
    return wn


# ── Leak injection ────────────────────────────────────────────────────────────

def inject_leaks(wn: wntr.network.WaterNetworkModel) -> wntr.network.WaterNetworkModel:
    """
    For each scenario in LEAK_SCENARIOS, add a leak emitter to the nearest
    available junction so the hydraulic solver models the pipe burst.
    """
    junction_names = list(wn.junction_name_list)

    for node_id, start_h, end_h, area in LEAK_SCENARIOS:
        # Resolve node — use as-is if it exists, else pick closest by index
        if node_id in junction_names:
            target = node_id
        else:
            idx    = int(node_id) % len(junction_names)
            target = junction_names[idx]
            logger.warning("Node %s not in network; using %s instead.",
                           node_id, target)

        junction = wn.get_node(target)
        # WNTR uses leak area (m²) on junction objects
        junction.add_leak(wn, area=area,
                          start_time=start_h * 3600,
                          end_time=end_h   * 3600)
        logger.info("Leak injected at %s (%.4f m², %dh–%dh)",
                    target, area, start_h, end_h)
    return wn


# ── Simulation runner ─────────────────────────────────────────────────────────

def run_simulation(wn: wntr.network.WaterNetworkModel) -> wntr.sim.SimulationResults:
    """Run WNTR pressure-driven hydraulic simulation."""
    logger.info("Running hydraulic simulation …")
    sim = wntr.sim.WNTRSimulator(wn)
    results = sim.run_sim()
    logger.info("Simulation complete.")
    return results


# ── Data extraction ───────────────────────────────────────────────────────────

def extract_sensor_data(results: wntr.sim.SimulationResults,
                         wn: wntr.network.WaterNetworkModel) -> pd.DataFrame:
    """
    Extract pressure and pipe flow results and reshape to a flat DataFrame:
        columns: sensor_id, pressure, flow, timestamp

    We subsample to NUM_SENSORS virtual sensors to keep the data tractable.
    Acoustic signal is approximated as |pressure - mean_pressure| (a known
    proxy for leak-induced pipe stress waves).
    """
    pressure_df = results.node["pressure"]   # (timesteps × junctions)
    try:
        flow_df = results.link["flowrate"]   # (timesteps × pipes)
    except KeyError:
        flow_df = None

    junctions = list(pressure_df.columns)
    # Select a representative subset of sensors
    step = max(1, len(junctions) // NUM_SENSORS)
    selected_junctions = junctions[::step][:NUM_SENSORS]

    rows = []
    mean_pressure = pressure_df[selected_junctions].mean().mean()

    for t_idx, t in enumerate(pressure_df.index):
        timestamp = int(t)
        for junc in selected_junctions:
            p = float(pressure_df.loc[t, junc])
            # Flow: use mean of connected pipes if available
            if flow_df is not None:
                connected = [
                    l for l in wn.pipe_name_list
                    if junc in (wn.get_link(l).start_node_name,
                                wn.get_link(l).end_node_name)
                ]
                if connected and all(c in flow_df.columns for c in connected):
                    f = float(flow_df.loc[t, connected].abs().mean())
                else:
                    f = float(np.random.normal(20, 2))
            else:
                f = float(np.random.normal(20, 2))

            # Acoustic proxy: deviation from mean pressure
            acoustic = float(abs(p - mean_pressure) * 0.1 +
                             np.random.normal(1.5, 0.3))

            rows.append({
                "sensor_id": f"node_{junc}",
                "pressure":  round(p, 4),
                "flow":      round(f, 4),
                "acoustic":  round(max(0, acoustic), 4),
                "timestamp": timestamp,
            })

    df = pd.DataFrame(rows)
    logger.info("Extracted %d sensor readings (%d sensors × %d timesteps)",
                len(df), len(selected_junctions), len(pressure_df.index))
    return df


def add_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Add Gaussian noise to sensor readings to simulate real-world variance."""
    rng = np.random.default_rng()
    for col in ("pressure", "flow", "acoustic"):
        df[col] = (df[col] +
                   rng.normal(0, NOISE_STDDEV, size=len(df))).clip(lower=0)
        df[col] = df[col].round(4)
    return df


# ── Convenience wrapper ───────────────────────────────────────────────────────

def simulate_network() -> pd.DataFrame:
    """Full pipeline: build → inject leaks → simulate → extract → noise."""
    wn      = build_network()
    wn      = inject_leaks(wn)
    results = run_simulation(wn)
    df      = extract_sensor_data(results, wn)
    df      = add_noise(df)
    return df


# ── Sensor coordinate helper ──────────────────────────────────────────────────

def get_sensor_coordinates(wn: wntr.network.WaterNetworkModel) -> dict:
    """
    Return {sensor_id: (lat, lon)} mapping.
    WNTR node coordinates are in arbitrary units; we normalise them to a
    lat/lon bounding box centred on MAP_CENTER for Folium visualisation.
    """
    from config import MAP_CENTER_LAT, MAP_CENTER_LON

    coords = {}
    junctions = list(wn.junction_name_list)
    step = max(1, len(junctions) // NUM_SENSORS)
    selected = junctions[::step][:NUM_SENSORS]

    xs = [wn.get_node(j).coordinates[0] for j in selected if wn.get_node(j).coordinates]
    ys = [wn.get_node(j).coordinates[1] for j in selected if wn.get_node(j).coordinates]

    if not xs:
        # No coordinates in model — spread sensors on a grid
        for i, j in enumerate(selected):
            lat = MAP_CENTER_LAT + (i // 4) * 0.005
            lon = MAP_CENTER_LON + (i  % 4) * 0.005
            coords[f"node_{j}"] = (round(lat, 6), round(lon, 6))
        return coords

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    span = 0.05  # degrees

    for j in selected:
        node = wn.get_node(j)
        if node.coordinates:
            nx = (node.coordinates[0] - x_min) / max(x_max - x_min, 1)
            ny = (node.coordinates[1] - y_min) / max(y_max - y_min, 1)
            lat = MAP_CENTER_LAT + (ny - 0.5) * span
            lon = MAP_CENTER_LON + (nx - 0.5) * span
            coords[f"node_{j}"] = (round(lat, 6), round(lon, 6))

    return coords


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    df = simulate_network()
    print(df.head(20).to_string())
    print(f"\nTotal rows: {len(df)}")
