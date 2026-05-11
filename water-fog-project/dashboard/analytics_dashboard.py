# =============================================================================
# dashboard/analytics_dashboard.py — Plotly analytics monitoring console
# =============================================================================
# Generates a self-contained HTML file with 6 interactive charts:
#
#   1. Pressure time-series per sensor
#   2. Flow time-series per sensor
#   3. Alerts per minute bar chart
#   4. ML model performance (precision / recall / F1)
#   5. Latency comparison: Edge vs Fog vs Cloud
#   6. Leak frequency heatmap (sensor × hour)
#   7. Fog network topology graph
#
# All charts use Plotly.js CDN — zero extra Python deps, renders in browser.
# The output is a single self-contained HTML file (~200 KB).
#
# Run:
#   python dashboard/analytics_dashboard.py
#
# Output: dashboard/analytics.html
# Then open in browser, or serve via FastAPI GET /analytics
# =============================================================================

import os
import sys
import json
import logging
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (ANALYTICS_OUTPUT_PATH, EXPERIMENTS_DIR, RESULTS_CSV,
                    MODEL_COMPARE_CSV, NUM_SENSORS)
from database.db import get_all_alerts, get_latest_readings

logger = logging.getLogger(__name__)


# ── Data loaders ──────────────────────────────────────────────────────────────

def _load_readings() -> pd.DataFrame:
    rows = get_latest_readings(limit=2000)
    if not rows:
        return pd.DataFrame(columns=["sensor_id", "pressure",
                                      "flow", "acoustic", "timestamp"])
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df


def _load_alerts() -> pd.DataFrame:
    rows = get_all_alerts(limit=2000)
    if not rows:
        return pd.DataFrame(columns=["sensor_id", "severity",
                                      "score", "timestamp"])
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df


def _load_model_results() -> pd.DataFrame:
    if os.path.exists(MODEL_COMPARE_CSV):
        return pd.read_csv(MODEL_COMPARE_CSV)
    # Return illustrative placeholder data
    return pd.DataFrame([
        {"model": "IsolationForest", "precision": 0.81, "recall": 0.76,
         "f1_score": 0.78, "fpr": 0.04, "train_sec": 0.61},
        {"model": "RandomForest",    "precision": 0.93, "recall": 0.88,
         "f1_score": 0.90, "fpr": 0.02, "train_sec": 1.12},
        {"model": "OneClassSVM",     "precision": 0.72, "recall": 0.68,
         "f1_score": 0.70, "fpr": 0.08, "train_sec": 3.84},
    ])


def _load_experiment_results() -> pd.DataFrame:
    if os.path.exists(RESULTS_CSV):
        return pd.read_csv(RESULTS_CSV)
    # Illustrative placeholder
    return pd.DataFrame([
        {"scenario": "A_cloud_only",    "avg_latency_ms": 194.7, "avg_hops": 3},
        {"scenario": "B_fog_processing","avg_latency_ms":  30.1, "avg_hops": 2},
        {"scenario": "C_edge_processing","avg_latency_ms":  6.8,  "avg_hops": 1},
    ])


# ── Chart generators (return Plotly JSON spec dicts) ─────────────────────────

def chart_pressure_timeseries(readings: pd.DataFrame) -> dict:
    sensors = readings["sensor_id"].unique()[:6]   # max 6 lines for clarity
    traces  = []
    for sid in sensors:
        sub = readings[readings["sensor_id"] == sid].sort_values("datetime")
        traces.append({
            "type": "scatter", "mode": "lines",
            "name": sid,
            "x": sub["datetime"].dt.strftime("%H:%M:%S").tolist(),
            "y": sub["pressure"].tolist(),
        })
    return {
        "data": traces,
        "layout": {
            "title": "Pressure Over Time (m)",
            "xaxis": {"title": "Time"},
            "yaxis": {"title": "Pressure (m)"},
            "legend": {"orientation": "h"},
            "margin": {"t": 40, "b": 60},
        },
    }


def chart_flow_timeseries(readings: pd.DataFrame) -> dict:
    sensors = readings["sensor_id"].unique()[:6]
    traces  = []
    for sid in sensors:
        sub = readings[readings["sensor_id"] == sid].sort_values("datetime")
        traces.append({
            "type": "scatter", "mode": "lines",
            "name": sid,
            "x": sub["datetime"].dt.strftime("%H:%M:%S").tolist(),
            "y": sub["flow"].tolist(),
        })
    return {
        "data": traces,
        "layout": {
            "title": "Flow Rate Over Time (L/s)",
            "xaxis": {"title": "Time"},
            "yaxis": {"title": "Flow (L/s)"},
            "legend": {"orientation": "h"},
            "margin": {"t": 40, "b": 60},
        },
    }


def chart_alerts_per_minute(alerts: pd.DataFrame) -> dict:
    if alerts.empty:
        return {"data": [], "layout": {"title": "Alerts Per Minute (no data)"}}

    alerts = alerts.copy()
    alerts["minute"] = alerts["datetime"].dt.floor("min")
    counts = alerts.groupby(["minute", "severity"]).size().reset_index(name="count")

    colours = {"normal": "#2ecc71", "anomaly": "#f39c12", "leak": "#e74c3c"}
    traces  = []
    for sev in ["normal", "anomaly", "leak"]:
        sub = counts[counts["severity"] == sev]
        traces.append({
            "type": "bar", "name": sev.capitalize(),
            "x":    sub["minute"].dt.strftime("%H:%M").tolist(),
            "y":    sub["count"].tolist(),
            "marker": {"color": colours[sev]},
        })
    return {
        "data": traces,
        "layout": {
            "title": "Alerts Per Minute",
            "barmode": "stack",
            "xaxis": {"title": "Time (minute)"},
            "yaxis": {"title": "Alert Count"},
            "legend": {"orientation": "h"},
            "margin": {"t": 40, "b": 60},
        },
    }


def chart_model_performance(model_df: pd.DataFrame) -> dict:
    models = model_df["model"].tolist()
    metrics = ["precision", "recall", "f1_score"]
    traces  = []
    colours = ["#3498db", "#e74c3c", "#2ecc71"]
    for metric, colour in zip(metrics, colours):
        vals = model_df[metric].fillna(0).tolist()
        traces.append({
            "type": "bar", "name": metric.replace("_", " ").title(),
            "x": models, "y": vals,
            "marker": {"color": colour},
            "text": [f"{v:.2f}" for v in vals],
            "textposition": "outside",
        })
    return {
        "data": traces,
        "layout": {
            "title": "ML Model Performance Comparison",
            "barmode": "group",
            "yaxis": {"title": "Score", "range": [0, 1.1]},
            "legend": {"orientation": "h"},
            "margin": {"t": 40, "b": 60},
        },
    }


def chart_latency_comparison(exp_df: pd.DataFrame) -> dict:
    tier_df = exp_df[exp_df["experiment"] == "1_processing_tiers"] \
        if "experiment" in exp_df.columns \
        else exp_df[exp_df["scenario"].isin(
            ["A_cloud_only", "B_fog_processing", "C_edge_processing"])]

    labels  = tier_df["scenario"].str.replace("_", " ").tolist()
    avg_lat = tier_df["avg_latency_ms"].tolist()
    colours = ["#e74c3c", "#f39c12", "#2ecc71"]

    return {
        "data": [{
            "type": "bar",
            "x": labels,
            "y": avg_lat,
            "marker": {"color": colours[:len(labels)]},
            "text": [f"{v:.1f} ms" for v in avg_lat],
            "textposition": "outside",
        }],
        "layout": {
            "title": "Average Latency: Edge vs Fog vs Cloud",
            "yaxis": {"title": "Latency (ms)"},
            "margin": {"t": 40, "b": 80},
        },
    }


def chart_leak_heatmap(alerts: pd.DataFrame) -> dict:
    if alerts.empty:
        return {"data": [], "layout": {"title": "Leak Heatmap (no data)"}}

    leaks = alerts[alerts["severity"] == "leak"].copy()
    if leaks.empty:
        leaks = alerts.copy()   # fall back to all alerts for demo

    leaks["hour"]      = leaks["datetime"].dt.hour
    leaks["sensor_id"] = leaks["sensor_id"].astype(str)

    pivot = (leaks.groupby(["sensor_id", "hour"])
                  .size()
                  .reset_index(name="count")
                  .pivot(index="sensor_id", columns="hour", values="count")
                  .fillna(0))

    hours   = list(range(24))
    sensors = pivot.index.tolist()
    z_vals  = []
    for sid in sensors:
        row = [int(pivot.loc[sid, h]) if h in pivot.columns else 0 for h in hours]
        z_vals.append(row)

    return {
        "data": [{
            "type": "heatmap",
            "z": z_vals,
            "x": [f"{h:02d}:00" for h in hours],
            "y": sensors,
            "colorscale": [
                [0,   "#e8f5e9"],
                [0.5, "#f39c12"],
                [1,   "#e74c3c"],
            ],
            "colorbar": {"title": "Leak Count"},
        }],
        "layout": {
            "title": "Leak Frequency Heatmap (Sensor × Hour)",
            "xaxis": {"title": "Hour of Day"},
            "yaxis": {"title": "Sensor"},
            "margin": {"t": 40, "l": 100, "b": 60},
        },
    }


def chart_fog_topology() -> dict:
    """Render the fog topology as a Plotly network graph (Scatter + lines)."""
    import networkx as nx
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from fog.yafs_simulation import build_fog_topology

    G = build_fog_topology(num_sensors=min(NUM_SENSORS, 12))
    pos = nx.spring_layout(G, seed=42)

    # Edges
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    # Nodes coloured by type
    type_colours = {"cloud": "#e74c3c", "fog": "#f39c12",
                    "edge": "#3498db",  "iot": "#2ecc71"}
    node_traces = {}
    for node, data in G.nodes(data=True):
        t = data.get("type", "iot")
        if t not in node_traces:
            node_traces[t] = {"x": [], "y": [], "text": [], "colour": type_colours[t]}
        x, y = pos[node]
        node_traces[t]["x"].append(x)
        node_traces[t]["y"].append(y)
        node_traces[t]["text"].append(node)

    traces = [{
        "type": "scatter", "mode": "lines",
        "x": edge_x, "y": edge_y,
        "line": {"color": "#bdc3c7", "width": 1},
        "hoverinfo": "none", "showlegend": False,
    }]
    for t, nd in node_traces.items():
        traces.append({
            "type": "scatter", "mode": "markers+text",
            "name": t.capitalize(),
            "x": nd["x"], "y": nd["y"],
            "text": nd["text"], "textposition": "top center",
            "marker": {"color": nd["colour"], "size": 14},
        })

    return {
        "data": traces,
        "layout": {
            "title": "Fog Network Topology",
            "showlegend": True,
            "xaxis": {"showgrid": False, "zeroline": False, "showticklabels": False},
            "yaxis": {"showgrid": False, "zeroline": False, "showticklabels": False},
            "margin": {"t": 40, "b": 20},
        },
    }


# ── HTML builder ──────────────────────────────────────────────────────────────

_CHART_DIV = """
<div class="chart-card">
  <div id="{div_id}" style="width:100%;height:360px;"></div>
</div>
<script>
  Plotly.newPlot('{div_id}', {data}, {layout}, {{responsive:true, displayModeBar:false}});
</script>
"""

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Water Leak Detection — Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif;
          background: #0f1923; color: #ecf0f1; }}
  header {{ background: #1a2634; padding: 16px 24px;
            border-bottom: 2px solid #2980b9; display:flex;
            align-items:center; gap: 12px; }}
  header h1 {{ font-size: 1.3rem; font-weight: 600; }}
  .subtitle {{ font-size: 0.82rem; color: #7f8c8d; margin-top: 2px; }}
  .stats-bar {{ display:flex; gap:16px; padding: 14px 24px;
               background: #1a2634; border-bottom: 1px solid #2c3e50; }}
  .stat {{ background: #243447; border-radius: 8px; padding: 10px 18px;
           flex: 1; text-align: center; }}
  .stat .val {{ font-size: 1.6rem; font-weight: 700; color: #3498db; }}
  .stat .lbl {{ font-size: 0.75rem; color: #7f8c8d; margin-top: 2px; }}
  .grid {{ display:grid; grid-template-columns: repeat(2, 1fr);
           gap: 16px; padding: 16px 24px; }}
  .chart-card {{ background: #1a2634; border-radius: 10px;
                 padding: 12px; border: 1px solid #2c3e50; }}
  .chart-card.wide {{ grid-column: span 2; }}
  footer {{ text-align:center; padding: 12px;
            font-size: 0.75rem; color: #7f8c8d; }}
</style>
</head>
<body>
<header>
  <span style="font-size:1.8rem">💧</span>
  <div>
    <h1>Smart Water Leak Detection — Analytics Dashboard</h1>
    <div class="subtitle">Fog–Edge IoT Architecture · Generated {generated_at}</div>
  </div>
</header>

<div class="stats-bar">
  <div class="stat"><div class="val">{total_sensors}</div><div class="lbl">Sensors</div></div>
  <div class="stat"><div class="val" style="color:#e74c3c">{leak_count}</div><div class="lbl">Leaks Detected</div></div>
  <div class="stat"><div class="val" style="color:#f39c12">{anomaly_count}</div><div class="lbl">Anomalies</div></div>
  <div class="stat"><div class="val" style="color:#2ecc71">{normal_count}</div><div class="lbl">Normal Readings</div></div>
  <div class="stat"><div class="val">{total_readings}</div><div class="lbl">Total Readings</div></div>
</div>

<div class="grid">
  {charts}
</div>

<footer>Water Fog Leak Detection System · Fog–Edge Architecture</footer>
</body>
</html>
"""


def build_analytics_dashboard(output_path: str = ANALYTICS_OUTPUT_PATH) -> str:
    logger.info("Building analytics dashboard …")

    readings   = _load_readings()
    alerts     = _load_alerts()
    model_df   = _load_model_results()
    exp_df     = _load_experiment_results()

    # Stats bar
    total_sensors  = readings["sensor_id"].nunique() if not readings.empty else NUM_SENSORS
    leak_count     = int((alerts["severity"] == "leak").sum())    if not alerts.empty else 0
    anomaly_count  = int((alerts["severity"] == "anomaly").sum()) if not alerts.empty else 0
    normal_count   = int((alerts["severity"] == "normal").sum())  if not alerts.empty else 0
    total_readings = len(readings)

    # Charts
    chart_specs = [
        ("pressure_chart",  chart_pressure_timeseries(readings), False),
        ("flow_chart",      chart_flow_timeseries(readings),      False),
        ("alerts_chart",    chart_alerts_per_minute(alerts),      False),
        ("model_chart",     chart_model_performance(model_df),    False),
        ("latency_chart",   chart_latency_comparison(exp_df),     False),
        ("heatmap_chart",   chart_leak_heatmap(alerts),           False),
        ("topology_chart",  chart_fog_topology(),                 True),   # wide
    ]

    chart_html = ""
    for div_id, spec, wide in chart_specs:
        data_json   = json.dumps(spec["data"])
        layout_json = json.dumps(spec["layout"])
        card_class  = 'chart-card wide' if wide else 'chart-card'
        chart_html += f'<div class="{card_class}">'
        chart_html += f'<div id="{div_id}" style="width:100%;height:360px;"></div>'
        chart_html += "</div>"
        chart_html += (f"<script>Plotly.newPlot('{div_id}',{data_json},"
                       f"{layout_json},{{responsive:true,displayModeBar:false}});"
                       f"</script>\n")

    html = _HTML_TEMPLATE.format(
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        total_sensors=total_sensors,
        leak_count=leak_count,
        anomaly_count=anomaly_count,
        normal_count=normal_count,
        total_readings=total_readings,
        charts=chart_html,
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info("Analytics dashboard saved → %s", output_path)
    return output_path


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    path = build_analytics_dashboard()
    print(f"✅  Analytics dashboard → {path}")
    print("    Open in browser or serve via FastAPI.")
