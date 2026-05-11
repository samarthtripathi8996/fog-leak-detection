# =============================================================================
# api/main.py — FastAPI REST backend
# =============================================================================
# Endpoints:
#   GET  /alerts              — list recent alerts (with optional filters)
#   GET  /alerts/{sensor_id}  — alerts for a specific sensor
#   GET  /sensors             — list all sensor IDs with latest reading
#   GET  /network             — fog topology as node-link JSON
#   GET  /status              — system health check
#   POST /simulate_leak       — trigger an on-demand leak injection (demo)
#
# Run:
#   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
# =============================================================================

import os
import sys
import time
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import networkx as nx
from networkx.readwrite import json_graph

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import API_HOST, API_PORT, MAP_OUTPUT_PATH
from database.db import (init_db, get_all_alerts, get_alerts_by_sensor,
                          get_latest_readings, get_sensor_list)
from fog.yafs_simulation import build_fog_topology, topology_summary

logger = logging.getLogger(__name__)

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Water Leak Detection API",
    description="Fog-Edge IoT system for real-time water leak detection",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialise DB on startup
@app.on_event("startup")
async def startup_event():
    init_db()
    logger.info("API started — database ready.")


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/status", tags=["system"])
def status():
    """Return API health and timestamp."""
    return {
        "status": "running",
        "timestamp": int(time.time()),
        "service": "Water Leak Detection API",
    }


# ── Alerts endpoints ──────────────────────────────────────────────────────────

@app.get("/alerts", tags=["alerts"])
def list_alerts(
    limit: int    = Query(100, ge=1, le=500),
    severity: Optional[str] = Query(None, description="Filter: normal|anomaly|leak"),
):
    """
    Return recent alert records.
    Optionally filter by severity (normal | anomaly | leak).
    """
    alerts = get_all_alerts(limit=limit)
    if severity:
        alerts = [a for a in alerts if a.get("severity") == severity]
    return {"count": len(alerts), "alerts": alerts}


@app.get("/alerts/{sensor_id}", tags=["alerts"])
def sensor_alerts(sensor_id: str):
    """Return all alerts for a specific sensor node."""
    alerts = get_alerts_by_sensor(sensor_id)
    if not alerts:
        raise HTTPException(status_code=404,
                            detail=f"No alerts found for sensor '{sensor_id}'")
    return {"sensor_id": sensor_id, "count": len(alerts), "alerts": alerts}


# ── Sensor endpoints ──────────────────────────────────────────────────────────

@app.get("/sensors", tags=["sensors"])
def list_sensors(limit: int = Query(200, ge=1, le=1000)):
    """Return all sensor IDs and their most recent readings."""
    readings = get_latest_readings(limit=limit)

    # Aggregate: keep latest reading per sensor
    latest: dict[str, dict] = {}
    for r in readings:
        sid = r["sensor_id"]
        if sid not in latest:
            latest[sid] = r

    return {
        "count": len(latest),
        "sensors": list(latest.values()),
    }


@app.get("/sensors/ids", tags=["sensors"])
def sensor_ids():
    """Return list of known sensor IDs."""
    return {"sensor_ids": get_sensor_list()}


# ── Network (fog topology) endpoint ───────────────────────────────────────────

@app.get("/network", tags=["network"])
def network_topology():
    """Return fog–edge network topology as node-link JSON."""
    G = build_fog_topology()
    data = json_graph.node_link_data(G)
    return {
        "summary": topology_summary(G),
        "graph":   data,
    }


# ── Live dashboard endpoints ──────────────────────────────────────────────────

@app.get("/dashboard", response_class=HTMLResponse, tags=["dashboard"])
def dashboard():
    """Live sensor map — auto-refreshes every 4 s from /live/summary."""
    return HTMLResponse(content=_build_live_map_html())


@app.get("/analytics", response_class=HTMLResponse, tags=["dashboard"])
def analytics_dashboard():
    """Live analytics console — auto-refreshes every 4 s from /live/summary."""
    return HTMLResponse(content=_build_live_analytics_html())


# ── Demo: trigger leak simulation ─────────────────────────────────────────────

@app.post("/simulate_leak", tags=["demo"])
def simulate_leak(node_id: str = "node_107", severity: str = "leak"):
    """Inject a synthetic alert into the database (demo / testing)."""
    from database.db import insert_alert
    ts = int(time.time())
    insert_alert(node_id, 19.5, 33.0, 5.2, -0.25, severity, ts)
    return {
        "message": f"Simulated {severity} alert injected for {node_id}",
        "timestamp": ts,
    }


# ── Experiments endpoint ───────────────────────────────────────────────────────

@app.get("/experiments", tags=["experiments"])
def list_experiments():
    """Return fog simulation experiment results (run fog/experiments.py first)."""
    import csv
    from config import RESULTS_CSV
    if not os.path.exists(RESULTS_CSV):
        raise HTTPException(
            status_code=404,
            detail="No experiment results found. Run: python fog/experiments.py"
        )
    rows = []
    with open(RESULTS_CSV) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return {"count": len(rows), "results": rows}


@app.post("/run_experiments", tags=["experiments"])
def run_experiments_endpoint():
    """Trigger all fog simulation experiments and return a summary."""
    from fog.experiments import (experiment_1_processing_tiers,
                                  experiment_2_sensor_scaling,
                                  experiment_3_simultaneous_leaks,
                                  save_results)
    all_results = []
    all_results += experiment_1_processing_tiers(n_samples=50)
    all_results += experiment_2_sensor_scaling()
    all_results += experiment_3_simultaneous_leaks()
    df = save_results(all_results)
    return {
        "message": "Experiments complete",
        "total_scenarios": len(df),
        "results_file": str(os.path.abspath(
            __import__("config").RESULTS_CSV)),
    }


@app.post("/run_model_comparison", tags=["experiments"])
def run_model_comparison():
    """Train and compare all three ML models, save results CSV."""
    from simulation.data_generator import generate_synthetic_data
    from ml.model_compare import run_comparison
    df      = generate_synthetic_data(n_sensors=15, n_samples=200)
    results = run_comparison(df)
    return {
        "message": "Model comparison complete",
        "results": results.fillna("N/A").to_dict(orient="records"),
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT, reload=False)


# ── Live data endpoint (polled by dashboards every N seconds) ─────────────────

@app.get("/live/summary", tags=["live"])
def live_summary():
    """
    Single endpoint returning everything both dashboards need in one call.
    Polled every few seconds by the browser — kept fast by limiting DB reads.
    """
    alerts   = get_all_alerts(limit=300)
    readings = get_latest_readings(limit=300)

    # Latest reading per sensor
    latest_per_sensor: dict = {}
    for r in readings:
        sid = r["sensor_id"]
        if sid not in latest_per_sensor:
            latest_per_sensor[sid] = r

    # Worst active severity per sensor
    priority = {"normal": 0, "anomaly": 1, "leak": 2}
    severity_map: dict = {}
    for a in alerts:
        sid = a["sensor_id"]
        cur = severity_map.get(sid, "normal")
        if priority.get(a.get("severity","normal"), 0) > priority[cur]:
            severity_map[sid] = a["severity"]

    # Alerts-per-minute for last 30 min
    now = int(time.time())
    buckets: dict = {}
    for a in alerts:
        age = now - a.get("timestamp", now)
        if age > 1800:
            continue
        minute = str((now - age) // 60 * 60)
        if minute not in buckets:
            buckets[minute] = {"normal": 0, "anomaly": 0, "leak": 0}
        sev = a.get("severity", "normal")
        buckets[minute][sev] = buckets[minute].get(sev, 0) + 1

    # Per-sensor time-series (last 50 readings, max 8 sensors)
    ts_by_sensor: dict = {}
    for r in reversed(readings):
        sid = r["sensor_id"]
        if sid not in ts_by_sensor:
            ts_by_sensor[sid] = []
        if len(ts_by_sensor[sid]) < 50:
            ts_by_sensor[sid].append({
                "t": r["timestamp"],
                "p": r["pressure"],
                "f": r["flow"],
                "a": r["acoustic"],
            })

    return {
        "timestamp":         now,
        "sensors":           list(latest_per_sensor.values()),
        "severity_map":      severity_map,
        "alerts_recent":     alerts[:60],
        "alerts_per_minute": buckets,
        "timeseries":        ts_by_sensor,
        "counts": {
            "total":   len(alerts),
            "leak":    sum(1 for a in alerts if a.get("severity") == "leak"),
            "anomaly": sum(1 for a in alerts if a.get("severity") == "anomaly"),
            "normal":  sum(1 for a in alerts if a.get("severity") == "normal"),
            "sensors": len(latest_per_sensor),
        },
    }


# =============================================================================
# Live dashboard HTML builders
# =============================================================================
# Both pages are returned as plain strings from the endpoint functions above.
# They contain vanilla JS that polls /live/summary every REFRESH_MS ms and
# redraws the entire UI with fresh data — no page reload required.

REFRESH_MS = 4000   # milliseconds between polls


def _build_live_map_html() -> str:
    """
    Returns a self-contained HTML page with a Leaflet.js map.
    Leaflet is used instead of Folium here because we need to update markers
    dynamically from JS without regenerating Python files.
    """
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Water Leak — Live Sensor Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',Arial,sans-serif;background:#0f1923;color:#ecf0f1;display:flex;flex-direction:column;height:100vh}
  header{background:#1a2634;padding:12px 20px;border-bottom:2px solid #2980b9;display:flex;align-items:center;gap:12px;flex-shrink:0}
  header h1{font-size:1.15rem;font-weight:600}
  .pulse{width:10px;height:10px;border-radius:50%;background:#2ecc71;box-shadow:0 0 0 0 rgba(46,204,113,.4);animation:pulse 2s infinite}
  @keyframes pulse{0%{box-shadow:0 0 0 0 rgba(46,204,113,.5)}70%{box-shadow:0 0 0 10px rgba(46,204,113,0)}100%{box-shadow:0 0 0 0 rgba(46,204,113,0)}}
  .stats{display:flex;gap:10px;padding:10px 20px;background:#1a2634;border-bottom:1px solid #2c3e50;flex-shrink:0}
  .stat{background:#243447;border-radius:6px;padding:8px 16px;text-align:center;min-width:90px}
  .stat .v{font-size:1.4rem;font-weight:700;color:#3498db}
  .stat .v.red{color:#e74c3c} .stat .v.orange{color:#f39c12} .stat .v.green{color:#2ecc71}
  .stat .l{font-size:.72rem;color:#7f8c8d;margin-top:2px}
  #map{flex:1}
  #updated{font-size:.72rem;color:#7f8c8d;margin-left:auto}
  .legend{position:fixed;bottom:24px;left:16px;z-index:9999;background:rgba(26,38,52,.92);padding:10px 14px;border-radius:8px;font-size:.82rem;line-height:1.8}
  .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
  .green-dot{background:#2ecc71} .orange-dot{background:#f39c12} .red-dot{background:#e74c3c}
  #alert-feed{position:fixed;bottom:24px;right:16px;z-index:9999;background:rgba(26,38,52,.95);padding:10px 14px;border-radius:8px;width:280px;max-height:220px;overflow-y:auto;font-size:.78rem}
  #alert-feed h4{margin-bottom:6px;color:#3498db}
  .feed-row{padding:3px 0;border-bottom:1px solid #2c3e50;display:flex;gap:6px}
  .sev-leak{color:#e74c3c;font-weight:700} .sev-anomaly{color:#f39c12;font-weight:700} .sev-normal{color:#2ecc71}
</style>
</head>
<body>
<header>
  <span style="font-size:1.6rem">💧</span>
  <div><h1>Smart Water Leak Detection — Live Map</h1><div style="font-size:.75rem;color:#7f8c8d">Fog–Edge IoT · auto-refreshes every 4 s</div></div>
  <div class="pulse" style="margin-left:12px"></div>
  <span id="updated" style="margin-left:auto;font-size:.72rem;color:#7f8c8d"></span>
</header>
<div class="stats">
  <div class="stat"><div class="v" id="cnt-sensors">—</div><div class="l">Sensors</div></div>
  <div class="stat"><div class="v red" id="cnt-leaks">—</div><div class="l">Leaks</div></div>
  <div class="stat"><div class="v orange" id="cnt-anomalies">—</div><div class="l">Anomalies</div></div>
  <div class="stat"><div class="v green" id="cnt-normal">—</div><div class="l">Normal</div></div>
  <div class="stat"><div class="v" id="cnt-total">—</div><div class="l">Total Alerts</div></div>
</div>
<div id="map"></div>
<div class="legend">
  <b>Sensor Status</b><br>
  <span class="dot green-dot"></span>Normal<br>
  <span class="dot orange-dot"></span>Anomaly<br>
  <span class="dot red-dot"></span>Leak Detected
</div>
<div id="alert-feed"><h4>⚡ Recent Alerts</h4><div id="feed-rows">Waiting for data…</div></div>

<script>
const MAP_LAT = 40.7128, MAP_LON = -74.006;
const map = L.map('map').setView([MAP_LAT, MAP_LON], 14);
L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png',
  {attribution:'© OpenStreetMap © CARTO', maxZoom:19}).addTo(map);

const markers = {};
const COLOURS = {normal:'#2ecc71', anomaly:'#f39c12', leak:'#e74c3c'};
const ICONS   = {normal:'🟢', anomaly:'🟠', leak:'🔴'};
let sensorIndex = 0;

function latLonForSensor(sid, total) {
  // Deterministic spread around map centre using sensor index
  const idx = parseInt(sid.replace(/\D/g,'')) || sensorIndex++;
  const cols = 4;
  const row = Math.floor(idx / cols), col = idx % cols;
  return [MAP_LAT + (row - 1) * 0.004, MAP_LON + (col - 1) * 0.004];
}

function makeIcon(severity) {
  const c = COLOURS[severity] || COLOURS.normal;
  return L.divIcon({
    className: '',
    html: `<div style="width:20px;height:20px;border-radius:50%;background:${c};border:2px solid white;box-shadow:0 0 8px ${c}88"></div>`,
    iconSize: [20, 20], iconAnchor: [10, 10]
  });
}

function updateFeed(alerts) {
  const rows = alerts.slice(0, 15).map(a => {
    const t = new Date(a.timestamp * 1000).toLocaleTimeString();
    const cls = `sev-${a.severity}`;
    const score = a.score != null ? a.score.toFixed(3) : '—';
    return `<div class="feed-row"><span class="${cls}">${a.severity.toUpperCase()}</span><span style="color:#bdc3c7">${a.sensor_id}</span><span style="color:#7f8c8d;margin-left:auto">${t}</span></div>`;
  }).join('');
  document.getElementById('feed-rows').innerHTML = rows || 'No alerts yet';
}

async function refresh() {
  try {
    const res  = await fetch('/live/summary');
    const data = await res.json();

    // Stats bar
    const c = data.counts || {};
    document.getElementById('cnt-sensors').textContent   = c.sensors  ?? '—';
    document.getElementById('cnt-leaks').textContent     = c.leak     ?? '—';
    document.getElementById('cnt-anomalies').textContent = c.anomaly  ?? '—';
    document.getElementById('cnt-normal').textContent    = c.normal   ?? '—';
    document.getElementById('cnt-total').textContent     = c.total    ?? '—';

    // Markers
    const sevMap = data.severity_map || {};
    (data.sensors || []).forEach(s => {
      const sid      = s.sensor_id;
      const severity = sevMap[sid] || 'normal';
      const [lat, lon] = latLonForSensor(sid, data.sensors.length);
      const popup = `<b>${sid}</b><br>
        <span style="color:${COLOURS[severity]}">${severity.toUpperCase()}</span><br>
        Pressure: <b>${s.pressure?.toFixed(2) ?? '—'} m</b><br>
        Flow: <b>${s.flow?.toFixed(2) ?? '—'} L/s</b><br>
        Acoustic: <b>${s.acoustic?.toFixed(2) ?? '—'}</b>`;

      if (markers[sid]) {
        markers[sid].setIcon(makeIcon(severity));
        markers[sid].setPopupContent(popup);
      } else {
        markers[sid] = L.marker([lat, lon], {icon: makeIcon(severity)})
          .bindPopup(popup)
          .bindTooltip(`${sid} [${severity.toUpperCase()}]`)
          .addTo(map);
      }
    });

    // Alert feed
    updateFeed(data.alerts_recent || []);

    // Timestamp
    document.getElementById('updated').textContent =
      'Updated: ' + new Date().toLocaleTimeString();

  } catch(e) { console.error('Refresh error', e); }
}

refresh();
setInterval(refresh, """ + str(REFRESH_MS) + r""");
</script>
</body>
</html>"""


def _build_live_analytics_html() -> str:
    """
    Returns a self-contained Plotly analytics page that polls /live/summary
    and redraws all 5 charts without reloading the page.
    """
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Water Leak — Live Analytics</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Segoe UI',Arial,sans-serif;background:#0f1923;color:#ecf0f1}
  header{background:#1a2634;padding:12px 20px;border-bottom:2px solid #2980b9;display:flex;align-items:center;gap:12px}
  header h1{font-size:1.15rem;font-weight:600}
  .pulse{width:10px;height:10px;border-radius:50%;background:#2ecc71;animation:pulse 2s infinite;box-shadow:0 0 0 0 rgba(46,204,113,.4)}
  @keyframes pulse{0%{box-shadow:0 0 0 0 rgba(46,204,113,.5)}70%{box-shadow:0 0 0 10px rgba(46,204,113,0)}100%{box-shadow:0 0 0 0 rgba(46,204,113,0)}}
  .stats{display:flex;gap:10px;padding:10px 20px;background:#1a2634;border-bottom:1px solid #2c3e50}
  .stat{background:#243447;border-radius:6px;padding:8px 16px;text-align:center;min-width:90px}
  .stat .v{font-size:1.4rem;font-weight:700;color:#3498db}
  .stat .v.red{color:#e74c3c} .stat .v.orange{color:#f39c12} .stat .v.green{color:#2ecc71}
  .stat .l{font-size:.72rem;color:#7f8c8d;margin-top:2px}
  .grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;padding:14px 20px}
  .card{background:#1a2634;border-radius:10px;padding:10px;border:1px solid #2c3e50}
  .card.wide{grid-column:span 2}
  #updated{font-size:.72rem;color:#7f8c8d;margin-left:auto}
</style>
</head>
<body>
<header>
  <span style="font-size:1.6rem">💧</span>
  <div><h1>Smart Water Leak Detection — Live Analytics</h1><div style="font-size:.75rem;color:#7f8c8d">Fog–Edge IoT · auto-refreshes every 4 s</div></div>
  <div class="pulse" style="margin-left:12px"></div>
  <span id="updated" style="margin-left:auto"></span>
</header>
<div class="stats">
  <div class="stat"><div class="v" id="cnt-sensors">—</div><div class="l">Sensors</div></div>
  <div class="stat"><div class="v red" id="cnt-leaks">—</div><div class="l">Leaks</div></div>
  <div class="stat"><div class="v orange" id="cnt-anomalies">—</div><div class="l">Anomalies</div></div>
  <div class="stat"><div class="v green" id="cnt-normal">—</div><div class="l">Normal</div></div>
  <div class="stat"><div class="v" id="cnt-total">—</div><div class="l">Total Alerts</div></div>
</div>
<div class="grid">
  <div class="card"><div id="ch-pressure" style="height:300px"></div></div>
  <div class="card"><div id="ch-flow"     style="height:300px"></div></div>
  <div class="card wide"><div id="ch-alerts"  style="height:280px"></div></div>
  <div class="card"><div id="ch-acoustic" style="height:280px"></div></div>
  <div class="card"><div id="ch-heatmap"  style="height:280px"></div></div>
</div>

<script>
const PLOTLY_CFG = {responsive:true, displayModeBar:false};
const DARK = {
  paper_bgcolor:'#1a2634', plot_bgcolor:'#1a2634',
  font:{color:'#ecf0f1', size:11},
  xaxis:{gridcolor:'#2c3e50', zerolinecolor:'#2c3e50'},
  yaxis:{gridcolor:'#2c3e50', zerolinecolor:'#2c3e50'},
  margin:{t:36, b:40, l:50, r:12},
  legend:{orientation:'h', y:-0.2}
};
const PALETTE = ['#3498db','#2ecc71','#e74c3c','#f39c12','#9b59b6','#1abc9c','#e67e22','#e91e63'];

let initialised = false;

function toTime(ts) {
  return new Date(ts * 1000).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});
}

function drawPressure(ts) {
  const sids = Object.keys(ts).slice(0, 6);
  const traces = sids.map((sid, i) => ({
    type: 'scatter', mode: 'lines', name: sid,
    x: ts[sid].map(r => toTime(r.t)),
    y: ts[sid].map(r => r.p),
    line: {color: PALETTE[i % PALETTE.length], width: 1.5}
  }));
  const layout = {...DARK, title:{text:'Pressure (m)', font:{color:'#ecf0f1', size:13}}};
  initialised ? Plotly.react('ch-pressure', traces, layout, PLOTLY_CFG)
              : Plotly.newPlot('ch-pressure', traces, layout, PLOTLY_CFG);
}

function drawFlow(ts) {
  const sids = Object.keys(ts).slice(0, 6);
  const traces = sids.map((sid, i) => ({
    type: 'scatter', mode: 'lines', name: sid,
    x: ts[sid].map(r => toTime(r.t)),
    y: ts[sid].map(r => r.f),
    line: {color: PALETTE[i % PALETTE.length], width: 1.5}
  }));
  const layout = {...DARK, title:{text:'Flow Rate (L/s)', font:{color:'#ecf0f1', size:13}}};
  initialised ? Plotly.react('ch-flow', traces, layout, PLOTLY_CFG)
              : Plotly.newPlot('ch-flow', traces, layout, PLOTLY_CFG);
}

function drawAcoustic(ts) {
  const sids = Object.keys(ts).slice(0, 6);
  const traces = sids.map((sid, i) => ({
    type: 'scatter', mode: 'lines', name: sid,
    x: ts[sid].map(r => toTime(r.t)),
    y: ts[sid].map(r => r.a),
    line: {color: PALETTE[i % PALETTE.length], width: 1.5}
  }));
  const layout = {...DARK, title:{text:'Acoustic Signal', font:{color:'#ecf0f1', size:13}}};
  initialised ? Plotly.react('ch-acoustic', traces, layout, PLOTLY_CFG)
              : Plotly.newPlot('ch-acoustic', traces, layout, PLOTLY_CFG);
}

function drawAlerts(buckets) {
  const minutes = Object.keys(buckets).sort();
  const labels  = minutes.map(m => toTime(parseInt(m)));
  const normal  = minutes.map(m => buckets[m].normal  || 0);
  const anomaly = minutes.map(m => buckets[m].anomaly || 0);
  const leak    = minutes.map(m => buckets[m].leak    || 0);
  const traces  = [
    {type:'bar', name:'Normal',  x:labels, y:normal,  marker:{color:'#2ecc71'}},
    {type:'bar', name:'Anomaly', x:labels, y:anomaly, marker:{color:'#f39c12'}},
    {type:'bar', name:'Leak',    x:labels, y:leak,    marker:{color:'#e74c3c'}},
  ];
  const layout = {...DARK, barmode:'stack',
    title:{text:'Alerts Per Minute (last 30 min)', font:{color:'#ecf0f1', size:13}}};
  initialised ? Plotly.react('ch-alerts', traces, layout, PLOTLY_CFG)
              : Plotly.newPlot('ch-alerts', traces, layout, PLOTLY_CFG);
}

function drawHeatmap(alerts) {
  // Build sensor × hour count matrix
  const counts = {};
  const hours  = Array.from({length:24}, (_, i) => i);
  alerts.forEach(a => {
    const sid  = a.sensor_id;
    const hour = new Date(a.timestamp * 1000).getHours();
    if (!counts[sid]) counts[sid] = {};
    counts[sid][hour] = (counts[sid][hour] || 0) + 1;
  });
  const sensors = Object.keys(counts).slice(0, 12);
  const z = sensors.map(sid => hours.map(h => counts[sid][h] || 0));
  const traces = [{
    type:'heatmap', z, x:hours.map(h=>`${h}:00`), y:sensors,
    colorscale:[[0,'#1a2634'],[0.5,'#f39c12'],[1,'#e74c3c']],
    showscale:false
  }];
  const layout = {...DARK,
    title:{text:'Alert Heatmap (Sensor × Hour)', font:{color:'#ecf0f1', size:13}},
    margin:{t:36, b:50, l:90, r:12}};
  initialised ? Plotly.react('ch-heatmap', traces, layout, PLOTLY_CFG)
              : Plotly.newPlot('ch-heatmap', traces, layout, PLOTLY_CFG);
}

async function refresh() {
  try {
    const res  = await fetch('/live/summary');
    const data = await res.json();
    const c    = data.counts || {};

    document.getElementById('cnt-sensors').textContent   = c.sensors  ?? '—';
    document.getElementById('cnt-leaks').textContent     = c.leak     ?? '—';
    document.getElementById('cnt-anomalies').textContent = c.anomaly  ?? '—';
    document.getElementById('cnt-normal').textContent    = c.normal   ?? '—';
    document.getElementById('cnt-total').textContent     = c.total    ?? '—';

    const ts = data.timeseries || {};
    if (Object.keys(ts).length > 0) {
      drawPressure(ts);
      drawFlow(ts);
      drawAcoustic(ts);
    }
    drawAlerts(data.alerts_per_minute || {});
    drawHeatmap(data.alerts_recent    || []);

    initialised = true;
    document.getElementById('updated').textContent =
      'Updated: ' + new Date().toLocaleTimeString();
  } catch(e) { console.error('Refresh error', e); }
}

refresh();
setInterval(refresh, """ + str(REFRESH_MS) + r""");
</script>
</body>
</html>"""