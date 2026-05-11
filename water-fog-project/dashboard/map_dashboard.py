# =============================================================================
# dashboard/map_dashboard.py — Interactive Folium sensor map
# =============================================================================
# Generates an HTML map with:
#   • One marker per sensor node
#   • Colour-coded by current alert status:
#       Green  = normal
#       Orange = anomaly
#       Red    = leak detected
#   • Clickable popups with sensor ID, latest readings & AI confidence score
#   • Legend and title overlay
#
# Run:
#   python dashboard/map_dashboard.py
#
# The generated file (dashboard/water_map.html) is also served by
# FastAPI at GET /dashboard.
# =============================================================================

import os
import sys
import json
import logging
import time

import folium
from folium.plugins import MarkerCluster, MiniMap, Fullscreen

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MAP_CENTER_LAT, MAP_CENTER_LON, MAP_OUTPUT_PATH, NUM_SENSORS
from database.db import get_all_alerts, get_latest_readings, get_sensor_list

logger = logging.getLogger(__name__)


# ── Colour helpers ────────────────────────────────────────────────────────────

SEVERITY_COLOUR = {
    "normal":  "green",
    "anomaly": "orange",
    "leak":    "red",
}

SEVERITY_ICON = {
    "normal":  "tint",
    "anomaly": "exclamation-triangle",
    "leak":    "fire",
}


def severity_for_sensor(sensor_id: str, alerts: list[dict]) -> str:
    """
    Return the worst severity recorded for this sensor.
    Priority: leak > anomaly > normal
    """
    sev_priority = {"normal": 0, "anomaly": 1, "leak": 2}
    worst = "normal"
    for a in alerts:
        if a.get("sensor_id") == sensor_id:
            s = a.get("severity", "normal")
            if sev_priority.get(s, 0) > sev_priority[worst]:
                worst = s
    return worst


def latest_reading_for_sensor(sensor_id: str,
                               readings: list[dict]) -> dict | None:
    for r in readings:
        if r.get("sensor_id") == sensor_id:
            return r
    return None


def latest_alert_for_sensor(sensor_id: str, alerts: list[dict]) -> dict | None:
    for a in alerts:
        if a.get("sensor_id") == sensor_id:
            return a
    return None


# ── Synthetic coordinates generator ──────────────────────────────────────────

def generate_sensor_coords(sensor_ids: list[str]) -> dict[str, tuple[float, float]]:
    """
    Distribute sensors on a grid around the map centre.
    Replace with real GPS coords if available from WNTR network.
    """
    coords: dict[str, tuple[float, float]] = {}
    cols = 4
    for i, sid in enumerate(sensor_ids):
        row = i // cols
        col = i  % cols
        lat = MAP_CENTER_LAT + (row - 1) * 0.004
        lon = MAP_CENTER_LON + (col - 1) * 0.004
        coords[sid] = (round(lat, 6), round(lon, 6))
    return coords


# ── Popup builder ─────────────────────────────────────────────────────────────

def build_popup(sensor_id: str, severity: str,
                reading: dict | None, alert: dict | None) -> str:
    """Build an HTML popup card for the Folium marker."""
    sev_badge_colour = {
        "normal": "#2ecc71", "anomaly": "#f39c12", "leak": "#e74c3c"
    }.get(severity, "grey")

    pressure = round(reading["pressure"], 2)  if reading else "N/A"
    flow     = round(reading["flow"],     2)  if reading else "N/A"
    acoustic = round(reading["acoustic"], 2)  if reading else "N/A"
    score    = round(alert["score"],      4)  if alert   else "N/A"
    ts       = time.strftime("%Y-%m-%d %H:%M:%S",
                             time.localtime(alert["timestamp"])) if alert else "N/A"

    html = f"""
    <div style="font-family:Arial,sans-serif;min-width:220px">
      <h4 style="margin:0 0 8px">📡 {sensor_id}</h4>
      <span style="background:{sev_badge_colour};color:#fff;
                   padding:2px 8px;border-radius:4px;font-size:12px">
        {severity.upper()}
      </span>
      <table style="margin-top:8px;border-collapse:collapse;width:100%">
        <tr><td><b>Pressure</b></td><td>{pressure} m</td></tr>
        <tr><td><b>Flow</b></td>    <td>{flow} L/s</td></tr>
        <tr><td><b>Acoustic</b></td><td>{acoustic}</td></tr>
        <tr><td><b>AI Score</b></td><td>{score}</td></tr>
        <tr><td><b>Time</b></td>    <td style="font-size:11px">{ts}</td></tr>
      </table>
    </div>
    """
    return html


# ── Legend overlay ────────────────────────────────────────────────────────────

LEGEND_HTML = """
<div style="position:fixed;bottom:30px;left:30px;z-index:9999;
            background:white;padding:12px 16px;border-radius:8px;
            box-shadow:2px 2px 8px rgba(0,0,0,0.3);font-family:Arial">
  <b>Sensor Status</b><br>
  <span style="color:#2ecc71">●</span> Normal<br>
  <span style="color:#f39c12">●</span> Anomaly<br>
  <span style="color:#e74c3c">●</span> Leak Detected
</div>
"""

TITLE_HTML = """
<div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
            z-index:9999;background:rgba(255,255,255,0.92);
            padding:8px 20px;border-radius:6px;
            box-shadow:1px 1px 6px rgba(0,0,0,0.25);font-family:Arial">
  <b>💧 Smart Water Leak Detection Dashboard</b>
</div>
"""


# ── Main dashboard builder ────────────────────────────────────────────────────

def build_dashboard(output_path: str = MAP_OUTPUT_PATH) -> str:
    """
    Build the Folium map, populate with sensor markers, and save to HTML.
    Returns the output path.
    """
    logger.info("Building dashboard map …")

    # Load data from DB
    alerts   = get_all_alerts(limit=1000)
    readings = get_latest_readings(limit=500)
    sensors  = get_sensor_list()

    # If no real sensors yet, create placeholder demo sensors
    if not sensors:
        logger.warning("No sensor data in DB — generating demo sensor IDs.")
        sensors = [f"node_{100 + i}" for i in range(NUM_SENSORS)]

    coords = generate_sensor_coords(sensors)

    # ── Initialise Folium map ─────────────────────────────────────────────
    m = folium.Map(
        location=[MAP_CENTER_LAT, MAP_CENTER_LON],
        zoom_start=14,
        tiles="CartoDB positron",
    )

    # Plugins
    MiniMap().add_to(m)
    Fullscreen().add_to(m)

    # Legend & title
    m.get_root().html.add_child(folium.Element(LEGEND_HTML))
    m.get_root().html.add_child(folium.Element(TITLE_HTML))

    # ── Add markers ───────────────────────────────────────────────────────
    # Group by severity for layer control
    layer_normal  = folium.FeatureGroup(name="Normal Sensors")
    layer_anomaly = folium.FeatureGroup(name="Anomaly Sensors")
    layer_leak    = folium.FeatureGroup(name="Leak Detected")

    severity_layers = {
        "normal":  layer_normal,
        "anomaly": layer_anomaly,
        "leak":    layer_leak,
    }

    for sensor_id in sensors:
        lat, lon = coords.get(sensor_id, (MAP_CENTER_LAT, MAP_CENTER_LON))
        severity  = severity_for_sensor(sensor_id, alerts)
        reading   = latest_reading_for_sensor(sensor_id, readings)
        alert     = latest_alert_for_sensor(sensor_id, alerts)
        colour    = SEVERITY_COLOUR[severity]
        icon_name = SEVERITY_ICON[severity]

        popup_html = build_popup(sensor_id, severity, reading, alert)
        popup = folium.Popup(folium.Html(popup_html, script=True),
                             max_width=280)

        marker = folium.Marker(
            location=[lat, lon],
            popup=popup,
            tooltip=f"{sensor_id} [{severity.upper()}]",
            icon=folium.Icon(color=colour, icon=icon_name, prefix="fa"),
        )
        marker.add_to(severity_layers[severity])

    for layer in severity_layers.values():
        layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    # ── Alert count panel ─────────────────────────────────────────────────
    leak_count    = sum(1 for a in alerts if a.get("severity") == "leak")
    anomaly_count = sum(1 for a in alerts if a.get("severity") == "anomaly")
    total_count   = len(alerts)

    stats_html = f"""
    <div style="position:fixed;top:10px;right:10px;z-index:9999;
                background:rgba(255,255,255,0.92);padding:10px 16px;
                border-radius:8px;box-shadow:1px 1px 6px rgba(0,0,0,0.25);
                font-family:Arial;font-size:13px">
      <b>Alert Summary</b><br>
      🔴 Leaks:    <b>{leak_count}</b><br>
      🟠 Anomalies: <b>{anomaly_count}</b><br>
      📊 Total:    <b>{total_count}</b>
    </div>
    """
    m.get_root().html.add_child(folium.Element(stats_html))

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    m.save(output_path)
    logger.info("Dashboard saved → %s  (%d sensors, %d alerts)",
                output_path, len(sensors), total_count)
    return output_path


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    path = build_dashboard()
    print(f"✅  Dashboard generated: {path}")
    print("    Open in browser or serve via: uvicorn api.main:app")
