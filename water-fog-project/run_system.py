# =============================================================================
# run_system.py — Master orchestrator for the Water Leak Detection System
# =============================================================================
# Launches all subsystems in the correct order:
#
#   1. Initialise database
#   2. Train ML model (if model.pkl absent)
#   3. Run WNTR simulation (if not cached)
#   4. Start MQTT publisher thread
#   5. Start Edge AI subscriber thread
#   6. Start Fog Decision Engine (MQTT alert listener)
#   7. Generate Folium dashboard
#   8. Launch FastAPI server (blocking)
#
# Usage:
#   python run_system.py [--skip-train] [--skip-sim] [--no-api]
#
# Prerequisites:
#   pip install -r requirements.txt
#   # MQTT broker must be running:
#   mosquitto -v &
# =============================================================================

import os
import sys
import time
import json
import logging
import argparse
import threading

# ── Logging setup (before any imports that use it) ────────────────────────────
from config import LOG_LEVEL, LOG_FILE

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="a"),
    ],
)
logger = logging.getLogger("run_system")


# ── Argument parser ───────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Water Leak Detection System")
    p.add_argument("--skip-train", action="store_true",
                   help="Skip ML training (use existing model.pkl)")
    p.add_argument("--skip-sim",   action="store_true",
                   help="Skip WNTR simulation (use cached sensor data)")
    p.add_argument("--no-api",     action="store_true",
                   help="Do not launch FastAPI server")
    p.add_argument("--demo-alerts", action="store_true",
                   help="Inject demo alerts into DB and regenerate dashboard")
    return p.parse_args()


# ── Step helpers ──────────────────────────────────────────────────────────────

def step_train_model():
    logger.info("=" * 60)
    logger.info("STEP 1: Training ML model")
    logger.info("=" * 60)
    from ml.train_model import (load_battlediim_dataset, build_features,
                                 train_model, save_model)
    df    = load_battlediim_dataset()
    X     = build_features(df)
    model = train_model(X)
    save_model(model)
    logger.info("✅  Model trained and saved.")


def step_simulate_network() -> "pd.DataFrame":
    logger.info("=" * 60)
    logger.info("STEP 2: Running WNTR water network simulation")
    logger.info("=" * 60)
    from simulation.wntr_simulator import simulate_network
    df = simulate_network()
    logger.info("✅  Simulation complete: %d sensor records generated.", len(df))
    return df


def step_start_publisher(df) -> threading.Thread:
    logger.info("=" * 60)
    logger.info("STEP 3: Starting MQTT sensor publisher")
    logger.info("=" * 60)
    from simulation.sensor_stream import SensorStream
    from mqtt.publisher           import SensorPublisher
    from config                   import STREAM_INTERVAL_SEC

    stream    = SensorStream(df, loop=True)
    publisher = SensorPublisher(stream)
    try:
        publisher.connect()
    except Exception as e:
        logger.error("MQTT publisher could not connect: %s", e)
        logger.error("Ensure mosquitto is running: mosquitto -v")
        return None
    t = publisher.run_in_thread(interval=STREAM_INTERVAL_SEC)
    logger.info("✅  Publisher thread started.")
    return t


def step_start_subscriber() -> threading.Thread:
    logger.info("=" * 60)
    logger.info("STEP 4: Starting Edge AI subscriber")
    logger.info("=" * 60)
    from mqtt.subscriber import EdgeAISubscriber
    sub = EdgeAISubscriber()
    try:
        t = sub.run_in_thread()
    except Exception as e:
        logger.error("MQTT subscriber could not connect: %s", e)
        return None
    logger.info("✅  Edge AI subscriber thread started.")
    return t


def step_start_fog_engine():
    logger.info("=" * 60)
    logger.info("STEP 5: Starting Fog Decision Engine")
    logger.info("=" * 60)
    from fog.yafs_simulation import build_fog_topology, FogDecisionEngine
    from config import MQTT_BROKER, MQTT_PORT, MQTT_TOPIC_ALERTS
    import paho.mqtt.client as mqtt

    G      = build_fog_topology()
    engine = FogDecisionEngine(G)

    def _on_alert(client, userdata, message):
        try:
            alert = json.loads(message.payload.decode())
            engine.ingest(alert)
        except Exception as exc:
            logger.error("Fog engine error: %s", exc)

    fog_client = mqtt.Client(client_id="fog_decision_engine")
    fog_client.on_connect = lambda c, u, f, rc: (
        c.subscribe(MQTT_TOPIC_ALERTS, qos=1) if rc == 0 else None
    )
    fog_client.on_message = _on_alert

    try:
        fog_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        fog_client.loop_start()
        logger.info("✅  Fog decision engine listening on '%s'", MQTT_TOPIC_ALERTS)
    except Exception as e:
        logger.error("Fog engine could not connect: %s", e)

    return engine, fog_client


def step_generate_dashboard():
    logger.info("=" * 60)
    logger.info("STEP 6: Generating Folium dashboard")
    logger.info("=" * 60)
    from dashboard.map_dashboard import build_dashboard
    path = build_dashboard()
    logger.info("✅  Dashboard → %s", path)


def step_inject_demo_alerts():
    """Insert a few synthetic alerts so the dashboard shows all severity levels."""
    from database.db import insert_alert, insert_reading
    import time
    now = int(time.time())
    demo = [
        ("node_101", 31.2, 20.5, 1.8,  0.05,  "normal",  now - 300),
        ("node_107", 22.0, 28.0, 3.5, -0.08,  "anomaly", now - 200),
        ("node_169", 18.5, 34.0, 5.1, -0.25,  "leak",    now - 100),
        ("node_115", 30.1, 19.8, 1.6,  0.12,  "normal",  now -  60),
        ("node_120", 24.0, 26.0, 4.0, -0.12,  "leak",    now -  30),
    ]
    for sid, p, f, a, score, sev, ts in demo:
        insert_reading(sid, p, f, a, ts)
        if sev != "normal":
            insert_alert(sid, p, f, a, score, sev, ts)
    logger.info("✅  Demo alerts injected into database.")


def step_start_api():
    logger.info("=" * 60)
    logger.info("STEP 7: Starting FastAPI server")
    logger.info("API docs available at http://localhost:8000/docs")
    logger.info("Dashboard available at http://localhost:8000/dashboard")
    logger.info("=" * 60)
    import uvicorn
    from config import API_HOST, API_PORT
    uvicorn.run("api.main:app", host=API_HOST, port=API_PORT,
                reload=False, log_level="info")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║   Smart Water Leak Detection System          ║")
    logger.info("║   Fog–Edge IoT Architecture                  ║")
    logger.info("╚══════════════════════════════════════════════╝")

    # 1. Train model
    from config import MODEL_PATH
    if args.skip_train and os.path.exists(MODEL_PATH):
        logger.info("Skipping training — model exists at %s", MODEL_PATH)
    else:
        step_train_model()

    # 2. Simulate network
    SIM_CACHE = "simulation_cache.pkl"
    if args.skip_sim and os.path.exists(SIM_CACHE):
        import joblib
        logger.info("Loading cached simulation data …")
        df = joblib.load(SIM_CACHE)
    else:
        df = step_simulate_network()
        import joblib
        joblib.dump(df, SIM_CACHE)

    # 3. Inject demo data if requested
    from database.db import init_db
    init_db()
    if args.demo_alerts:
        step_inject_demo_alerts()

    # 4. MQTT publisher
    pub_thread = step_start_publisher(df)

    # 5. Edge AI subscriber
    time.sleep(1)
    sub_thread = step_start_subscriber()

    # 6. Fog engine
    fog_engine, fog_client = step_start_fog_engine()

    # 7. Allow system to warm up, then generate dashboard
    time.sleep(3)
    step_generate_dashboard()

    # 8. FastAPI (blocking — must be last)
    if not args.no_api:
        step_start_api()
    else:
        logger.info("API skipped (--no-api). Press Ctrl+C to exit.")
        try:
            while True:
                time.sleep(5)
        except KeyboardInterrupt:
            logger.info("System stopped.")
