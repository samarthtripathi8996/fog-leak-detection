# =============================================================================
# mqtt/subscriber.py — Edge AI anomaly detection subscriber
# =============================================================================
# Subscribes to water/sensors, runs Isolation Forest inference on each
# message, and publishes anomaly alerts to water/alerts.
#
# Alert severity:
#   normal  — model predicts normal (score > 0)
#   anomaly — model predicts anomaly (-0.1 < score ≤ 0)
#   leak    — strong anomaly (score ≤ -0.1)
#
# Run:
#   python mqtt/subscriber.py
# =============================================================================

import os
import sys
import json
import time
import logging
import threading

import paho.mqtt.client as mqtt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (MQTT_BROKER, MQTT_PORT,
                    MQTT_TOPIC_SENSORS, MQTT_TOPIC_ALERTS,
                    MODEL_PATH)

logger = logging.getLogger(__name__)


# ── Severity classifier ───────────────────────────────────────────────────────

def classify_severity(score: float) -> str:
    """
    Map IsolationForest decision_function score to human-readable severity.
    Scores are typically in [-0.5, 0.5]; more negative = more anomalous.
    """
    if score > 0:
        return "normal"
    elif score > -0.10:
        return "anomaly"
    else:
        return "leak"


# ── Alert builder ─────────────────────────────────────────────────────────────

def build_alert(sensor_msg: dict, score: float, severity: str) -> dict:
    return {
        "sensor_id": sensor_msg["sensor_id"],
        "pressure":  sensor_msg["pressure"],
        "flow":      sensor_msg["flow"],
        "acoustic":  sensor_msg["acoustic"],
        "score":     round(score, 6),
        "severity":  severity,
        "timestamp": sensor_msg.get("timestamp", int(time.time())),
    }


# ── MQTT subscriber class ─────────────────────────────────────────────────────

class EdgeAISubscriber:
    """
    MQTT client that:
    1. Subscribes to water/sensors
    2. Runs Isolation Forest inference on every message
    3. Persists all readings to the DB
    4. Publishes alert if anomaly/leak detected
    """

    def __init__(self):
        from ml.train_model  import load_model
        from ml.model_compare import get_confidence
        from ml.features     import SensorStateTracker
        from database.db     import init_db, insert_reading, insert_alert

        self._get_confidence = get_confidence
        self._insert_read    = insert_reading
        self._insert_alert   = insert_alert
        self._tracker        = SensorStateTracker()  # rolling feature state
        init_db()

        try:
            self._model = load_model(MODEL_PATH)
            logger.info("ML model loaded from %s", MODEL_PATH)
        except FileNotFoundError:
            logger.warning("Model not found — running in pass-through mode.")
            self._model = None

        self.client = mqtt.Client(client_id="edge_ai_subscriber")
        self.client.on_connect    = self._on_connect
        self.client.on_message    = self._on_message
        self.client.on_disconnect = self._on_disconnect

        self._alert_count  = 0
        self._msg_count    = 0
        self._stop_event   = threading.Event()

    # ── MQTT callbacks ────────────────────────────────────────────────────────

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            client.subscribe(MQTT_TOPIC_SENSORS, qos=1)
            logger.info("Edge AI subscriber connected; listening on '%s'",
                        MQTT_TOPIC_SENSORS)
        else:
            logger.error("Subscriber connection failed (rc=%d)", rc)

    def _on_disconnect(self, client, userdata, rc):
        logger.warning("Subscriber disconnected (rc=%d)", rc)

    def _on_message(self, client, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
            self._process(payload)
        except Exception as exc:
            logger.error("Error processing message: %s", exc)

    # ── Core processing ───────────────────────────────────────────────────────

    def _process(self, msg: dict):
        self._msg_count += 1

        sid      = msg.get("sensor_id", "unknown")
        pressure = float(msg.get("pressure", 30))
        flow     = float(msg.get("flow",     20))
        acoustic = float(msg.get("acoustic", 1.5))
        ts       = int(msg.get("timestamp",  time.time()))

        # Persist raw reading
        self._insert_read(sid, pressure, flow, acoustic, ts)

        # Build enriched feature vector using rolling state tracker
        X = self._tracker.update_and_extract(sid, pressure, flow, acoustic)

        # Run inference with confidence score
        if self._model is not None:
            pred  = self._model.predict(X)[0]
            score = float(self._model.decision_function(X)[0])
            conf  = float(self._get_confidence(self._model, X)[0])
        else:
            import numpy as np
            pred, score, conf = 1, float(np.random.uniform(0.01, 0.3)), 0.1

        severity = classify_severity(score)
        logger.info("MSG #%d | %s | p=%.2f f=%.2f a=%.2f → %s (score=%.4f conf=%.2f)",
                    self._msg_count, sid, pressure, flow, acoustic,
                    severity.upper(), score, conf)

        # Persist and forward alert if not normal
        if severity != "normal":
            self._alert_count += 1
            self._insert_alert(sid, pressure, flow, acoustic, score, severity, ts)
            alert = build_alert(msg, score, severity)
            alert["confidence"] = round(conf, 4)   # add confidence to alert
            self.client.publish(MQTT_TOPIC_ALERTS, json.dumps(alert), qos=1)
            logger.warning("🚨 ALERT #%d published → %s [%s] conf=%.2f",
                           self._alert_count, sid, severity.upper(), conf)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def connect(self):
        self.client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)

    def run_forever(self):
        """Block and process messages indefinitely."""
        self.connect()
        logger.info("Starting MQTT loop …")
        try:
            self.client.loop_forever()
        except KeyboardInterrupt:
            logger.info("Subscriber stopped by user.")
        finally:
            self.client.disconnect()

    def run_in_thread(self) -> threading.Thread:
        """Launch in a background daemon thread."""
        self.connect()
        self.client.loop_start()
        logger.info("Subscriber thread started.")
        t = threading.Thread(target=lambda: self._stop_event.wait(),
                             daemon=True, name="EdgeAISubscriber")
        t.start()
        return t

    def stop(self):
        self._stop_event.set()
        self.client.loop_stop()
        self.client.disconnect()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    )
    sub = EdgeAISubscriber()
    sub.run_forever()
