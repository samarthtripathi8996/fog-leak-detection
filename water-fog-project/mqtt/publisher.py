# =============================================================================
# mqtt/publisher.py — Dynamic live sensor publisher
# =============================================================================
# Instead of replaying a fixed simulation file, this publisher runs a
# live state-machine for every sensor independently, producing genuinely
# varied readings every tick:
#
#   • Each sensor has its own pressure/flow baseline (realistic network spread)
#   • A diurnal demand curve shifts values throughout the day
#   • Random walk drift makes each reading slightly different from the last
#   • Leak events are triggered randomly per sensor:
#       - Pressure drops sharply (30–50%)
#       - Flow spikes (40–70%)
#       - Acoustic vibration spikes (3–5×)
#       - Duration: 5–20 ticks before auto-recovery
#   • Burst events (short pressure surge) simulate pump starts
#   • All sensors publish on the same topic; subscriber fans them out
#
# Knobs you can change at the top of this file:
#   LEAK_PROBABILITY   — how often leaks start (default 4% per tick)
#   BURST_PROBABILITY  — how often pump bursts happen (default 2%)
#   RECOVERY_TICKS     — how long a leak lasts before auto-healing
#   NOISE_STD          — how jittery normal readings are
#
# Run standalone:
#   python mqtt/publisher.py
# =============================================================================

import os
import sys
import json
import time
import math
import logging
import threading
import random

import numpy as np
import paho.mqtt.client as mqtt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (MQTT_BROKER, MQTT_PORT,
                    MQTT_TOPIC_SENSORS, STREAM_INTERVAL_SEC, NUM_SENSORS)

logger = logging.getLogger(__name__)

# ── Tuneable knobs ─────────────────────────────────────────────────────────────
LEAK_PROBABILITY    = 0.04    # chance per tick a sensor starts leaking
BURST_PROBABILITY   = 0.02    # chance per tick of a short pressure burst
RECOVERY_TICKS      = (5, 20) # min/max ticks a leak lasts before recovery
NOISE_STD           = 0.4     # Gaussian noise on every reading
DRIFT_SCALE         = 0.08    # random-walk drift magnitude per tick


# ═════════════════════════════════════════════════════════════════════════════
# Sensor state machine
# ═════════════════════════════════════════════════════════════════════════════

class SensorNode:
    """
    Models one physical sensor with independent state.

    States: NORMAL → LEAKING → (auto-recovery) → NORMAL
                   → BURST   → (auto-recovery) → NORMAL
    """

    def __init__(self, sensor_id: str, seed: int = None):
        self.sensor_id = sensor_id
        self.rng       = random.Random(seed)
        self.np_rng    = np.random.default_rng(seed)

        # Per-sensor baseline — different for every node
        self.p_base = self.rng.uniform(27.0, 35.0)   # m pressure
        self.f_base = self.rng.uniform(16.0, 24.0)   # L/s flow
        self.a_base = self.rng.uniform(1.2,  1.9)    # acoustic (dimensionless)

        # Current random-walk state
        self._p = self.p_base
        self._f = self.f_base
        self._a = self.a_base

        # Event state
        self.state            = "NORMAL"
        self.event_ticks_left = 0
        self._leak_p_mult = self._leak_f_mult = self._leak_a_mult = 1.0
        self._burst_p_mult = self._burst_f_mult = 1.0

        # Stagger sensors so they don't all peak at the same diurnal moment
        self._tick = self.rng.randint(0, 1000)

    # ── Event trigger ──────────────────────────────────────────────────────

    def _maybe_trigger_event(self):
        if self.state != "NORMAL":
            return
        r = self.rng.random()
        if r < LEAK_PROBABILITY:
            self.state = "LEAKING"
            self.event_ticks_left = self.rng.randint(*RECOVERY_TICKS)
            # Randomise severity: minor / moderate / major
            severity = self.rng.choices(["minor", "moderate", "major"],
                                         weights=[0.4, 0.4, 0.2])[0]
            if severity == "minor":
                self._leak_p_mult = self.rng.uniform(0.72, 0.85)
                self._leak_f_mult = self.rng.uniform(1.15, 1.35)
                self._leak_a_mult = self.rng.uniform(1.8,  2.8)
            elif severity == "moderate":
                self._leak_p_mult = self.rng.uniform(0.58, 0.72)
                self._leak_f_mult = self.rng.uniform(1.35, 1.55)
                self._leak_a_mult = self.rng.uniform(2.8,  3.8)
            else:
                self._leak_p_mult = self.rng.uniform(0.45, 0.58)
                self._leak_f_mult = self.rng.uniform(1.55, 1.75)
                self._leak_a_mult = self.rng.uniform(3.8,  5.2)
            logger.warning("⚠️  LEAK (%s) on %s for %d ticks",
                           severity, self.sensor_id, self.event_ticks_left)

        elif r < LEAK_PROBABILITY + BURST_PROBABILITY:
            self.state = "BURST"
            self.event_ticks_left = self.rng.randint(1, 4)
            self._burst_p_mult = self.rng.uniform(1.15, 1.30)
            self._burst_f_mult = self.rng.uniform(1.10, 1.25)
            logger.info("⚡ BURST on %s", self.sensor_id)

    def _tick_event(self):
        if self.state in ("LEAKING", "BURST"):
            self.event_ticks_left -= 1
            if self.event_ticks_left <= 0:
                logger.info("✅  %s recovered from %s", self.sensor_id, self.state)
                self.state = "NORMAL"

    # ── Diurnal demand curve ───────────────────────────────────────────────
    # Morning peak ~07:00, evening peak ~19:00

    def _diurnal_factor(self) -> float:
        hour = (self._tick * STREAM_INTERVAL_SEC / 3600.0) % 24
        morning = math.sin(math.pi * max(0, hour - 5)  / 5)  if 5  <= hour <= 10 else 0
        evening = math.sin(math.pi * max(0, hour - 17) / 4)  if 17 <= hour <= 21 else 0
        return 1.0 + 0.12 * (morning + evening)

    # ── Generate one reading ───────────────────────────────────────────────

    def reading(self) -> dict:
        self._tick += 1
        self._maybe_trigger_event()
        diurnal = self._diurnal_factor()

        # Random walk: nudge then gently pull back to baseline
        self._p += self.np_rng.normal(0, DRIFT_SCALE)
        self._f += self.np_rng.normal(0, DRIFT_SCALE * 0.5)
        self._a += self.np_rng.normal(0, DRIFT_SCALE * 0.1)
        self._p += (self.p_base - self._p) * 0.05
        self._f += (self.f_base - self._f) * 0.05
        self._a += (self.a_base - self._a) * 0.05

        # Apply event multipliers
        if self.state == "LEAKING":
            p_m, f_m, a_m = self._leak_p_mult, self._leak_f_mult, self._leak_a_mult
        elif self.state == "BURST":
            p_m, f_m, a_m = self._burst_p_mult, self._burst_f_mult, 1.0
        else:
            p_m = f_m = a_m = 1.0

        pressure = max(0.5, self._p * p_m * diurnal
                       + self.np_rng.normal(0, NOISE_STD))
        flow     = max(0.1, self._f * f_m * diurnal
                       + self.np_rng.normal(0, NOISE_STD * 0.4))
        acoustic = max(0.1, self._a * a_m
                       + self.np_rng.normal(0, NOISE_STD * 0.15))

        self._tick_event()

        return {
            "sensor_id": self.sensor_id,
            "pressure":  round(pressure, 3),
            "flow":      round(flow,     3),
            "acoustic":  round(acoustic, 3),
            "_state":    self.state,           # internal; stripped before MQTT send
            "timestamp": int(time.time()),
        }


# ═════════════════════════════════════════════════════════════════════════════
# Publisher
# ═════════════════════════════════════════════════════════════════════════════

def _on_connect(client, userdata, flags, rc):
    if rc == 0:
        logger.info("Publisher connected to MQTT broker %s:%d",
                    MQTT_BROKER, MQTT_PORT)
    else:
        logger.error("Publisher connection failed (rc=%d)", rc)


class LiveSensorPublisher:
    """
    Round-robins through all sensor nodes, publishing one reading per sensor
    per interval cycle so every sensor streams continuously.
    """

    def __init__(self, num_sensors: int = NUM_SENSORS):
        self.sensors  = [
            SensorNode(f"node_{100 + i}", seed=i * 37 + 13)
            for i in range(num_sensors)
        ]
        self._idx        = 0
        self._stop_event = threading.Event()
        self.client      = mqtt.Client(client_id="live_sensor_publisher")
        self.client.on_connect = _on_connect
        logger.info("LiveSensorPublisher ready: %d sensors", num_sensors)

    def connect(self):
        self.client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        self.client.loop_start()
        time.sleep(0.8)

    def disconnect(self):
        self._stop_event.set()
        self.client.loop_stop()
        self.client.disconnect()

    def publish_once(self) -> dict:
        sensor  = self.sensors[self._idx]
        self._idx = (self._idx + 1) % len(self.sensors)

        reading = sensor.reading()
        state   = reading.pop("_state")   # strip internal field

        result = self.client.publish(MQTT_TOPIC_SENSORS,
                                     json.dumps(reading), qos=1)

        # Colour-coded terminal output: green=normal orange=burst red=leak
        c = {"NORMAL": "\033[32m", "LEAKING": "\033[31m",
             "BURST": "\033[33m"}.get(state, "")
        r = "\033[0m"
        logger.info("%s%-10s%s %s  p=%5.2f  f=%5.2f  a=%4.2f  [%s]",
                    c, reading["sensor_id"], r,
                    "✓" if result.rc == 0 else "✗",
                    reading["pressure"], reading["flow"],
                    reading["acoustic"], state)
        return reading

    def run_forever(self, interval: float = STREAM_INTERVAL_SEC):
        # Spread all sensors evenly across the interval
        per_sensor_sleep = interval / len(self.sensors)
        logger.info(
            "Streaming %d sensors  interval=%.1fs  "
            "(%.2fs per sensor)  leak_prob=%.0f%%",
            len(self.sensors), interval,
            per_sensor_sleep, LEAK_PROBABILITY * 100
        )
        try:
            while not self._stop_event.is_set():
                self.publish_once()
                time.sleep(per_sensor_sleep)
        except KeyboardInterrupt:
            logger.info("Publisher stopped.")
        finally:
            self.disconnect()

    def run_in_thread(self, interval: float = STREAM_INTERVAL_SEC) -> threading.Thread:
        t = threading.Thread(target=self.run_forever, args=(interval,),
                             daemon=True, name="LiveSensorPublisher")
        t.start()
        return t


# ── Backwards-compatible shim for run_system.py ───────────────────────────────
# run_system.py calls SensorPublisher(stream) — we accept but ignore the stream

class SensorPublisher(LiveSensorPublisher):
    def __init__(self, stream=None, num_sensors: int = NUM_SENSORS):
        super().__init__(num_sensors=num_sensors)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
    )
    pub = LiveSensorPublisher(num_sensors=NUM_SENSORS)
    pub.connect()
    pub.run_forever()