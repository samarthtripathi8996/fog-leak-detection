# =============================================================================
# database/db.py — SQLite database layer for alerts and sensor readings
# =============================================================================
# Usage: from database.db import init_db, insert_alert, get_all_alerts

import sqlite3
import json
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import DB_PATH

logger = logging.getLogger(__name__)


# ── Schema creation ───────────────────────────────────────────────────────────

def init_db() -> None:
    """Create database tables if they do not already exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS alerts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id   TEXT    NOT NULL,
                pressure    REAL,
                flow        REAL,
                acoustic    REAL,
                score       REAL,           -- Isolation Forest anomaly score
                severity    TEXT,           -- 'normal' | 'anomaly' | 'leak'
                timestamp   INTEGER,
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS sensor_readings (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id   TEXT    NOT NULL,
                pressure    REAL,
                flow        REAL,
                acoustic    REAL,
                timestamp   INTEGER,
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        """)
    logger.info("Database initialised at %s", DB_PATH)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Alerts ────────────────────────────────────────────────────────────────────

def insert_alert(sensor_id: str, pressure: float, flow: float,
                 acoustic: float, score: float, severity: str,
                 timestamp: int) -> None:
    """Persist a detected anomaly / leak alert."""
    sql = """INSERT INTO alerts
             (sensor_id, pressure, flow, acoustic, score, severity, timestamp)
             VALUES (?, ?, ?, ?, ?, ?, ?)"""
    with _connect() as conn:
        conn.execute(sql, (sensor_id, pressure, flow, acoustic,
                           score, severity, timestamp))
    logger.debug("Alert inserted: %s severity=%s score=%.4f",
                 sensor_id, severity, score)


def get_all_alerts(limit: int = 500) -> list[dict]:
    """Return the most recent alerts as a list of dicts."""
    sql = "SELECT * FROM alerts ORDER BY id DESC LIMIT ?"
    with _connect() as conn:
        rows = conn.execute(sql, (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_alerts_by_sensor(sensor_id: str) -> list[dict]:
    sql = "SELECT * FROM alerts WHERE sensor_id = ? ORDER BY id DESC"
    with _connect() as conn:
        rows = conn.execute(sql, (sensor_id,)).fetchall()
    return [dict(r) for r in rows]


# ── Sensor readings ───────────────────────────────────────────────────────────

def insert_reading(sensor_id: str, pressure: float, flow: float,
                   acoustic: float, timestamp: int) -> None:
    sql = """INSERT INTO sensor_readings
             (sensor_id, pressure, flow, acoustic, timestamp)
             VALUES (?, ?, ?, ?, ?)"""
    with _connect() as conn:
        conn.execute(sql, (sensor_id, pressure, flow, acoustic, timestamp))


def get_latest_readings(limit: int = 200) -> list[dict]:
    sql = "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT ?"
    with _connect() as conn:
        rows = conn.execute(sql, (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_sensor_list() -> list[str]:
    """Return unique sensor IDs that have ever published data."""
    sql = "SELECT DISTINCT sensor_id FROM sensor_readings"
    with _connect() as conn:
        rows = conn.execute(sql).fetchall()
    return [r["sensor_id"] for r in rows]


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    init_db()
    insert_reading("node_101", 31.2, 20.5, 1.8, 1700000000)
    insert_alert("node_101", 31.2, 20.5, 1.8, -0.12, "leak", 1700000000)
    print("Alerts:", get_all_alerts())
    print("Readings:", get_latest_readings())
