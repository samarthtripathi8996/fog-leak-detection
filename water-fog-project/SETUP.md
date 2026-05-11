# Smart Water Leak Detection System — Setup Guide

## Overview

This system implements a Fog–Edge IoT architecture for real-time water leak
detection using:

| Component | Technology |
|-----------|-----------|
| Water network simulation | WNTR + EPANET Net3 |
| Dataset | BattLeDIM (synthetic fallback included) |
| Anomaly detection | Isolation Forest (scikit-learn) |
| Sensor streaming | MQTT (paho-mqtt) |
| Fog topology | NetworkX (YAFS-compatible) |
| REST API | FastAPI + uvicorn |
| Dashboard | Folium interactive map |
| Database | SQLite3 |

---

## Prerequisites

- Python 3.10+
- MQTT broker (mosquitto recommended)
- Git

---

## 1. Install Dependencies

```bash
# Clone / enter the project directory
cd water-fog-project

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Linux/macOS
# venv\Scripts\activate           # Windows

# Install Python packages
pip install -r requirements.txt
```

---

## 2. Install MQTT Broker

### Linux (Ubuntu/Debian)
```bash
sudo apt update && sudo apt install -y mosquitto mosquitto-clients
sudo systemctl start mosquitto
```

### macOS
```bash
brew install mosquitto
brew services start mosquitto
```

### Windows
Download from: https://mosquitto.org/download/

### Verify broker is running
```bash
mosquitto_sub -t "water/#" -v &    # listen to all water topics
mosquitto_pub -t "water/test" -m "hello"
```

---

## 3. (Optional) Download BattLeDIM Dataset

```bash
# Download from Zenodo
wget https://zenodo.org/record/4017659/files/battledim_dataset.zip
unzip battledim_dataset.zip -d dataset/
# Rename files to:
#   dataset/battledim_pressures.csv
#   dataset/battledim_flows.csv
```

If the files are not present, the system auto-generates synthetic training data.

---

## 4. Run the Complete System

### Option A: All-in-one (recommended)

```bash
# Full run: trains model, simulates network, starts all services
python run_system.py

# With demo alerts pre-injected (good for dashboard testing)
python run_system.py --demo-alerts

# Skip ML retraining (reuse existing model.pkl)
python run_system.py --skip-train

# Skip WNTR re-simulation (reuse cached data)
python run_system.py --skip-train --skip-sim
```

### Option B: Run modules individually

```bash
# Terminal 1 — Train model
python ml/train_model.py

# Terminal 2 — Start MQTT broker (if not already running)
mosquitto -v

# Terminal 3 — Start Edge AI subscriber
python mqtt/subscriber.py

# Terminal 4 — Run WNTR sim + publish sensor stream
python mqtt/publisher.py

# Terminal 5 — Generate dashboard
python dashboard/map_dashboard.py

# Terminal 6 — Start FastAPI
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 5. Access the System

| Service | URL |
|---------|-----|
| API docs (Swagger) | http://localhost:8000/docs |
| Dashboard map | http://localhost:8000/dashboard |
| List alerts | http://localhost:8000/alerts |
| List sensors | http://localhost:8000/sensors |
| Fog topology | http://localhost:8000/network |
| Health check | http://localhost:8000/status |

---

## 6. API Endpoints Reference

```
GET  /status                — System health check
GET  /alerts                — List all alerts (optional: ?severity=leak)
GET  /alerts/{sensor_id}    — Alerts for a specific sensor
GET  /sensors               — Sensor list with latest readings
GET  /sensors/ids           — Just sensor IDs
GET  /network               — Fog topology JSON
GET  /dashboard             — Interactive Folium map (HTML)
POST /simulate_leak         — Inject synthetic alert (demo)
```

---

## 7. Project Structure

```
water-fog-project/
├── config.py               ← Central configuration (edit this first)
├── requirements.txt
├── run_system.py           ← Master launcher
│
├── dataset/
│   └── README.md           ← BattLeDIM download instructions
│
├── ml/
│   └── train_model.py      ← IsolationForest training
│
├── simulation/
│   ├── wntr_simulator.py   ← WNTR hydraulic simulation + leak injection
│   └── sensor_stream.py    ← Iterator over simulated sensor data
│
├── mqtt/
│   ├── publisher.py        ← Streams sensor data to MQTT broker
│   └── subscriber.py       ← Edge AI: receives data, runs inference
│
├── fog/
│   └── yafs_simulation.py  ← Fog topology + decision engine
│
├── api/
│   └── main.py             ← FastAPI REST API
│
├── dashboard/
│   └── map_dashboard.py    ← Folium interactive map generator
│
└── database/
    └── db.py               ← SQLite read/write helpers
```

---

## 8. Configuration (config.py)

Key settings you may want to change:

| Setting | Default | Description |
|---------|---------|-------------|
| `MQTT_BROKER` | `localhost` | MQTT broker host |
| `NUM_SENSORS` | `12` | Number of virtual sensors |
| `SIM_DURATION_HOURS` | `24` | WNTR simulation window |
| `STREAM_INTERVAL_SEC` | `2` | Seconds between MQTT publishes |
| `NOISE_STDDEV` | `0.5` | Gaussian noise on sensor readings |
| `ISOLATION_FOREST_CONT` | `0.05` | Anomaly fraction in training data |
| `LEAK_SCENARIOS` | see file | List of (node, start_h, end_h, area) |
| `API_PORT` | `8000` | FastAPI port |
| `MAP_CENTER_LAT/LON` | 40.71/–74.00 | Map centre (New York default) |

---

## 9. Alert Severity Levels

| Severity | Colour | Condition |
|----------|--------|-----------|
| `normal` | 🟢 Green | IsolationForest score > 0 |
| `anomaly` | 🟠 Orange | −0.10 < score ≤ 0 |
| `leak` | 🔴 Red | score ≤ −0.10 |

Two concurrent anomaly alerts from different sensors trigger a confirmed
incident in the Fog Decision Engine.

---

## 10. Troubleshooting

**MQTT connection refused**
→ Ensure mosquitto is running: `mosquitto -v`

**WNTR Net3 not found**
→ The system auto-falls back to a synthetic 5-node network. Install the full
  WNTR example data: `pip install wntr --upgrade`

**Model not found**
→ Run `python ml/train_model.py` first, or use `--demo-alerts` flag.

**Port 8000 in use**
→ Change `API_PORT` in config.py, or: `lsof -ti:8000 | xargs kill`
