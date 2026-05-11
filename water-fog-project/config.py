# =============================================================================
# config.py — Central configuration for the Water Leak Detection System
# =============================================================================

# ── MQTT ──────────────────────────────────────────────────────────────────────
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TOPIC_SENSORS = "water/sensors"
MQTT_TOPIC_ALERTS  = "water/alerts"

# ── Simulation ────────────────────────────────────────────────────────────────
NUM_SENSORS         = 12          # Number of virtual sensors
SIM_DURATION_HOURS  = 24          # WNTR simulation horizon (hours)
SIM_TIMESTEP        = 3600        # Seconds per timestep
STREAM_INTERVAL_SEC = 2           # How often publisher sends a message
NOISE_STDDEV        = 0.5         # Gaussian noise added to readings

# Leak injection: list of (node_id, start_hour, end_hour, area_m2)
LEAK_SCENARIOS = [
    ("107", 6,  14, 0.005),
    ("169", 10, 18, 0.003),
]

# ── ML Model ──────────────────────────────────────────────────────────────────
MODEL_PATH            = "ml/model.pkl"
ISOLATION_FOREST_CONT = 0.05      # Contamination fraction

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = "database/alerts.db"

# ── API ───────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

# ── Dashboard ─────────────────────────────────────────────────────────────────
MAP_OUTPUT_PATH   = "dashboard/water_map.html"
MAP_CENTER_LAT    = 40.7128        # Default map center (New York as placeholder)
MAP_CENTER_LON    = -74.0060

# ── Fog / YAFS ────────────────────────────────────────────────────────────────
FOG_LATENCY_EDGE_MS  = 5          # ms, edge node processing latency
FOG_LATENCY_FOG_MS   = 20         # ms, fog node processing latency
FOG_LATENCY_CLOUD_MS = 100        # ms, cloud processing latency

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE  = "system.log"

# ── ML Extensions ─────────────────────────────────────────────────────────────
MODEL_TYPE            = "isolation_forest"  # isolation_forest | random_forest | one_class_svm
RF_MODEL_PATH         = "ml/rf_model.pkl"
SVM_MODEL_PATH        = "ml/svm_model.pkl"
ROLLING_WINDOW        = 5           # timesteps for rolling feature calculations
MAX_TRAIN_SAMPLES     = 6000        # cap training data for laptop speed
BATCH_PREDICT_SIZE    = 32          # batch size for inference
MODEL_COMPARE_CSV     = "experiments/model_comparison.csv"

# ── Experiments ───────────────────────────────────────────────────────────────
ENABLE_EXPERIMENTS    = True
EXPERIMENTS_DIR       = "experiments"
RESULTS_CSV           = "experiments/results.csv"
EXPERIMENT_SENSOR_COUNTS = [10, 50, 100]   # for density scaling experiment

# ── Analytics Dashboard ────────────────────────────────────────────────────────
ANALYTICS_OUTPUT_PATH = "dashboard/analytics.html"
HEATMAP_ENABLED       = True

# ── Synthetic Data Generator ──────────────────────────────────────────────────
SYNTHETIC_N_SAMPLES   = 2000        # rows per sensor in synthetic dataset
SYNTHETIC_LEAK_PROB   = 0.05        # fraction of timesteps that are leaks
SIMULATION_INTERVAL   = 3600        # seconds between synthetic timesteps
