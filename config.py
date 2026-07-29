"""Shared configuration, constants and helpers for the airport traffic pipeline."""

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ── Storage ────────────────────────────────────────────────────────────────────
DB = str(BASE_DIR / "flights.db")
CSV_EXPORT_DIR = BASE_DIR / "csv_export"

HDFS_ROOT  = "hdfs://localhost:9000/user/flights"
RAW_PATH   = f"{HDFS_ROOT}/raw/arrivals/arrivals_raw.csv"
CLEAN_PATH = f"{HDFS_ROOT}/clean/arrivals"
AGG_PATH   = f"{HDFS_ROOT}/results/hourly_agg"
HOURLY_PATH = f"{HDFS_ROOT}/results/hourly_ml"
STREAM_PATH = f"{HDFS_ROOT}/streaming"

MODEL_RESULTS_FILE = BASE_DIR / "model_results.json"

# ── OpenSky API ────────────────────────────────────────────────────────────────
BASE_URL = "https://opensky-network.org/api"


def load_credentials():
    """Return (client_id, client_secret).

    Reads the OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET environment variables
    first, then falls back to a local credentials.json (git-ignored).
    """
    client_id = os.environ.get("OPENSKY_CLIENT_ID")
    client_secret = os.environ.get("OPENSKY_CLIENT_SECRET")
    if client_id and client_secret:
        return client_id, client_secret

    cred_file = BASE_DIR / "credentials.json"
    if not cred_file.exists():
        raise FileNotFoundError(
            "No OpenSky credentials found. Set OPENSKY_CLIENT_ID and "
            "OPENSKY_CLIENT_SECRET, or copy credentials.example.json to "
            "credentials.json and fill it in."
        )
    creds = json.loads(cred_file.read_text())
    return creds["clientId"], creds["clientSecret"]


# ── Airports ───────────────────────────────────────────────────────────────────
# Bounding boxes are (lat_min, lat_max, lon_min, lon_max) around each airport,
# used to query the OpenSky /states/all endpoint.
AIRPORT_BBOX = {
    "HECA": (29.9, 30.2, 31.3, 31.7),
    "EGLL": (51.4, 51.6, -0.5, 0.1),
    "KJFK": (40.5, 40.8, -74.0, -73.6),
    "OMDB": (25.1, 25.4, 55.2, 55.5),
    "LFPG": (48.9, 49.1, 2.4, 2.7),
    "EDDF": (49.9, 50.1, 8.4, 8.7),
    "KLAX": (33.8, 34.0, -118.5, -118.2),
    "LTFM": (41.2, 41.4, 28.5, 28.9),
    "WSSS": (1.3, 1.4, 103.8, 104.0),
    "YSSY": (-34.0, -33.8, 151.1, 151.3),
}

AIRPORT_NAMES = {
    "HECA": "Cairo Intl",   "EGLL": "London Heathrow", "KJFK": "New York JFK",
    "OMDB": "Dubai Intl",   "LFPG": "Paris CDG",       "EDDF": "Frankfurt",
    "KLAX": "Los Angeles",  "LTFM": "Istanbul",        "WSSS": "Singapore",
    "YSSY": "Sydney",
}

# Full set of airports in the historical dataset.
ALL_AIRPORTS = [
    "HECA", "EGLL", "KJFK", "OMDB", "LFPG", "EDDF", "LEMD", "LIRF", "EHAM",
    "LTFM", "VHHH", "ZBAA", "RJTT", "RKSI", "WSSS", "VIDP", "FAOR", "SBGR",
    "CYYZ", "YSSY", "KLAX", "KORD", "KDFW", "EDDM", "LOWW",
]

# Airports polled live by 04_stream.py (kept small to stay under API rate limits).
STREAM_AIRPORTS = ["HECA", "EGLL", "KJFK", "OMDB", "LFPG"]

# Airports modelled individually in 06_per_airport.py.
AIRPORTS_ML = ["EGLL", "KJFK", "OMDB", "HECA", "LFPG",
               "EDDF", "KLAX", "KORD", "LTFM", "WSSS"]

# ── ML ─────────────────────────────────────────────────────────────────────────
FEATURE_COLS = ["hour_of_day", "day_of_week", "month", "is_weekend"]


def build_spark(app_name):
    """Create a local SparkSession configured to talk to the dockerised HDFS."""
    os.environ.setdefault("PYSPARK_PYTHON", "python")
    os.environ["HADOOP_USER_NAME"] = "hadoop"

    from pyspark.sql import SparkSession

    spark = (SparkSession.builder
             .appName(app_name)
             .master("local[*]")
             .config("spark.driver.memory", "1g")
             .config("spark.executor.memory", "1g")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.driver.maxResultSize", "512m")
             .config("spark.hadoop.dfs.client.use.datanode.hostname", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def evaluate_regression(preds, label_col="flight_count"):
    """Return RMSE / R2 / MAE for a DataFrame of predictions."""
    from pyspark.ml.evaluation import RegressionEvaluator

    def score(metric):
        return RegressionEvaluator(labelCol=label_col,
                                   predictionCol="prediction",
                                   metricName=metric).evaluate(preds)

    return {"RMSE": score("rmse"), "R2": score("r2"), "MAE": score("mae")}


def banner(text):
    """Print a section header so each pipeline step is easy to spot in the logs."""
    print("=" * 60)
    print(f"  {text}")
    print("=" * 60)
