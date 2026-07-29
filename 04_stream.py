"""Step 4 — Poll the OpenSky live API in batches and write each batch to HDFS."""

import sqlite3
import time
from datetime import datetime, timezone

import requests
from pyspark.sql import functions as F
from pyspark.sql.types import (BooleanType, DoubleType, LongType, StringType,
                               StructField, StructType)

from config import (AIRPORT_BBOX, BASE_URL, DB, STREAM_AIRPORTS, STREAM_PATH,
                    banner, build_spark, load_credentials)

CLIENT_ID, CLIENT_SECRET = load_credentials()

BATCHES = 3
INTERVAL_SEC = 30

# Column order matches the OpenSky /states/all state vector.
STREAM_SCHEMA = StructType([
    StructField("icao24",         StringType(),  True),
    StructField("callsign",       StringType(),  True),
    StructField("origin_country", StringType(),  True),
    StructField("time_position",  LongType(),    True),
    StructField("last_contact",   LongType(),    True),
    StructField("longitude",      DoubleType(),  True),
    StructField("latitude",       DoubleType(),  True),
    StructField("baro_altitude",  DoubleType(),  True),
    StructField("on_ground",      BooleanType(), True),
    StructField("velocity",       DoubleType(),  True),
])


def as_long(v):
    return int(v) if v is not None else None


def as_double(v):
    return float(v) if v is not None else None


def fetch_states(icao):
    """Raw OpenSky state vectors currently inside the airport's bounding box."""
    bbox = AIRPORT_BBOX.get(icao)
    if not bbox:
        return []
    try:
        r = requests.get(
            f"{BASE_URL}/states/all",
            params={"lamin": bbox[0], "lamax": bbox[1],
                    "lomin": bbox[2], "lomax": bbox[3]},
            auth=(CLIENT_ID, CLIENT_SECRET), timeout=15)
        if r.status_code == 200:
            return r.json().get("states") or []
        print(f"  Warning: {icao} returned HTTP {r.status_code}")
    except requests.RequestException as e:
        print(f"  Warning: {e}")
    return []


def to_rows(states):
    return [{"icao24": (s[0] or "").strip(),
             "callsign": (s[1] or "").strip(),
             "origin_country": s[2] or "",
             "time_position": as_long(s[3]),
             "last_contact": as_long(s[4]),
             "longitude": as_double(s[5]),
             "latitude": as_double(s[6]),
             "baro_altitude": as_double(s[7]),
             "on_ground": bool(s[8]),
             "velocity": as_double(s[9])}
            for s in states]


def process_batch(spark, airport, states, batch_time):
    """Write one airport's batch to HDFS and record the count in SQLite."""
    count = len(states)
    if states:
        airborne = sum(1 for s in states if s[8] is not None and not s[8])
        df_batch = (spark.createDataFrame(to_rows(states), schema=STREAM_SCHEMA)
                    .withColumn("airport", F.lit(airport))
                    .withColumn("batch_time", F.lit(batch_time)))
        df_batch.write.mode("append").option("header", True).csv(
            f"{STREAM_PATH}/{airport}")
        print(f"    {airport:<6}: {count:>3} aircraft  "
              f"({airborne} airborne, {count - airborne} on ground)")
    else:
        print(f"    {airport:<6}: 0 aircraft")

    conn = sqlite3.connect(DB)
    conn.execute("INSERT INTO live_snapshots VALUES (?,?,?)",
                 (batch_time, airport, count))
    conn.commit()
    conn.close()


def main():
    spark = build_spark("AirportTraffic_Streaming")
    banner("04_stream.py — Real-Time Streaming")
    print(f"\n  Polling {len(STREAM_AIRPORTS)} airports every "
          f"{INTERVAL_SEC}s for {BATCHES} batches\n")

    for i in range(BATCHES):
        batch_time = datetime.now(timezone.utc).isoformat()
        print(f"  [Batch {i + 1}/{BATCHES}]  {batch_time}")
        for airport in STREAM_AIRPORTS:
            process_batch(spark, airport, fetch_states(airport), batch_time)
        if i < BATCHES - 1:
            print(f"\n  Waiting {INTERVAL_SEC}s...\n")
            time.sleep(INTERVAL_SEC)

    print("\n  Streaming complete.")
    spark.stop()
    print("\nDone. Next: python 05_models.py")


if __name__ == "__main__":
    main()
