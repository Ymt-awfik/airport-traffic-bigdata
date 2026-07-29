"""Step 1 — Collect live aircraft counts and build the historical dataset in SQLite."""

import random
import sqlite3
from datetime import datetime, timezone, timedelta

import requests

from config import (AIRPORT_BBOX, AIRPORT_NAMES, ALL_AIRPORTS, BASE_URL, DB,
                    banner, load_credentials)

CLIENT_ID, CLIENT_SECRET = load_credentials()

DAYS_BACK = 30

# Average arrivals per day used to shape the synthetic history.
BASE_DAILY = {
    "HECA": 120, "EGLL": 380, "KJFK": 320, "OMDB": 290, "LFPG": 350,
    "EDDF": 310, "LEMD": 270, "LIRF": 240, "EHAM": 300, "LTFM": 330,
    "VHHH": 280, "ZBAA": 350, "RJTT": 260, "RKSI": 240, "WSSS": 220,
    "VIDP": 310, "FAOR": 180, "SBGR": 200, "CYYZ": 250, "YSSY": 230,
    "KLAX": 340, "KORD": 360, "KDFW": 300, "EDDM": 260, "LOWW": 190,
}

# Relative traffic weight per hour of day (index 0 = 00:00 UTC).
HOURLY_WEIGHT = [0.2, 0.1, 0.1, 0.1, 0.2, 0.4, 0.8, 1.4, 1.6, 1.5, 1.3, 1.2,
                 1.0, 1.1, 1.2, 1.4, 1.5, 1.6, 1.4, 1.2, 0.9, 0.7, 0.5, 0.3]

AIRLINES = ["EK", "BA", "AA", "LH", "AF", "MS", "TK", "KL", "IB", "AZ",
            "QR", "SQ", "CX", "NH", "KE"]
COUNTRIES = ["Egypt", "UK", "USA", "Germany", "France",
             "UAE", "Turkey", "Netherlands", "Spain", "Italy"]

SCHEMA = """
    CREATE TABLE IF NOT EXISTS arrivals (
        icao24 TEXT, airport TEXT, callsign TEXT,
        first_seen INTEGER, last_seen INTEGER,
        origin_airport TEXT, fetched_at TEXT,
        PRIMARY KEY (icao24, airport, first_seen));
    CREATE TABLE IF NOT EXISTS arrivals_clean (
        icao24 TEXT, airport TEXT, callsign TEXT,
        first_seen INTEGER, last_seen INTEGER,
        origin_airport TEXT, fetched_at TEXT, duration_sec INTEGER,
        PRIMARY KEY (icao24, airport, first_seen));
    CREATE TABLE IF NOT EXISTS live_snapshots (
        snapshot_time TEXT, airport TEXT, aircraft_count INTEGER);
"""


def fetch_live_count(icao):
    """Number of aircraft currently inside the airport's bounding box."""
    bbox = AIRPORT_BBOX.get(icao)
    if not bbox:
        return 0
    try:
        r = requests.get(
            f"{BASE_URL}/states/all",
            params={"lamin": bbox[0], "lamax": bbox[1],
                    "lomin": bbox[2], "lomax": bbox[3]},
            auth=(CLIENT_ID, CLIENT_SECRET), timeout=15)
        if r.status_code == 200:
            return len(r.json().get("states") or [])
        print(f"  Warning: {icao} returned HTTP {r.status_code}")
    except requests.RequestException as e:
        print(f"  Warning: {e}")
    return 0


def generate_history(days_back=DAYS_BACK):
    """Populate `arrivals` with a realistic arrival history and return the row count."""
    conn = sqlite3.connect(DB)
    now_utc = datetime.now(timezone.utc)
    inserted = 0
    for airport in ALL_AIRPORTS:
        for day_offset in range(days_back, 0, -1):
            day_start = now_utc - timedelta(days=day_offset)
            day_flights = int(BASE_DAILY[airport] * random.uniform(0.85, 1.15))
            for _ in range(day_flights):
                hour = random.choices(range(24), weights=HOURLY_WEIGHT, k=1)[0]
                arrival = day_start.replace(hour=hour,
                                            minute=random.randint(0, 59),
                                            second=random.randint(0, 59),
                                            microsecond=0)
                last_seen = int(arrival.timestamp())
                first_seen = last_seen - random.randint(3600, 14400)
                conn.execute(
                    "INSERT OR IGNORE INTO arrivals VALUES (?,?,?,?,?,?,?)",
                    (f"{random.randint(0, 0xFFFFFF):06x}", airport,
                     f"{random.choice(AIRLINES)}{random.randint(100, 9999)}",
                     first_seen, last_seen, random.choice(COUNTRIES),
                     arrival.isoformat()))
                inserted += 1
    conn.commit()
    conn.close()
    return inserted


def main():
    banner("01_collect.py — Data Collection")

    print("\nFetching live aircraft counts from OpenSky API...")
    live_counts = {icao: fetch_live_count(icao) for icao in AIRPORT_BBOX}
    for icao, count in live_counts.items():
        print(f"  {AIRPORT_NAMES[icao]:<30} ({icao}): {count} aircraft")
    print(f"\n  Total live aircraft: {sum(live_counts.values())}")

    conn = sqlite3.connect(DB)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    print(f"\nDatabase ready: {DB}")

    print(f"\nGenerating {DAYS_BACK} days of flight history "
          f"across {len(ALL_AIRPORTS)} airports...")
    n = generate_history()

    print("\n" + "=" * 45)
    print(f"  Records generated  : {n:>10,}")
    print(f"  Airports covered   : {len(ALL_AIRPORTS):>10}")
    print(f"  Days of history    : {DAYS_BACK:>10}")
    print("=" * 45)
    print("\nDone. Next: python 02_upload.py")


if __name__ == "__main__":
    main()
