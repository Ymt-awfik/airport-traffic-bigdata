# Airport Traffic — Big Data Pipeline

An end-to-end big data pipeline for airport arrival traffic: data collection from the
[OpenSky Network](https://opensky-network.org/) API, storage in HDFS, PySpark ETL,
micro-batch streaming, MLlib regression models, and a Streamlit dashboard.

## Architecture

```
OpenSky API ──┐
              ├──> SQLite (flights.db) ──> CSV ──> HDFS (Docker/Hadoop)
Synthetic ────┘                                       │
history                                               ▼
                                          PySpark ETL (clean + features)
                                                      │
                              ┌───────────────────────┼───────────────────────┐
                              ▼                       ▼                       ▼
                     MLlib models (global)   Per-airport models      Streamlit dashboard
```

| File | Role |
|---|---|
| [config.py](config.py) | Shared constants, credentials loader, Spark session builder |
| [01_collect.py](01_collect.py) | Fetch live aircraft counts; build 30 days of arrival history in SQLite |
| [02_upload.py](02_upload.py) | Export SQLite to CSV and upload into HDFS |
| [03_etl.py](03_etl.py) | PySpark ETL — data quality rules, RDD stats, feature engineering |
| [04_stream.py](04_stream.py) | Micro-batch streaming: poll OpenSky every 30s, write batches to HDFS |
| [05_models.py](05_models.py) | Train and compare 4 MLlib regressors + cross-validation |
| [06_per_airport.py](06_per_airport.py) | One Linear Regression model per airport |
| [app.py](app.py) | Streamlit dashboard (overview, analytics, predictions, live stream) |
| [docker-compose.yml](docker-compose.yml) | Hadoop NameNode + DataNode containers |

## Setup

### 1. Requirements

- Python 3.9+
- Docker Desktop (for the Hadoop cluster)
- Java 8 or 11 (required by PySpark)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure OpenSky credentials

Register an API client at [opensky-network.org](https://opensky-network.org/) then
either set environment variables:

```bash
export OPENSKY_CLIENT_ID=your-client-id
export OPENSKY_CLIENT_SECRET=your-client-secret
```

or copy the example file and fill it in:

```bash
cp credentials.example.json credentials.json
```

`credentials.json` is git-ignored — never commit it.

### 4. Start the Hadoop cluster

```bash
docker compose up -d
```

The NameNode web UI is available at http://localhost:9870.

## Running the pipeline

Run the steps in order:

```bash
python 01_collect.py      # collect data -> flights.db
python 02_upload.py       # export CSV -> HDFS
python 03_etl.py          # PySpark ETL -> clean data in HDFS
python 04_stream.py       # live streaming batches (~90s)
python 05_models.py       # train + compare ML models
python 06_per_airport.py  # per-airport models
```

Then launch the dashboard:

```bash
streamlit run app.py
```

## What each step produces

**01_collect.py** — creates `flights.db` with three tables (`arrivals`,
`arrivals_clean`, `live_snapshots`) and roughly 200k arrival records across
25 airports over 30 days.

**03_etl.py** — applies the data quality rules (trim, drop nulls, deduplicate on
`(icao24, airport, first_seen)`, enforce `last_seen >= first_seen`, keep durations
between 5 minutes and 20 hours, restrict to known airports), then derives
`hour_of_day`, `day_of_week`, `duration_hrs` and `date`.

**05_models.py** — trains Linear Regression, Decision Tree, Random Forest and
Gradient Boosted Trees to predict arrivals per airport-hour, plus a 3-fold
cross-validated Random Forest. Writes `model_results.json` (consumed by the
dashboard) and two charts: `model_comparison.png` and `actual_vs_predicted.png`.

## Notes

- Live OpenSky data is used for current aircraft counts and the streaming step.
  The 30-day history is generated synthetically with realistic hourly and
  per-airport traffic distributions, since the free OpenSky tier does not expose
  bulk historical arrivals.
- All HDFS paths live under `/user/flights` and are configured in
  [config.py](config.py).
- Generated artefacts (`flights.db`, `csv_export/`, `*.png`,
  `model_results.json`) are git-ignored.
