"""Streamlit dashboard for the airport traffic pipeline."""

import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from config import (AIRPORT_BBOX, AIRPORT_NAMES, BASE_URL, DB,
                    MODEL_RESULTS_FILE, load_credentials)

# Airports shown in the short-term prediction tab.
PRED_AIRPORTS = ["EGLL", "KJFK", "HECA", "OMDB", "LFPG", "EDDF", "KLAX", "KORD"]

# Traffic level thresholds (aircraft in the vicinity).
HIGH_THRESHOLD = 25
MED_THRESHOLD = 10

BG = "#0e1117"
LEVEL_COLORS = {"HIGH": "#e74c3c", "MED": "#f39c12", "LOW": "#2ecc71"}

st.set_page_config(page_title="Airport Traffic Dashboard", page_icon="✈️",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #262d40);
        border-radius: 12px; padding: 20px; text-align: center;
        border: 1px solid #2e3650;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
    .metric-label { font-size: 0.85rem; color: #90a4ae; margin-top: 4px; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    .live-badge {
        background: #1b5e20; color: #69f0ae; padding: 3px 10px;
        border-radius: 20px; font-size: 12px; font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def dark_layout(fig, **kwargs):
    """Apply the shared dark theme to a Plotly figure."""
    fig.update_layout(plot_bgcolor=BG, paper_bgcolor=BG,
                      font_color="white", **kwargs)
    return fig


def level_of(value):
    if value >= HIGH_THRESHOLD:
        return "HIGH"
    return "MED" if value >= MED_THRESHOLD else "LOW"


def level_colors(values):
    return [LEVEL_COLORS[level_of(v)] for v in values]


@st.cache_data(ttl=60)
def load_flights():
    conn = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM arrivals", conn)
    conn.close()
    df["last_seen_dt"] = pd.to_datetime(df["last_seen"], unit="s", utc=True)
    df["date"] = df["last_seen_dt"].dt.date
    df["hour"] = df["last_seen_dt"].dt.hour
    df["dow"] = df["last_seen_dt"].dt.dayofweek
    df["duration_sec"] = df["last_seen"] - df["first_seen"]
    df["duration_hrs"] = df["duration_sec"] / 3600
    return df


@st.cache_data(ttl=30)
def load_snapshots():
    conn = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM live_snapshots ORDER BY snapshot_time", conn)
    conn.close()
    return df


@st.cache_data(ttl=300)
def load_model_results():
    """Metrics written by 05_models.py, or None if it hasn't been run yet."""
    if not MODEL_RESULTS_FILE.exists():
        return None
    return json.loads(MODEL_RESULTS_FILE.read_text())


def fetch_live(icao):
    bbox = AIRPORT_BBOX.get(icao)
    if not bbox:
        return 0
    try:
        client_id, client_secret = load_credentials()
        r = requests.get(
            f"{BASE_URL}/states/all",
            params={"lamin": bbox[0], "lamax": bbox[1],
                    "lomin": bbox[2], "lomax": bbox[3]},
            auth=(client_id, client_secret), timeout=10)
        if r.status_code == 200:
            return len(r.json().get("states") or [])
    except (requests.RequestException, FileNotFoundError, KeyError):
        pass
    return 0


def predict_next_hours(df, hours):
    """Polynomial fit of average arrivals per hour, evaluated for `hours`."""
    rows = []
    for airport in PRED_AIRPORTS:
        df_ap = df[df["airport"] == airport]
        if len(df_ap) < 15:
            continue
        hourly_avg = (df_ap.groupby(["date", "hour"]).size().reset_index(name="count")
                           .groupby("hour")["count"].mean().reset_index())
        model = make_pipeline(PolynomialFeatures(2), LinearRegression())
        model.fit(hourly_avg[["hour"]], hourly_avg["count"])
        preds = np.maximum(0, model.predict(np.array(hours).reshape(-1, 1))).round(1)
        for h, p in zip(hours, preds):
            rows.append({"Airport": airport, "Hour": f"{h:02d}:00",
                         "Predicted Flights/hr": p, "Level": level_of(p)})
    return pd.DataFrame(rows)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("✈️ Airport Traffic")
    st.markdown("**Big Data Final Project**")
    st.markdown("---")

    st.markdown("### Controls")
    refresh = st.button("🔄 Refresh Live Data", use_container_width=True)
    fetch_live_flag = st.toggle("Fetch live OpenSky data", value=True)

    st.markdown("---")
    st.markdown("### Stack")
    st.markdown("""
    - **Data:** OpenSky Network API
    - **Storage:** SQLite + HDFS
    - **Processing:** PySpark
    - **ML:** PySpark MLlib
    - **Infra:** Docker + Hadoop
    """)

# ── Load data ──────────────────────────────────────────────────────────────────
try:
    df = load_flights()
    snapshots = load_snapshots()
except Exception as e:
    st.error(f"Could not load {DB}: {e}")
    st.info("Run `python 01_collect.py` first to build the database.")
    st.stop()

if fetch_live_flag and (refresh or "live_counts" not in st.session_state):
    with st.spinner("Fetching live aircraft from OpenSky..."):
        st.session_state["live_counts"] = {icao: fetch_live(icao) for icao in AIRPORT_BBOX}
        st.session_state["live_time"] = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

live_counts = st.session_state.get("live_counts", {icao: 0 for icao in AIRPORT_BBOX})
live_time = st.session_state.get("live_time", "—")

# ── Header ─────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.title("✈️ Airport Traffic Pipeline Dashboard")
    st.markdown("Real-time flight data · ETL · Machine Learning · Streaming")
with col_h2:
    st.markdown(f"""
    <div style="text-align:right; padding-top:20px;">
        <span class="live-badge">● LIVE</span>
        <div style="color:#90a4ae; font-size:12px; margin-top:6px;">
        Last updated: {live_time}
        </div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── KPI cards ──────────────────────────────────────────────────────────────────
dates = pd.to_datetime(df["date"])
day_span = (dates.max() - dates.min()).days + 1

for col, value, label in zip(st.columns(5), [
    f"{len(df):,}",
    str(df["airport"].nunique()),
    f"{day_span} days",
    str(sum(live_counts.values())),
    str(len(snapshots)),
], ["Total Clean Records", "Airports Covered", "Historical Data",
    "Live Aircraft Now", "Stream Snapshots"]):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("### ")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊  Overview", "🔥  Analytics", "🤖  ML Predictions", "📡  Live Stream"])

# ── Tab 1 — Overview ───────────────────────────────────────────────────────────
with tab1:
    col1, col2 = st.columns(2)

    airport_counts = (df.groupby("airport").size()
                        .reset_index(name="flights")
                        .sort_values("flights", ascending=False))

    with col1:
        st.subheader(f"Total Flights per Airport ({day_span} days)")
        fig = px.bar(airport_counts, x="airport", y="flights",
                     color="flights", color_continuous_scale="Blues",
                     labels={"airport": "Airport (ICAO)", "flights": "Total Flights"})
        st.plotly_chart(dark_layout(fig, showlegend=False, coloraxis_showscale=False),
                        use_container_width=True)

    with col2:
        st.subheader("Live Aircraft Count (OpenSky Right Now)")
        live_df = pd.DataFrame([
            {"airport": icao,
             "name": AIRPORT_NAMES.get(icao, icao),
             "count": live_counts.get(icao, 0)}
            for icao in AIRPORT_BBOX
        ]).sort_values("count", ascending=False)

        fig2 = go.Figure(go.Bar(x=live_df["airport"], y=live_df["count"],
                                marker_color=level_colors(live_df["count"]),
                                text=live_df["count"], textposition="outside"))
        st.plotly_chart(dark_layout(
            fig2,
            xaxis_title="Airport (ICAO)", yaxis_title="Aircraft in Vicinity",
            annotations=[dict(
                x=0.5, y=1.12, xref="paper", yref="paper", showarrow=False,
                text=(f"🟢 LOW (&lt;{MED_THRESHOLD})  "
                      f"🟡 MEDIUM ({MED_THRESHOLD}-{HIGH_THRESHOLD})  "
                      f"🔴 HIGH (&gt;{HIGH_THRESHOLD})"),
                font=dict(size=11, color="#90a4ae"))]),
            use_container_width=True)

    st.subheader("Daily Arrivals — Top 5 Airports")
    top5 = airport_counts.head(5)["airport"].tolist()
    daily = (df[df["airport"].isin(top5)]
             .groupby(["date", "airport"]).size().reset_index(name="count"))
    daily["date"] = pd.to_datetime(daily["date"])
    fig3 = px.line(daily, x="date", y="count", color="airport", markers=True,
                   labels={"date": "Date", "count": "Flights/Day", "airport": "Airport"})
    st.plotly_chart(dark_layout(fig3), use_container_width=True)

# ── Tab 2 — Analytics ──────────────────────────────────────────────────────────
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Hourly Traffic Pattern (All Airports)")
        hourly = df.groupby("hour").size().reset_index(name="count")
        peak_hours = {8, 9, 10, 17, 18, 19}
        fig4 = go.Figure(go.Bar(
            x=hourly["hour"], y=hourly["count"],
            marker_color=["#e74c3c" if h in peak_hours else "#3498db"
                          for h in hourly["hour"]],
            text=hourly["count"], textposition="outside", texttemplate="%{text:,}"))
        st.plotly_chart(dark_layout(
            fig4, xaxis_title="Hour of Day (UTC)", yaxis_title="Total Flights",
            xaxis=dict(tickmode="linear", tick0=0, dtick=1)),
            use_container_width=True)

    with col2:
        st.subheader("Flights by Day of Week")
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_df = df.groupby("dow").size().reset_index(name="count")
        dow_df["day"] = dow_df["dow"].map(dict(enumerate(dow_names)))
        fig5 = px.bar(dow_df, x="day", y="count", color="count",
                      color_continuous_scale="Viridis",
                      labels={"day": "Day", "count": "Flights"})
        st.plotly_chart(dark_layout(fig5, showlegend=False, coloraxis_showscale=False),
                        use_container_width=True)

    st.subheader("Congestion Heatmap — Airport vs Hour of Day")
    pivot = (df.groupby(["airport", "hour"]).size().reset_index(name="count")
               .pivot(index="airport", columns="hour", values="count").fillna(0))
    fig6 = px.imshow(pivot, color_continuous_scale="RdYlGn_r", aspect="auto",
                     labels=dict(x="Hour of Day (UTC)", y="Airport", color="Flights"))
    st.plotly_chart(dark_layout(fig6), use_container_width=True)

    st.subheader("Flight Duration Distribution")
    fig7 = px.histogram(df[df["duration_sec"] < 72_000], x="duration_sec", nbins=50,
                        color_discrete_sequence=["#4fc3f7"],
                        labels={"duration_sec": "Duration (seconds)"})
    st.plotly_chart(dark_layout(fig7), use_container_width=True)

# ── Tab 3 — ML predictions ─────────────────────────────────────────────────────
with tab3:
    st.subheader("Predicted Traffic — Next 6 Hours")
    st.caption("Model: Polynomial Regression (degree 2) trained on "
               "hourly averages per airport")

    now_hour = datetime.now(timezone.utc).hour
    pred_df = predict_next_hours(df, [(now_hour + i) % 24 for i in range(1, 7)])

    if pred_df.empty:
        st.warning("Not enough history to predict. Run `python 01_collect.py` first.")
    else:
        fig8 = px.bar(pred_df, x="Hour", y="Predicted Flights/hr", color="Level",
                      facet_col="Airport", facet_col_wrap=4,
                      color_discrete_map=LEVEL_COLORS,
                      labels={"Predicted Flights/hr": "Flights/hr"})
        fig8.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        st.plotly_chart(dark_layout(fig8, showlegend=True, height=500),
                        use_container_width=True)

        st.markdown("---")
        st.subheader("Prediction Table")
        pivot_pred = pred_df.pivot(index="Airport", columns="Hour",
                                   values="Predicted Flights/hr")
        st.dataframe(pivot_pred.style.background_gradient(cmap="RdYlGn_r", axis=None),
                     use_container_width=True)

    st.markdown("---")
    st.subheader("ML Model Performance (PySpark MLlib)")

    model_results = load_model_results()
    if model_results is None:
        st.info("No model metrics yet. Run `python 05_models.py` to generate "
                "`model_results.json`.")
    else:
        ml_results = pd.DataFrame([
            {"Model": name, "RMSE": m["RMSE"], "R²": m["R2"], "MAE": m["MAE"]}
            for name, m in model_results["results"].items()
        ])
        best_name = model_results["best_model"]
        best_idx = ml_results.index[ml_results["Model"] == best_name][0]

        st.dataframe(
            ml_results.style.apply(
                lambda row: ["background-color: #1b5e20; color: #69f0ae"
                             if row.name == best_idx else "" for _ in row],
                axis=1),
            use_container_width=True, hide_index=True)

        best = model_results["results"][best_name]
        st.success(f"Best model: {best_name}  —  RMSE={best['RMSE']:.4f}  |  "
                   f"R²={best['R2']:.4f}  |  MAE={best['MAE']:.4f}")

# ── Tab 4 — Live stream ────────────────────────────────────────────────────────
with tab4:
    st.subheader("Real-Time Streaming Data (from OpenSky batches)")

    if snapshots.empty:
        st.warning("No streaming data yet. Run `python 04_stream.py` first.")
    else:
        snapshots["snapshot_time"] = pd.to_datetime(snapshots["snapshot_time"])
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Latest Aircraft Count per Airport**")
            latest = (snapshots.groupby("airport")["aircraft_count"]
                               .last().reset_index()
                               .sort_values("aircraft_count", ascending=False))
            fig9 = go.Figure(go.Bar(
                x=latest["airport"], y=latest["aircraft_count"],
                marker_color=level_colors(latest["aircraft_count"]),
                text=latest["aircraft_count"], textposition="outside"))
            st.plotly_chart(dark_layout(fig9, xaxis_title="Airport",
                                        yaxis_title="Aircraft Count"),
                            use_container_width=True)

        with col2:
            st.markdown("**Aircraft Count Over Time**")
            fig10 = px.line(snapshots, x="snapshot_time", y="aircraft_count",
                            color="airport", markers=True,
                            labels={"snapshot_time": "Time (UTC)",
                                    "aircraft_count": "Aircraft",
                                    "airport": "Airport"})
            st.plotly_chart(dark_layout(fig10), use_container_width=True)

        st.markdown("**Raw Snapshot Data**")
        st.dataframe(snapshots.sort_values("snapshot_time", ascending=False).head(30),
                     use_container_width=True, hide_index=True)

        st.info(f"Total snapshots: {len(snapshots)}  |  "
                f"Batches: {snapshots['snapshot_time'].nunique()}  |  "
                f"Total aircraft observed: {snapshots['aircraft_count'].sum()}")
