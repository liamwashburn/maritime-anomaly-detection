"""
Maritime Domain Awareness — Vessel Anomaly Detection System
Streamlit dashboard for real-time behavioral analysis of AIS vessel data.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from data_processing import load_data
from anomaly_detection import run_full_pipeline
from utils import (
    summarise_flagged_vessels,
    compute_coverage_stats,
    color_risk_level,
    anomaly_type_counts,
    filter_dataframe,
    RISK_COLORS,
    ANOMALY_TYPE_COLORS,
    PLOTLY_DARK_LAYOUT,
)

# ---------------------------------------------------------------------------
# Page config & global styles
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Maritime Domain Awareness",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ACCENT   = "#00d4ff"
ALERT    = "#ff3b3b"
SAFE     = "#00ff88"
BG_MAIN  = "#0a0e1a"
BG_CARD  = "#0d1117"
BG_PANEL = "#111827"
BORDER   = "#1e2a3a"

st.markdown(f"""
<style>
  html, body, [data-testid="stAppViewContainer"] {{
      background-color: {BG_MAIN};
      color: #c9d1d9;
      font-family: 'Courier New', monospace;
  }}
  [data-testid="stSidebar"] {{
      background-color: {BG_CARD};
      border-right: 1px solid {BORDER};
  }}
  [data-testid="stSidebar"] * {{ color: #c9d1d9 !important; }}
  .banner {{
      background: linear-gradient(135deg, #0d1117 0%, #0a1628 100%);
      border: 1px solid {ACCENT};
      border-radius: 6px;
      padding: 18px 24px;
      margin-bottom: 6px;
  }}
  .banner h1 {{
      color: {ACCENT};
      font-size: 1.7rem;
      margin: 0;
      letter-spacing: 2px;
      text-transform: uppercase;
  }}
  .banner p {{
      color: #8b949e;
      margin: 4px 0 0 0;
      font-size: 0.85rem;
      letter-spacing: 1px;
  }}
  .data-notice {{
      background: #161b22;
      border: 1px solid #ffa500;
      border-radius: 4px;
      padding: 8px 16px;
      color: #ffa500;
      font-size: 0.78rem;
      letter-spacing: 0.5px;
      margin-bottom: 12px;
  }}
  .metric-card {{
      background: {BG_CARD};
      border: 1px solid {BORDER};
      border-radius: 6px;
      padding: 16px 20px;
      text-align: center;
  }}
  .metric-label {{
      color: #8b949e;
      font-size: 0.72rem;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      margin-bottom: 6px;
  }}
  .metric-value {{
      color: {ACCENT};
      font-size: 2rem;
      font-weight: bold;
      line-height: 1;
  }}
  .metric-value.alert {{ color: {ALERT}; }}
  .metric-value.safe  {{ color: {SAFE};  }}
  .metric-value.white {{ color: #e6edf3; font-size: 1.1rem; }}
  .section-header {{
      color: {ACCENT};
      font-size: 0.75rem;
      letter-spacing: 3px;
      text-transform: uppercase;
      border-bottom: 1px solid {BORDER};
      padding-bottom: 6px;
      margin: 18px 0 12px 0;
  }}
  .stDataFrame {{ background: {BG_CARD}; }}
  #MainMenu, footer, header {{ visibility: hidden; }}
  .block-container {{ padding-top: 1rem; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=0, show_spinner=False)
def load_and_process() -> pd.DataFrame:
    processed_path = os.path.join(os.path.dirname(__file__), "data", "processed", "ais_ri_sample.csv")
    print(f"Loading from: {processed_path}")
    df = load_data(processed_path)
    print(f"Loaded {len(df)} records")
    return run_full_pipeline(df)


with st.spinner("Initialising detection pipeline…"):
    df = load_and_process()

stats = compute_coverage_stats(df)
flagged_summary = summarise_flagged_vessels(df)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("""
<div class="banner">
  <h1>⚓ Maritime Domain Awareness — Vessel Anomaly Detection System</h1>
  <p>Real-time behavioral analysis using Isolation Forest and rule-based detection &nbsp;|&nbsp;
     AIS Vessel Tracking &nbsp;|&nbsp; US East Coast / North Atlantic</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="data-notice" style="border-color:#00ff88;color:#00ff88;">
  ✓ &nbsp; LIVE DATA MODE — Running on real USCG AIS data, Newport RI area, Jan 1-5 2025.
  &nbsp;|&nbsp; Source: <strong>marinecadastre.gov/ais/</strong>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"<div style='color:{ACCENT};font-size:0.7rem;letter-spacing:2px;text-transform:uppercase;margin-bottom:16px;'>FILTER CONTROLS</div>", unsafe_allow_html=True)

    date_min = df["timestamp"].min().date()
    date_max = df["timestamp"].max().date()
    date_range = (date_min, date_max)

    st.markdown(f"<div style='color:#555;font-size:0.65rem;margin-bottom:8px;'>Coverage: {date_min} to {date_max}</div>", unsafe_allow_html=True)

    st.markdown("---")

    all_types = sorted(df["vessel_type"].unique().tolist())
    vessel_types = st.multiselect(
        "Vessel Type",
        options=all_types,
        default=all_types,
    )

    st.markdown("---")

    risk_options = ["High", "Medium", "Low"]
    risk_levels = st.multiselect(
        "Risk Level",
        options=risk_options,
        default=risk_options,
    )

    st.markdown("---")

    anomalies_only = st.toggle("Anomalies Only", value=False)

    st.markdown("---")
    st.markdown(f"""
    <div style='color:#555;font-size:0.65rem;line-height:1.6;'>
    MODEL<br>
    <span style='color:{ACCENT}'>Isolation Forest</span><br>
    contamination=0.05 | n_estimators=200<br><br>
    RULES<br>
    Speed &gt; 20 kn (non-military)<br>
    Gap &gt; 4 h (dark event)<br>
    Course Δ &gt; 60° per ping<br><br>
    DATA<br>
    {stats['total_vessels']} vessels | {stats['date_start']} → {stats['date_end']}
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------

df_filtered = filter_dataframe(df, date_range, vessel_types, risk_levels, anomalies_only)
stats_filtered = compute_coverage_stats(df_filtered)
flagged_filtered = summarise_flagged_vessels(df_filtered)


# ---------------------------------------------------------------------------
# Section 1 — Metric cards
# ---------------------------------------------------------------------------

st.markdown('<div class="section-header">OPERATIONAL OVERVIEW</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Vessels Tracked</div>
      <div class="metric-value">{stats_filtered['total_vessels']}</div>
    </div>""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Anomalies Detected</div>
      <div class="metric-value alert">{stats_filtered['total_anomalies']:,}</div>
    </div>""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">High-Risk Events</div>
      <div class="metric-value alert">{stats_filtered['high_risk_events']:,}</div>
    </div>""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">Coverage Period</div>
      <div class="metric-value white">{stats_filtered['date_start']}<br>{stats_filtered['date_end']}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Section 2 — Main Map
# ---------------------------------------------------------------------------

st.markdown('<div class="section-header">VESSEL TRACKING MAP — NORTH ATLANTIC / US EAST COAST</div>', unsafe_allow_html=True)

normal_df  = df_filtered[~df_filtered["is_anomaly"]].sample(n=min(5000, len(df_filtered[~df_filtered["is_anomaly"]])), random_state=42)
anomaly_df = df_filtered[df_filtered["is_anomaly"]]

fig_map = go.Figure()

# Normal pings
if not normal_df.empty:
    fig_map.add_trace(go.Scattermapbox(
        lat=normal_df["lat"],
        lon=normal_df["lon"],
        mode="markers",
        marker=dict(size=4, color=ACCENT, opacity=0.5),
        text=normal_df["vessel_name"],
        customdata=np.stack([
            normal_df["vessel_type"],
            normal_df["speed"].round(1),
            normal_df["course"].round(1),
            normal_df["timestamp"].astype(str),
        ], axis=-1),
        hovertemplate=(
            "<b>%{text}</b><br>"
            "Type: %{customdata[0]}<br>"
            "Speed: %{customdata[1]} kn | Course: %{customdata[2]}°<br>"
            "Time: %{customdata[3]}<extra>Normal</extra>"
        ),
        name="Normal",
    ))

# Anomalous pings
if not anomaly_df.empty:
    risk_color_map = anomaly_df["risk_level"].map(RISK_COLORS).fillna(ALERT)
    fig_map.add_trace(go.Scattermapbox(
        lat=anomaly_df["lat"],
        lon=anomaly_df["lon"],
        mode="markers",
        marker=dict(
            size=anomaly_df["risk_score"].clip(8, 22),
            color=risk_color_map,
            opacity=0.85,
        ),
        text=anomaly_df["vessel_name"],
        customdata=np.stack([
            anomaly_df["anomaly_types"],
            anomaly_df["risk_score"].astype(str),
            anomaly_df["risk_level"],
            anomaly_df["speed"].round(1).astype(str),
            anomaly_df["course"].round(1).astype(str),
            anomaly_df["timestamp"].astype(str),
        ], axis=-1),
        hovertemplate=(
            "<b>⚠ %{text}</b><br>"
            "Type: %{customdata[2]} risk<br>"
            "Flags: %{customdata[0]}<br>"
            "Risk Score: %{customdata[1]}/100<br>"
            "Speed: %{customdata[3]} kn | Course: %{customdata[4]}°<br>"
            "Time: %{customdata[5]}<extra>ANOMALY</extra>"
        ),
        name="Anomaly",
    ))

center_lat = df_filtered["lat"].mean() if not df_filtered.empty else 41.5
center_lon = df_filtered["lon"].mean() if not df_filtered.empty else -70.5

fig_map.update_layout(
    mapbox=dict(
        style="carto-darkmatter",
        center=dict(lat=center_lat, lon=center_lon),
        zoom=7,
    ),
    paper_bgcolor=BG_MAIN,
    plot_bgcolor=BG_MAIN,
    margin=dict(l=0, r=0, t=0, b=0),
    height=560,
    legend=dict(
        bgcolor="#0d1117",
        bordercolor=BORDER,
        borderwidth=1,
        font=dict(color="#c9d1d9", size=11),
        x=0.01, y=0.99,
    ),
    showlegend=True,
)

st.plotly_chart(fig_map, use_container_width=True)


# ---------------------------------------------------------------------------
# Section 3 — Charts row
# ---------------------------------------------------------------------------

st.markdown('<div class="section-header">ANOMALY ANALYTICS</div>', unsafe_allow_html=True)

col_left, col_right = st.columns(2)

with col_left:
    type_counts = anomaly_type_counts(df_filtered)
    bar_colors = [ANOMALY_TYPE_COLORS.get(t, ACCENT) for t in type_counts["anomaly_type"]]

    fig_bar = go.Figure(go.Bar(
        x=type_counts["count"],
        y=type_counts["anomaly_type"],
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=type_counts["count"],
        textposition="outside",
        textfont=dict(color="#c9d1d9"),
    ))
    fig_bar.update_layout(
        **{k: v for k, v in PLOTLY_DARK_LAYOUT.items() if k != "yaxis"},
        title=dict(text="Anomaly Type Breakdown", font=dict(color=ACCENT, size=13), x=0),
        height=320,
        margin=dict(l=10, r=30, t=40, b=10),
        xaxis_title="Event Count",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_right:
    risk_data = df_filtered[df_filtered["is_anomaly"]]["risk_score"] if not df_filtered.empty else pd.Series(dtype=float)

    fig_hist = go.Figure(go.Histogram(
        x=risk_data,
        nbinsx=25,
        marker=dict(
            color=risk_data,
            colorscale=[[0, SAFE], [0.3, "#ffa500"], [0.6, ALERT]],
            line=dict(width=0),
        ),
    ))
    fig_hist.add_vline(x=31, line_dash="dash", line_color="#ffa500", annotation_text="Medium", annotation_font_color="#ffa500")
    fig_hist.add_vline(x=61, line_dash="dash", line_color=ALERT, annotation_text="High", annotation_font_color=ALERT)
    fig_hist.update_layout(
        **PLOTLY_DARK_LAYOUT,
        title=dict(text="Risk Score Distribution (Anomalous Records)", font=dict(color=ACCENT, size=13), x=0),
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="Risk Score",
        yaxis_title="Count",
        bargap=0.05,
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# ---------------------------------------------------------------------------
# Section 4 — Flagged vessel table
# ---------------------------------------------------------------------------

st.markdown('<div class="section-header">FLAGGED VESSEL SUMMARY — SORTED BY RISK</div>', unsafe_allow_html=True)

if flagged_filtered.empty:
    st.info("No anomalies match the current filter criteria.")
else:
    display_cols = ["vessel_name", "vessel_type", "anomaly_types", "risk_score", "risk_level", "last_seen"]
    display_df = flagged_filtered[display_cols].copy()
    display_df["last_seen"] = display_df["last_seen"].dt.strftime("%Y-%m-%d %H:%M")
    display_df.columns = ["Vessel", "Type", "Anomaly Flags", "Risk Score", "Risk Level", "Last Seen"]

    styled = (
        display_df.style
        .map(color_risk_level, subset=["Risk Level"])
        .set_properties(**{"background-color": BG_CARD, "color": "#c9d1d9"})
        .format({"Risk Score": "{:d}"})
        .set_table_styles([{
            "selector": "th",
            "props": [
                ("background-color", BG_PANEL),
                ("color", ACCENT),
                ("font-size", "0.75rem"),
                ("letter-spacing", "1px"),
                ("text-transform", "uppercase"),
                ("border-bottom", f"1px solid {BORDER}"),
            ],
        }])
    )
    st.dataframe(styled, use_container_width=True, hide_index=True, height=300)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(f"""
<div style='border-top:1px solid {BORDER};padding-top:10px;color:#3a4553;
            font-size:0.65rem;letter-spacing:1px;text-align:center;'>
  MARITIME DOMAIN AWARENESS SYSTEM &nbsp;|&nbsp;
  ISOLATION FOREST + RULE-BASED DETECTION &nbsp;|&nbsp;
  AIS DATA SOURCE: NOAA / US COAST GUARD &nbsp;|&nbsp;
  NUWC PORTFOLIO PROJECT 2025
</div>
""", unsafe_allow_html=True)