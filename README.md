# Maritime Vessel Anomaly Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?style=flat-square)
![Plotly](https://img.shields.io/badge/Plotly-5.17%2B-purple?style=flat-square)

## Overview

An end-to-end machine learning pipeline for maritime domain awareness, combining unsupervised anomaly detection (Isolation Forest) with rule-based behavioral analysis to identify anomalous vessel activity from AIS (Automatic Identification System) tracking data.

The dashboard surfaces behavioral outliers — speed spikes, erratic course changes, transmission blackouts, and unusual geographic positioning — against a 30-day vessel movement history in the North Atlantic / US East Coast corridor.

---

## Technical Approach

### Data Pipeline & Feature Engineering

Raw AIS pings (MMSI, timestamp, lat/lon, speed, course, vessel type) are transformed into a feature-rich behavioral record per ping:

| Feature | Description |
|---|---|
| `speed` | Instantaneous vessel speed in knots |
| `course_change_rate` | Absolute angular heading change vs. prior ping (°), wrap-corrected |
| `time_gap_minutes` | Minutes elapsed since vessel's last transmission |
| `distance_from_lane` | Estimated nautical miles from the primary North Atlantic shipping corridor |

### Isolation Forest Model

- **Algorithm:** scikit-learn `IsolationForest` (ensemble of 200 isolation trees)
- **Contamination:** `0.05` — expects ~5% of records to be genuine anomalies
- **Input features:** speed, course_change_rate, time_gap_minutes, distance_from_lane (StandardScaler normalized)
- **Output:** raw anomaly score normalized to [0,1] (1 = most anomalous), plus binary `is_anomaly` flag
- **Rationale:** Isolation Forest works well on behavioral telemetry because it isolates outliers via random recursive partitioning rather than assuming a fixed distribution — ideal for the heterogeneous movement patterns of mixed vessel fleets.

### Rule-Based Detection Logic

Three deterministic threshold rules complement the model and provide human-interpretable flags:

| Rule | Condition | Rationale |
|---|---|---|
| **Speed Anomaly** | speed > 20 kn (non-military) | Exceeds practical max for commercial cargo/tanker vessels |
| **Dark Event** | time gap > 4 hours | AIS transponder switched off or jammed — a key MDA red flag |
| **Course Anomaly** | course change > 60° per hourly ping | Indicates evasive maneuvering or navigation distress |

### Risk Scoring Methodology

A composite 0–100 risk score merges both detection layers:

```
risk_score = (IF_score_norm × 40) + (speed_flag × 25) + (dark_flag × 20) + (course_flag × 15)
```

| Score Range | Risk Level |
|---|---|
| 0 – 30 | Low |
| 31 – 60 | Medium |
| 61 – 100 | **High** |

---

## Features

- **Interactive dark-mode map** — full-width Plotly Scattermapbox on Carto Dark Matter tiles; anomalous pings rendered as scaled, color-coded markers; vessel track lines for selected vessel
- **4-metric operational summary** — vessels tracked, anomalies detected, high-risk events, coverage period
- **Sidebar filter controls** — date range slider, vessel type multiselect, risk level filter, anomalies-only toggle, vessel detail selector
- **Anomaly breakdown bar chart** — count by type (Speed Spike, Dark Event, Course Anomaly, Isolation Forest)
- **Risk score distribution histogram** — color-banded by risk tier with threshold markers
- **Flagged vessel summary table** — ranked by risk score, color-coded risk level, anomaly type enumeration
- **Behavioral time-series panel** — per-vessel speed and course plots with anomalous pings highlighted
- **Zero-config synthetic data** — launches instantly with no external files required
- **Hot-swap real data** — drop any conformant AIS CSV into `data/raw/` and restart

---

## Data Sources

Designed for use with AIS (Automatic Identification System) vessel tracking data from NOAA / US Coast Guard. The system currently runs on synthetic data matching the real AIS schema exactly — swap to live data with no code changes.

**Real AIS data:** [marinecadastre.gov/ais/](https://marinecadastre.gov/ais/)

Expected CSV schema:

```
mmsi, timestamp, lat, lon, speed, course, vessel_name, vessel_type
```

---

## Project Structure

```
maritime-anomaly-detection/
├── data/
│   ├── raw/          ← drop real AIS CSVs here
│   └── processed/
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── data_processing.py   # AIS ingestion, synthetic data generation
│   ├── anomaly_detection.py # Isolation Forest + rules + risk scoring
│   └── utils.py             # Shared helpers, styling constants
├── app.py                   # Streamlit dashboard entry point
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch dashboard (synthetic data loads automatically)
streamlit run app.py

# 3. Optional: use real AIS data
#    Copy your AIS CSV to data/raw/vessels.csv then restart
```

The app will be available at `http://localhost:8501`.

---

## Skills Demonstrated

| Category | Technologies / Concepts |
|---|---|
| **Machine Learning** | Unsupervised anomaly detection, Isolation Forest, contamination tuning |
| **Feature Engineering** | Time-series delta features, geospatial distance estimation, angular wrap-correction |
| **Data Pipeline** | Pandas ETL, schema validation, synthetic data generation with controlled anomaly injection |
| **Geospatial Visualization** | Plotly Scattermapbox, Carto tile layers, vessel track rendering |
| **Dashboard Engineering** | Streamlit, multi-section layout, dark theme CSS injection, cached data loading |
| **Scientific Python** | NumPy, pandas, scikit-learn, Plotly |
| **Domain Knowledge** | AIS data schema, maritime vessel behavior modeling, MDA concepts (dark events, speed profiles) |
| **Software Engineering** | Modular src/ package, docstrings, reproducible random seeds, filter pipeline |

---

## Synthetic Data Details

The generated dataset injects the following controlled anomalies for demonstration:

| Anomaly | Count | Description |
|---|---|---|
| Speed Spike | 3 vessels | 22–28 kn bursts lasting 2–6 pings on cargo/tanker vessels |
| Course Anomaly | 2 vessels | 3–6 random heading reversals >90° in a single interval |
| Dark Event | 2 vessels | 6–12 consecutive missing pings (transmission blackout) |
| Location Anomaly | 2 vessels | 3–8 pings repositioned 6–10° outside the shipping corridor |

All other records represent 20 vessels making realistic hourly AIS reports over 30 days in the North Atlantic.
