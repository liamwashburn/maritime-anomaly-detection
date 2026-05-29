# Maritime Vessel Anomaly Detection System

A research-informed anomaly detection pipeline for maritime vessel behavior using real AIS (Automatic Identification System) data from the NOAA/US Coast Guard. The system processes vessel position records, engineers behavioral features from transponder signals, and flags suspicious activity using a combination of unsupervised machine learning and rule-based detection.

---

## Overview

This project was developed to explore maritime domain awareness using publicly available AIS data. The methodology was informed by published research on unsupervised approaches to maritime anomaly detection, specifically the decision to use Isolation Forest rather than a supervised classifier, since labeled vessel anomaly data is not readily available in the public domain.

The system covers Rhode Island and Southern New England waters using five days of AIS data (January 1-5, 2025).

---

## Features

- Ingests and decompresses raw NOAA AIS files (.zst / .tgz format)
- Filters records to a Rhode Island geographic bounding box
- Engineers behavioral features from raw transponder signals:
  - Course change rate
  - Inter-ping time gaps (used to detect dark events)
  - Distance from shipping lanes
- Applies Isolation Forest (unsupervised, contamination=0.05) to flag the most anomalous 5% of vessel tracks without labeled training data
- Fuses ML anomaly scores with rule-based detectors for speed spikes, AIS dark events, and erratic course changes into a 0-100 composite risk score per vessel
- Interactive Streamlit dashboard with a Carto vessel tracking map, flagged vessel table, and live filtering

---

## What is a Dark Event?

A dark event occurs when a vessel turns off or stops broadcasting its AIS transponder. All commercial vessels are legally required to broadcast AIS continuously, so going dark is inherently suspicious and can indicate smuggling, illegal fishing, sanctions evasion, or other illicit activity. This project detects dark events by flagging unusually large gaps between position pings for a given vessel.

---

## Data

AIS data is sourced from NOAA's Marine Cadastre / US Coast Guard:

**Download:** https://marinecadastre.gov/ais/

Place downloaded files in the `data/raw/` directory. The processed sample file is excluded from this repo due to GitHub file size limits.

**Dataset used:** January 1-5, 2025 — approximately 662,000 position records filtered to Rhode Island and Southern New England waters.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| Data Processing | pandas, NumPy |
| Decompression | zstandard |
| Machine Learning | scikit-learn (Isolation Forest) |
| Visualization | Streamlit, Plotly, Carto Dark Matter |
| Development | VS Code, Git/GitHub |

---

## Project Structure

```
maritime-anomaly-detection/
├── app.py                  # Streamlit dashboard
├── requirements.txt        # Dependencies
├── data/
│   ├── raw/                # Raw AIS files (not included, see Data section)
│   └── processed/          # Processed CSV (not included, see Data section)
└── README.md
```

---

## Installation

```bash
git clone https://github.com/liamwashburn/maritime-anomaly-detection.git
cd maritime-anomaly-detection
pip install -r requirements.txt
streamlit run app.py
```

---

## Requirements

```
streamlit
pandas
numpy
scikit-learn
plotly
zstandard
```

---

## Research Background

This project was informed by the following published research:

**Primary Reference:**
> Review on Machine Learning Approaches in Maritime Anomaly Detection Based on AIS Data
> World Scientific, 2017
> https://www.worldscientific.com/doi/10.1142/9789813220362_0104

This review covers the use of AIS kinematic data with machine learning algorithms for vessel anomaly detection and informed the overall feature engineering and detection methodology used in this project.

**Secondary Reference:**
> Unsupervised Maritime Anomaly Detection for Intelligent Situational Awareness Using AIS Data
> ScienceDirect, 2023
> https://www.sciencedirect.com/science/article/abs/pii/S0950705123010614

This paper validated the use of an unsupervised approach specifically because labeled vessel anomaly data is not readily available, which is why Isolation Forest was chosen over a supervised classifier.

---

## Author

Liam Washburn
University of Rhode Island — B.S. Data Science
[github.com/liamwashburn](https://github.com/liamwashburn) | [linkedin.com/in/liamwashburn](https://linkedin.com/in/liamwashburn)