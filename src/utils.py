"""
Shared utility functions for the maritime anomaly detection dashboard.
"""

import pandas as pd
import numpy as np
from typing import Dict, List


RISK_COLORS = {
    "High":   "#ff3b3b",
    "Medium": "#ffa500",
    "Low":    "#00ff88",
}

ANOMALY_TYPE_COLORS = {
    "Speed Spike":      "#ff3b3b",
    "Dark Event":       "#ff8c00",
    "Course Anomaly":   "#ffdd00",
    "Isolation Forest": "#cc44ff",
    "Normal":           "#00d4ff",
}

PLOTLY_DARK_LAYOUT = dict(
    paper_bgcolor="#0a0e1a",
    plot_bgcolor="#0d1117",
    font=dict(color="#c9d1d9", family="monospace"),
    xaxis=dict(gridcolor="#1e2a3a", zerolinecolor="#1e2a3a"),
    yaxis=dict(gridcolor="#1e2a3a", zerolinecolor="#1e2a3a"),
)


def summarise_flagged_vessels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-vessel anomaly statistics for the dashboard summary table.

    For each vessel that has at least one anomalous record, returns a single
    row with the highest risk score observed, a deduplicated list of anomaly
    types, and the timestamp of the most recent ping.

    Parameters
    ----------
    df : pd.DataFrame
        Fully scored AIS records (output of run_full_pipeline).

    Returns
    -------
    pd.DataFrame
        One row per flagged vessel, sorted by risk_score descending.
        Columns: vessel_name, vessel_type, mmsi, anomaly_types,
                 risk_score, risk_level, last_seen.
    """
    flagged = df[df["is_anomaly"]].copy()
    if flagged.empty:
        return pd.DataFrame(columns=[
            "vessel_name", "vessel_type", "mmsi",
            "anomaly_types", "risk_score", "risk_level", "last_seen",
        ])

    def _agg(group: pd.DataFrame) -> pd.Series:
        best = group.loc[group["risk_score"].idxmax()]
        all_types = set()
        for t in group["anomaly_types"]:
            for part in t.split(", "):
                if part and part != "Normal":
                    all_types.add(part)
        return pd.Series({
            "vessel_name":   best["vessel_name"],
            "vessel_type":   best["vessel_type"],
            "anomaly_types": ", ".join(sorted(all_types)),
            "risk_score":    int(best["risk_score"]),
            "risk_level":    best["risk_level"],
            "last_seen":     group["timestamp"].max(),
        })

    summary = flagged.groupby("mmsi").apply(_agg).reset_index()
    return summary.sort_values("risk_score", ascending=False).reset_index(drop=True)


def get_vessel_timeseries(df: pd.DataFrame, mmsi: int) -> pd.DataFrame:
    """
    Extract the full time-series for a single vessel, including anomaly flags.

    Parameters
    ----------
    df : pd.DataFrame
        Fully scored AIS records.
    mmsi : int
        MMSI of the vessel to extract.

    Returns
    -------
    pd.DataFrame
        Records for the vessel sorted by timestamp, with all feature and
        score columns intact.
    """
    return df[df["mmsi"] == mmsi].sort_values("timestamp").reset_index(drop=True)


def compute_coverage_stats(df: pd.DataFrame) -> Dict:
    """
    Compute top-level statistics displayed in the dashboard metrics row.

    Parameters
    ----------
    df : pd.DataFrame
        Fully scored AIS records.

    Returns
    -------
    dict
        Keys: total_vessels, total_anomalies, high_risk_events,
              date_start, date_end.
    """
    return {
        "total_vessels":    df["mmsi"].nunique(),
        "total_anomalies":  int(df["is_anomaly"].sum()),
        "high_risk_events": int((df["risk_level"] == "High").sum()),
        "date_start":       df["timestamp"].min().strftime("%Y-%m-%d"),
        "date_end":         df["timestamp"].max().strftime("%Y-%m-%d"),
    }


def color_risk_level(val: str) -> str:
    """
    Return a CSS background-color style string for a risk level label.

    Intended for use with pandas Styler.map() in Streamlit tables.

    Parameters
    ----------
    val : str
        Risk level string: 'High', 'Medium', or 'Low'.

    Returns
    -------
    str
        CSS style string, e.g. 'background-color: #ff3b3b; color: white'.
    """
    color = RISK_COLORS.get(val, "#333333")
    return f"background-color: {color}22; color: {color}; font-weight: bold"


def anomaly_type_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count occurrences of each anomaly type across all records for charting.

    Parameters
    ----------
    df : pd.DataFrame
        Fully scored AIS records.

    Returns
    -------
    pd.DataFrame
        Columns: anomaly_type, count — one row per type, sorted descending.
    """
    counts: Dict[str, int] = {
        "Speed Spike":      int(df["speed_anomaly"].sum()),
        "Dark Event":       int(df["dark_event"].sum()),
        "Course Anomaly":   int(df["course_anomaly"].sum()),
        "Isolation Forest": int(df["if_anomaly"].sum()),
    }
    out = (
        pd.DataFrame(list(counts.items()), columns=["anomaly_type", "count"])
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    return out


def filter_dataframe(
    df: pd.DataFrame,
    date_range: List,
    vessel_types: List[str],
    risk_levels: List[str],
    anomalies_only: bool,
) -> pd.DataFrame:
    """
    Apply dashboard sidebar filters to the full AIS dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Fully scored AIS records.
    date_range : list of [datetime, datetime]
        Inclusive start and end dates selected by the user.
    vessel_types : list of str
        Vessel type labels to include (e.g. ['Cargo', 'Tanker']).
    risk_levels : list of str
        Risk level labels to include (e.g. ['High', 'Medium']).
    anomalies_only : bool
        When True, only return records flagged as anomalous.

    Returns
    -------
    pd.DataFrame
        Filtered records.
    """
    mask = (
        (df["timestamp"] >= pd.Timestamp(date_range[0]))
        & (df["timestamp"] <= pd.Timestamp(date_range[1]))
    )
    if vessel_types:
        mask &= df["vessel_type"].isin(vessel_types)
    if risk_levels:
        mask &= df["risk_level"].isin(risk_levels)
    if anomalies_only:
        mask &= df["is_anomaly"]
    return df[mask].reset_index(drop=True)
