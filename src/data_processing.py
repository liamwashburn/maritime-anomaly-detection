"""
Data processing for maritime anomaly detection using real AIS data.
"""

import numpy as np
import pandas as pd
from typing import Optional


def load_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load and standardize AIS data from a CSV file.
    Handles both raw USCG AIS column names and pre-standardized column names.

    Parameters
    ----------
    filepath : str, optional
        Path to a real AIS CSV file.

    Returns
    -------
    pd.DataFrame
        Validated AIS DataFrame ready for feature engineering.
    """
    if filepath is None:
        raise ValueError("No filepath provided. Pass the path to your AIS CSV file.")

    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"AIS data file not found: {filepath}")

    # Rename raw USCG AIS columns to standardized names if present
    df = df.rename(columns={
        "base_date_time": "timestamp",
        "latitude": "lat",
        "longitude": "lon",
        "sog": "speed",
        "cog": "course"
    })

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.dropna(subset=["lat", "lon", "speed", "mmsi"])

    # Map numeric vessel type codes to labels
    vessel_type_map = {
        31.0: "Towing", 32.0: "Towing", 33.0: "Dredging",
        52.0: "Tug", 60.0: "Passenger", 70.0: "Cargo",
        80.0: "Tanker", 30.0: "Fishing", 37.0: "Pleasure Craft"
    }
    if df["vessel_type"].dtype != object:
        df["vessel_type"] = df["vessel_type"].map(vessel_type_map).fillna("Other")

    # Validate required columns are present after renaming
    required = {"mmsi", "timestamp", "lat", "lon", "speed", "course", "vessel_type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    return df


