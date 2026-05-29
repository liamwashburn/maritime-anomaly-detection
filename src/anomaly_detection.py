import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Tuple


MAIN_LANE_LAT = 40.0       # Simplified North Atlantic shipping lane latitude
SPEED_THRESHOLD = 20.0     # knots — flagged for non-military vessels
DARK_THRESHOLD_MIN = 240   # 4 hours in minutes
COURSE_CHANGE_THRESHOLD = 60.0  # degrees per interval


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def calculate_course_change(df: pd.DataFrame) -> pd.Series:
    def _vessel_course_change(group: pd.DataFrame) -> pd.Series:
        delta = group["course"].diff().abs()

        # Wrap-around correction: 350→10 should be 20, not 340
        delta = delta.where(delta <= 180, 360 - delta)
        return delta.fillna(0)

    return df.groupby("mmsi", group_keys=False).apply(_vessel_course_change)


def calculate_time_gaps(df: pd.DataFrame) -> pd.Series:
    def _vessel_gaps(group: pd.DataFrame) -> pd.Series:
        gaps = group["timestamp"].diff().dt.total_seconds().div(60)
        return gaps.fillna(60)

    return df.groupby("mmsi", group_keys=False).apply(_vessel_gaps)


def estimate_distance_from_lane(lat: pd.Series, lon: pd.Series) -> pd.Series:
    lat_dev_nm = (lat - MAIN_LANE_LAT).abs() * 60.0   # 1° lat ≈ 60 NM

    lon_in_range = lon.between(-75, -60)
    lon_dev_nm = pd.Series(np.where(lon_in_range, 0, (lon + 67.5).abs() * 45), index=lat.index)

    return np.sqrt(lat_dev_nm ** 2 + lon_dev_nm ** 2)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)

    df["course_change_rate"] = calculate_course_change(df).values
    df["time_gap_minutes"] = calculate_time_gaps(df).values
    df["distance_from_lane"] = estimate_distance_from_lane(df["lat"], df["lon"]).values
    df["is_military"] = (df["vessel_type"] == "Military").astype(int)

    return df


# ---------------------------------------------------------------------------
# Rule-based detection
# ---------------------------------------------------------------------------

def apply_rule_based_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["speed_anomaly"] = (df["speed"] > SPEED_THRESHOLD) & (df["is_military"] == 0)
    df["dark_event"] = df["time_gap_minutes"] > DARK_THRESHOLD_MIN
    df["course_anomaly"] = df["course_change_rate"] > COURSE_CHANGE_THRESHOLD

    def _summarise_types(row: pd.Series) -> str:
        types = []
        if row["speed_anomaly"]:
            types.append("Speed Spike")
        if row["dark_event"]:
            types.append("Dark Event")
        if row["course_anomaly"]:
            types.append("Course Anomaly")
        return ", ".join(types) if types else "None"

    df["rule_anomaly_types"] = df.apply(_summarise_types, axis=1)
    df["any_rule_flag"] = df["speed_anomaly"] | df["dark_event"] | df["course_anomaly"]

    return df


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------

ISOLATION_FEATURES = [
    "speed",
    "course_change_rate",
    "time_gap_minutes",
    "distance_from_lane",
]


def run_isolation_forest(
    df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, IsolationForest]:
    
    df = df.copy()
    X = df[ISOLATION_FEATURES].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    df["if_score"] = model.score_samples(X_scaled)        # [-inf, 0]; more negative = outlier
    df["if_anomaly"] = model.predict(X_scaled) == -1      # True = outlier

    # Normalise score to [0, 1] (higher = more anomalous) for easier use downstream
    raw = df["if_score"]
    df["if_score_norm"] = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
    df["if_score_norm"] = 1 - df["if_score_norm"]         # invert: 1 = most anomalous

    return df, model


# ---------------------------------------------------------------------------
# Combined risk scoring
# ---------------------------------------------------------------------------

def compute_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if_contrib = df.get("if_score_norm", pd.Series(0, index=df.index)) * 50
    speed_contrib = df["speed_anomaly"].astype(float) * 35
    dark_contrib = df["dark_event"].astype(float) * 25
    course_contrib = df["course_anomaly"].astype(float) * 20

    raw_score = if_contrib + speed_contrib + dark_contrib + course_contrib
    df["risk_score"] = raw_score.clip(0, 100).round().astype(int)

    def _level(score: int) -> str:
        if score >= 61:
            return "High"
        if score >= 31:
            return "Medium"
        return "Low"

    df["risk_level"] = df["risk_score"].apply(_level)
    df["is_anomaly"] = (df["if_anomaly"]) | (df["any_rule_flag"])

    # Consolidated anomaly type list (IF + rules)
    def _full_types(row: pd.Series) -> str:
        types = []
        if row.get("if_anomaly", False):
            types.append("Isolation Forest")
        if row.get("speed_anomaly", False):
            types.append("Speed Spike")
        if row.get("dark_event", False):
            types.append("Dark Event")
        if row.get("course_anomaly", False):
            types.append("Course Anomaly")
        return ", ".join(types) if types else "Normal"

    df["anomaly_types"] = df.apply(_full_types, axis=1)

    return df


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    # 
    df = engineer_features(df)
    df = apply_rule_based_flags(df)
    df, _ = run_isolation_forest(df)
    df = compute_risk_score(df)
    return df
