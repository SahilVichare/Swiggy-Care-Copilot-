"""Feature engineering utilities for Part A."""
import pandas as pd

# Explicit, ordered business bins; the final edge includes all possible values.
DISTANCE_BINS = [0, 3, 6, 9, 12, float("inf")]
DISTANCE_LABELS = ["0-3 km", "3-6 km", "6-9 km", "9-12 km", "12+ km"]
MEMBERSHIP_MAPPING = {"Basic": 0, "Silver": 1, "Gold": 2}


def build_features(df):
    """Return original cleaned columns plus engineered and one-hot features."""
    features = df.copy()
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    features["delay_min"] = (
        features["actual_delivery_min"] - features["promised_eta_min"]
    )
    features["delay_ratio"] = (
        features["delay_min"] / features["promised_eta_min"]
    )
    features["value_per_item"] = (
        features["order_value_inr"] / features["items_count"]
    )
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        right=True,
        include_lowest=True,
    )
    features["membership_level_code"] = features["membership_level"].map(
        MEMBERSHIP_MAPPING
    ).astype("int64")

    nominal_columns = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    features = pd.get_dummies(
        features,
        columns=nominal_columns,
        prefix=nominal_columns,
        dtype="int64",
    )
    if features["distance_band"].isna().any():
        raise ValueError("At least one delivery distance did not fit a distance band.")
    if features["membership_level_code"].isna().any():
        raise ValueError("Unexpected membership level found.")
    return features
