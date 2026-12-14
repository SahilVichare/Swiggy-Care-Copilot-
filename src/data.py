"""Data loading, auditing, and cleaning utilities for Part A."""
from pathlib import Path
import pandas as pd


def read_orders(path):
    """Read the orders CSV and return a pandas DataFrame."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the tickets CSV and return a pandas DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a structured audit of shape, dtypes, nulls, duplicates and statistics."""
    numeric = df.select_dtypes(include="number")
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": numeric.describe().T,
    }


def clean_orders(df):
    """Clean orders without mutating the input DataFrame.

    Exact duplicate rows are removed. Missing numeric values are imputed with
    their respective medians, which are robust to skew and extreme values.
    Order-value outliers are retained and flagged using the 1.5*IQR rule.
    """
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"], format="%d-%m-%Y", errors="raise"
    )
    rating_median = cleaned["restaurant_rating"].median()
    age_median = cleaned["customer_age"].median()
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower)
        | (cleaned["order_value_inr"] > upper)
    )

    if cleaned["order_id"].duplicated().any():
        raise ValueError("Duplicate order_id values remain after exact-row removal.")
    if cleaned.isna().any().any():
        raise ValueError("Missing values remain after cleaning.")
    return cleaned.reset_index(drop=True)
