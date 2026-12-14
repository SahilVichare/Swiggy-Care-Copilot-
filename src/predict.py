"""Prediction helpers shared by Parts B and F."""
from pathlib import Path
import joblib
import pandas as pd
from src.features import build_features

ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.5  # Updated by src/train.py after cost analysis.


def load_model(version="v2"):
    """Load a versioned model package (v1 or v2)."""
    version = str(version).lower().replace("model_", "").replace(".pkl", "")
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'")
    path = ROOT / "models" / f"model_{version}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def _prepare_one(order_dict, package):
    row = dict(order_dict)
    if "refund_requested" in row:
        row.pop("refund_requested")
    if "order_date" not in row:
        raise ValueError("order_date is required")
    parsed_date = pd.to_datetime(row["order_date"], errors="coerce")
    if pd.isna(parsed_date):
        parsed_date = pd.to_datetime(row["order_date"], format="%d-%m-%Y", errors="raise")
    row["order_date"] = parsed_date
    frame = pd.DataFrame([row])
    engineered = build_features(frame)
    customer_id = str(row.get("customer_id", ""))
    mapping = pd.read_csv(ROOT / "data/processed/customer_segments.csv")
    match = mapping.loc[mapping["customer_id"].astype(str) == customer_id, "segment"]
    if match.empty:
        raise ValueError(f"No saved customer segment for customer_id={customer_id!r}")
    engineered["segment"] = int(match.iloc[0])
    return engineered.reindex(columns=package["input_columns"], fill_value=0)


def predict_one(order_dict, version="v2"):
    """Return refund-risk probability for one cleaned order dictionary."""
    package = load_model(version)
    row = _prepare_one(order_dict, package)
    probability = float(package["estimator"].predict_proba(row)[0, 1])
    return probability


def predict_batch(input_csv, output_csv, version="v2"):
    """Predict a CSV batch, write probabilities and flags, and return probabilities."""
    package = load_model(version)
    data = pd.read_csv(input_csv)
    target = data.drop(columns=["refund_requested"], errors="ignore").copy()
    if "order_date" in target:
        parsed = pd.to_datetime(target["order_date"], errors="coerce")
        bad = parsed.isna()
        if bad.any():
            parsed.loc[bad] = pd.to_datetime(target.loc[bad, "order_date"], format="%d-%m-%Y", errors="raise")
        target["order_date"] = parsed
    engineered = build_features(target)
    mapping = pd.read_csv(ROOT / "data/processed/customer_segments.csv")
    engineered = engineered.merge(mapping, on="customer_id", how="left", validate="many_to_one")
    if engineered["segment"].isna().any():
        raise ValueError("Batch contains customer IDs without a saved segment.")
    X = engineered.reindex(columns=package["input_columns"], fill_value=0)
    probabilities = package["estimator"].predict_proba(X)[:, 1]
    result = data.copy()
    result["refund_risk_probability"] = probabilities
    result["refund_risk_flag"] = probabilities >= package.get("risk_threshold", RISK_THRESHOLD)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return pd.DataFrame({"refund_risk_probability": probabilities})
