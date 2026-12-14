"""Customer-level segmentation for Part B."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEGMENT_COLUMNS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders: pd.DataFrame) -> pd.DataFrame:
    """Return one row per observed customer with the three required attributes."""
    required = ["customer_id", *SEGMENT_COLUMNS]
    missing = sorted(set(required) - set(orders.columns))
    if missing:
        raise ValueError(f"Missing segmentation columns: {missing}")
    return orders[required].drop_duplicates("customer_id").reset_index(drop=True)


def fit_segments(orders_path=None, features_path=None, output_dir=None):
    """Evaluate K=2..6, fit K=3, save mappings, joined orders and artifacts."""
    orders_path = Path(orders_path or ROOT / "data/processed/orders_clean.csv")
    features_path = Path(features_path or ROOT / "data/processed/orders_features.csv")
    output_dir = Path(output_dir or ROOT)
    orders = pd.read_csv(orders_path)
    features = pd.read_csv(features_path)
    customers = build_customer_table(orders)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[SEGMENT_COLUMNS])
    rows = []
    fitted = {}
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        rows.append({"K": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(scaled, labels)})
        fitted[k] = model

    # K=3 is supported by the sharp inertia drop and highest silhouette score.
    final_model = fitted[3]
    customers["segment"] = final_model.labels_.astype(int)
    mapping = customers[["customer_id", "segment"]]
    joined = features.merge(mapping, on="customer_id", how="left", validate="many_to_one")
    if joined["segment"].isna().any():
        raise ValueError("Some orders could not be assigned a customer segment.")
    joined["segment"] = joined["segment"].astype(int)

    # Business names are assigned from the observed segment profiles.
    raw_profiles = customers.groupby("segment").agg(
        customers=("customer_id", "nunique"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"),
    ).reset_index()
    order_refund = joined.groupby("segment")["refund_requested"].mean().rename("order_refund_rate")
    profiles = raw_profiles.merge(order_refund, on="segment")

    # Stable descriptive labels based on the three-dimensional customer profile.
    frequent = profiles["orders_last_90d"].idxmax()
    high_value = profiles["avg_order_value_inr"].idxmax()
    new = profiles["customer_tenure_days"].idxmin()
    names = {int(frequent): "Frequent Loyalists", int(high_value): "High-Value Regulars",
             int(new): "New / Occasional Customers"}
    # If two maxima coincide, keep names unique using a deterministic fallback.
    used = set()
    for sid in profiles["segment"].astype(int):
        if sid not in names or names[sid] in used:
            names[sid] = f"Customer Segment {sid}"
        used.add(names[sid])
    profiles["business_name"] = profiles["segment"].map(names)
    customers["business_name"] = customers["segment"].map(names)

    (output_dir / "data/processed").mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    joined.to_csv(output_dir / "data/processed/orders_model.csv", index=False)
    mapping.to_csv(output_dir / "data/processed/customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": final_model,
                 "columns": SEGMENT_COLUMNS, "business_names": names},
                output_dir / "models/segmenter.pkl")
    return pd.DataFrame(rows), profiles, joined, customers
