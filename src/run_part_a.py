"""Run Part A end-to-end and generate the required Markdown reports."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import read_orders, read_tickets, audit_orders, clean_orders
from src.features import build_features, DISTANCE_BINS, DISTANCE_LABELS, MEMBERSHIP_MAPPING

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "docs"
PROCESSED.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

orders = read_orders(RAW / "orders.csv")
tickets = read_tickets(RAW / "tickets.csv")
audit = audit_orders(orders)

# ---------------------------- audit report
lines = ["# Data Audit – Part A", "", "## Raw orders overview", "",
         f"- Raw shape: **{audit['shape'][0]} rows × {audit['shape'][1]} columns**",
         f"- Fully duplicated rows: **{audit['duplicate_rows']}**", "",
         "### Data types", "", "| Column | Data type |", "|---|---|"]
lines += [f"| {col} | {dtype} |" for col, dtype in audit["dtypes"].items()]
lines += ["", "### Missing values", "", "| Column | Missing count |", "|---|---:|"]
lines += [f"| {col} | {int(value)} |" for col, value in audit["missing"].items()]
lines += ["", "### Numeric descriptive statistics", "",
          audit["numeric_describe"].round(3).to_markdown(), "",
          "## Cleaning decisions", "",
          "1. **Duplicates:** removed exact duplicate rows using `drop_duplicates(keep='first')`. The generator deliberately adds 80 duplicate rows; retaining duplicates would double-count orders and bias later analysis.",
          "2. **Order date:** parsed using the explicit format `%d-%m-%Y` so day and month are not ambiguously interpreted.",
          f"3. **Restaurant rating:** missing values were filled with the cleaned-data median ({orders['restaurant_rating'].median():.2f}). The median is robust to skew and avoids the influence of unusually low or high ratings.",
          f"4. **Customer age:** missing values were filled with the cleaned-data median ({orders['customer_age'].median():.1f} years). The median is appropriate for a numeric demographic field and is less sensitive to extremes than the mean.",
          "5. **High-value orders:** values outside the 1.5×IQR fences are flagged in `is_high_value_order` and retained. Removing them could discard genuine expensive orders and erase potentially useful refund-risk information; the flag lets later models identify them.",
          f"6. **Order-value IQR fences:** lower = INR {orders['order_value_inr'].quantile(.25) - 1.5*(orders['order_value_inr'].quantile(.75)-orders['order_value_inr'].quantile(.25)):.2f}; upper = INR {orders['order_value_inr'].quantile(.75) + 1.5*(orders['order_value_inr'].quantile(.75)-orders['order_value_inr'].quantile(.25)):.2f}.",
          f"7. **Distance bands:** edges in km = {DISTANCE_BINS}; labels = {DISTANCE_LABELS}. The final open-ended band covers distances above 12 km.",
          "8. **Membership encoding:** Basic=0, Silver=1, Gold=2. This preserves the actual business order of membership levels. Alphabetical encoding would assign numbers according to spelling rather than benefits or rank, potentially reversing or distorting the intended order.",
          "9. **One-hot encoding:** city tier, cuisine category, payment mode and weather are nominal categories, so separate indicator columns avoid imposing a false numeric order.",
          "10. **Scaling:** no scaling is performed in Part A. Model-specific scaling must be fitted on training data only to avoid allowing test-set distribution information to influence training; the assignment intentionally computes cleaning and segmentation statistics on all rows as a known simplification.",
          "", "## Cleaned output validation", ""]
cleaned = clean_orders(orders)
features = build_features(cleaned)
cleaned.to_csv(PROCESSED / "orders_clean.csv", index=False)
features.to_csv(PROCESSED / "orders_features.csv", index=False)
lines += [f"- Cleaned shape: **{cleaned.shape[0]} rows × {cleaned.shape[1]} columns**",
          f"- Missing cells after cleaning: **{int(cleaned.isna().sum().sum())}**",
          f"- Duplicate order IDs after cleaning: **{int(cleaned['order_id'].duplicated().sum())}**",
          f"- High-value orders flagged: **{int(cleaned['is_high_value_order'].sum())}**",
          f"- Feature table shape: **{features.shape[0]} rows × {features.shape[1]} columns**",
          f"- Missing distance bands: **{int(features['distance_band'].isna().sum())}**", ""]
(DOCS / "data_audit.md").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------- EDA findings
eda = ["# EDA Findings – Part A", "", "## Five-number summaries", "",
       "| Column | Minimum | Q1 | Median | Q3 | Maximum |", "|---|---:|---:|---:|---:|---:|"]
eda_cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
for col in eda_cols:
    s = orders[col].dropna()
    q = s.quantile([0, .25, .5, .75, 1])
    eda.append(f"| {col} | {q.loc[0]:.3f} | {q.loc[.25]:.3f} | {q.loc[.5]:.3f} | {q.loc[.75]:.3f} | {q.loc[1]:.3f} |")
# Compare absolute sample skewness for a reproducible selection.
skews = orders[eda_cols].skew().abs().sort_values(ascending=False)
most_skewed = skews.index[0]
eda += ["", "## Skewness", "",
        f"The most skewed of the four columns is **{most_skewed}** (absolute sample skewness = {skews.iloc[0]:.4f}). Its distribution has the strongest asymmetry; extreme order values contribute to the long right tail." if most_skewed == "order_value_inr" else f"The most skewed column is **{most_skewed}** (absolute sample skewness = {skews.iloc[0]:.4f}), based on absolute sample skewness.",
        "", "## Outliers by the 1.5 × IQR rule", "",
        "| Column | Lower fence | Upper fence | Outlier count |", "|---|---:|---:|---:|"]
for col in eda_cols:
    s = orders[col].dropna(); q1=s.quantile(.25); q3=s.quantile(.75); iqr=q3-q1
    lo=q1-1.5*iqr; hi=q3+1.5*iqr; count=int(((s<lo)|(s>hi)).sum())
    eda.append(f"| {col} | {lo:.3f} | {hi:.3f} | {count} |")
eda += ["", "## Correlation with refund_requested", "",
        "| Numeric column | Pearson correlation |", "|---|---:|"]
num_corr = orders.select_dtypes(include="number").corr(numeric_only=True)["refund_requested"].drop("refund_requested")
num_corr = num_corr.reindex(num_corr.abs().sort_values(ascending=False).index)
eda += [f"| {col} | {val:.5f} |" for col, val in num_corr.items()]
eda += ["", "## Refund rate by categorical groups", ""]
for col in ["city_tier", "payment_mode", "weather"]:
    grouped = orders.groupby(col, dropna=False)["refund_requested"].agg(["count", "sum", "mean"])
    eda += [f"### {col}", "", "| Group | Orders | Refund requests | Refund rate (%) |", "|---|---:|---:|---:|"]
    eda += [f"| {idx} | {int(row['count'])} | {int(row['sum'])} | {row['mean']*100:.2f} |" for idx,row in grouped.iterrows()]
    eda.append("")
(DOCS / "eda_findings.md").write_text("\n".join(eda), encoding="utf-8")

print("PART A COMPLETE")
print("Raw orders:", orders.shape, "Raw tickets:", tickets.shape)
print("Clean orders:", cleaned.shape, "Features:", features.shape)
print("Missing after cleaning:", int(cleaned.isna().sum().sum()))
print("Duplicate order IDs:", int(cleaned.order_id.duplicated().sum()))
print("High-value flags:", int(cleaned.is_high_value_order.sum()))
print("Reports:", DOCS / "data_audit.md", DOCS / "eda_findings.md")
