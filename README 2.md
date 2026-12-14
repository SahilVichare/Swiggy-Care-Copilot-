# Swiggy Care Copilot

## Overview
A six-part AI/ML capstone that uses a repeatable synthetic food-delivery dataset to predict refund risk, classify customer-care tickets, retrieve policy information, and serve a tool-using care assistant. The data is synthetic and is not Swiggy production or customer data.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Reproduce Parts A and B
Run from the repository root:
```bash
python src/generate_data.py
python src/run_part_a.py
python src/train.py
```

Part B writes:
- `data/processed/orders_model.csv` and `data/processed/customer_segments.csv`
- `models/segmenter.pkl`, `models/model_v1.pkl`, and `models/model_v2.pkl`
- `models/model_registry.md` and `docs/modelling_report.md`

The report contains the K-Means comparison, segment profiles, stratified model evaluation, cross-validation, tuning, threshold cost analysis, feature interpretation, and city-tier fairness checks. The current champion and operating threshold are recorded in the report and in `src/predict.py`.

## Repository layout
- `src/`: reusable Python modules and executable Part scripts.
- `data/raw/`: untouched synthetic generator outputs.
- `data/processed/`: cleaned, engineered, segmented, and model-ready data.
- `docs/`: written reports for each capstone Part.
- `models/`: serialized models and model registry.
- `prompts/`: prompt templates added in Part D.

## Versions used during Part B execution
Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.1.3, joblib 1.5.3, and tabulate 0.10.0. Exact third-party versions are pinned in `requirements.txt`.

## Important limitations
The dataset is synthetic, small, and generated from a known mechanism. The model scores are educational evaluation results, not evidence of real-world Swiggy performance. The decision threshold was selected from the requested test-set cost comparison; a production workflow would select and validate it on a separate validation set. Refund-risk flags are intended to prioritize human review, not automatically deny or approve refunds.
