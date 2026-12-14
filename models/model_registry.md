# Model registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression | baseline; random_state=42 where applicable | 0.7928 | 0.3457 | 2026-12-14 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | Logistic Regression | selected by 5-fold CV average precision | 0.7928 | 0.3457 | 2026-12-14 |
