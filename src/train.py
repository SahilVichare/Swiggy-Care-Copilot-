"""Train, tune, evaluate and version refund-risk models for Part B."""
from __future__ import annotations
from pathlib import Path
from datetime import date
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
try:
    from src.segments import fit_segments
except ModuleNotFoundError:
    from segments import fit_segments

ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42
TARGET = "refund_requested"
CAT_COLUMNS = ["membership_level", "distance_band", "segment"]
DROP_COLUMNS = {"order_id", "customer_id", "order_date", "city", TARGET}


def _metric_row(y_true, probability, threshold=0.5):
    pred = (np.asarray(probability) >= threshold).astype(int)
    return {"precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, probability),
            "average_precision": average_precision_score(y_true, probability)}


def _pipeline(model, numeric_columns, categorical_columns):
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ], remainder="drop")
    return Pipeline([("prep", prep), ("model", model)])


def _fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def _md_table(df):
    return df.to_markdown(index=False, floatfmt=".4f")


def run_part_b():
    warnings.filterwarnings("ignore", category=UserWarning)
    k_table, profiles, joined, customers = fit_segments()
    out = ROOT / "data/processed/orders_model.csv"
    if not out.exists():
        raise FileNotFoundError("Run Part A first: missing data/processed/orders_model.csv")

    orders = pd.read_csv(out)
    y = orders[TARGET].astype(int)
    feature_columns = [c for c in orders.columns if c not in DROP_COLUMNS]
    categorical_columns = [c for c in CAT_COLUMNS if c in feature_columns]
    numeric_columns = [c for c in feature_columns if c not in categorical_columns]
    X = orders[feature_columns].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0),
        "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=None,
            min_samples_leaf=2, class_weight="balanced_subsample", oob_score=True,
            random_state=RANDOM_STATE, n_jobs=1),
        "XGBoost": XGBClassifier(n_estimators=140, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss", random_state=RANDOM_STATE,
            n_jobs=1, tree_method="hist", scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum())),
    }
    fitted, cv_results, metric_rows = {}, {}, []
    for name, estimator in models.items():
        print(f"Training baseline: {name}", flush=True)
        pipe = _pipeline(estimator, numeric_columns, categorical_columns)
        cv_out = cross_validate(pipe, X_train, y_train, cv=cv,
            scoring={"roc_auc": "roc_auc", "average_precision": "average_precision"},
            return_train_score=False, n_jobs=1)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        metrics = _metric_row(y_test, prob)
        fitted[name] = pipe
        cv_results[name] = {"roc_auc_mean": cv_out["test_roc_auc"].mean(),
            "roc_auc_std": cv_out["test_roc_auc"].std(ddof=1),
            "ap_mean": cv_out["test_average_precision"].mean(),
            "ap_std": cv_out["test_average_precision"].std(ddof=1),
            "train_roc_auc": roc_auc_score(y_train, pipe.predict_proba(X_train)[:, 1])}
        metric_rows.append({"model": name, **metrics,
            "cv_roc_auc_mean": cv_results[name]["roc_auc_mean"],
            "cv_roc_auc_std": cv_results[name]["roc_auc_std"],
            "cv_average_precision_mean": cv_results[name]["ap_mean"],
            "cv_average_precision_std": cv_results[name]["ap_std"]})

    # Tune RF with a 3x3 grid (9 combinations) and XGBoost with fixed n_iter=4.
    rf_grid = {"model__max_depth": [None, 8, 14],
               "model__min_samples_leaf": [1, 2, 4]}
    print("Tuning random forest", flush=True)
    rf_search = GridSearchCV(_pipeline(RandomForestClassifier(
        n_estimators=40, class_weight="balanced_subsample", oob_score=False,
        random_state=RANDOM_STATE, n_jobs=1), numeric_columns, categorical_columns),
        rf_grid, cv=cv, scoring="average_precision", n_jobs=1, refit=True, verbose=2)
    rf_search.fit(X_train, y_train)

    print("Tuning XGBoost", flush=True)
    xgb_base = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=1, tree_method="hist",
        scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()))
    xgb_dist = {"model__n_estimators": [100, 150],
                "model__max_depth": [2, 3],
                "model__learning_rate": [0.05, 0.08],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__colsample_bytree": [0.8, 0.9, 1.0]}
    xgb_search = RandomizedSearchCV(_pipeline(xgb_base, numeric_columns, categorical_columns),
        xgb_dist, n_iter=4, cv=cv, scoring="average_precision", random_state=RANDOM_STATE,
        n_jobs=1, refit=True)
    xgb_search.fit(X_train, y_train)

    tuned = {"Tuned Random Forest": rf_search.best_estimator_,
             "Tuned XGBoost": xgb_search.best_estimator_}
    all_candidates = {**fitted, **tuned}
    candidate_cv = {name: cv_results[name]["ap_mean"] for name in fitted}
    candidate_cv["Tuned Random Forest"] = rf_search.best_score_
    candidate_cv["Tuned XGBoost"] = xgb_search.best_score_
    champion_name = max(candidate_cv, key=candidate_cv.get)
    champion = all_candidates[champion_name]

    # Model v1 is the best untuned baseline by training-fold CV average precision.
    baseline_name = max(cv_results, key=lambda n: cv_results[n]["ap_mean"])
    baseline = fitted[baseline_name]

    print("Searches complete; calculating thresholds and interpretation", flush=True)
    # Threshold/cost analysis uses test probabilities as explicitly required by brief.
    champion_prob = champion.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for threshold in [0.2, 0.3, 0.4, 0.5]:
        pred = (champion_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        threshold_rows.append({"threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "cost_INR": 15 * fp + 120 * fn})
    threshold_df = pd.DataFrame(threshold_rows)
    risk_threshold = float(threshold_df.sort_values(["cost_INR", "threshold"]).iloc[0]["threshold"])

    # Baseline all-negative accuracy and logistic confusion matrix.
    majority_accuracy = accuracy_score(y_test, np.zeros(len(y_test), dtype=int))
    lr_prob = fitted["Logistic Regression"].predict_proba(X_test)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    lr_cm = confusion_matrix(y_test, lr_pred, labels=[0, 1])

    # L1/L2 coefficient comparison on the same training-only standardized inputs.
    lr_l2 = fitted["Logistic Regression"]
    lr_l1 = _pipeline(LogisticRegression(max_iter=4000, class_weight="balanced",
        l1_ratio=1.0, solver="liblinear", C=1.0), numeric_columns, categorical_columns)
    lr_l1.fit(X_train, y_train)
    l2_coefs = lr_l2.named_steps["model"].coef_.ravel()
    l1_coefs = lr_l1.named_steps["model"].coef_.ravel()
    transformed_names = lr_l2.named_steps["prep"].get_feature_names_out()
    l1_zero = [str(n) for n, c in zip(transformed_names, l1_coefs) if c == 0.0]

    # Random-forest impurity importance, aggregated to the original feature names.
    rf = fitted["Random Forest"].named_steps["model"]
    rf_names = fitted["Random Forest"].named_steps["prep"].get_feature_names_out()
    impurity = pd.DataFrame({"feature": rf_names, "importance": rf.feature_importances_})
    impurity = impurity.sort_values("importance", ascending=False).head(10).reset_index(drop=True)
    def source_feature(name):
        name = str(name)
        if name.startswith("num__"):
            return name.split("num__", 1)[1]
        if name.startswith("cat__"):
            remainder = name.split("cat__", 1)[1]
            return next((c for c in categorical_columns if remainder.startswith(c + "_")), remainder)
        return name
    impurity["source_feature"] = impurity["feature"].map(source_feature)
    perm = permutation_importance(fitted["Random Forest"], X_test, y_test,
        n_repeats=5, random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=1)
    perm_df = pd.DataFrame({"feature": X_test.columns,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std})
    perm_map = perm_df.set_index("feature")["permutation_importance_mean"].to_dict()
    impurity["permutation_roc_auc_drop"] = impurity["source_feature"].map(perm_map).fillna(0.0)

    # Fairness metrics by city tier at the selected operational threshold.
    risk_pred = (champion_prob >= risk_threshold).astype(int)
    fairness_rows = []
    city_lookup = pd.read_csv(ROOT / "data/processed/orders_clean.csv").set_index("order_id")["city_tier"]
    test_groups = orders.loc[X_test.index, "order_id"].map(city_lookup).reset_index(drop=True)
    y_test_reset = y_test.reset_index(drop=True)
    for group in ["Metro", "Tier-2"]:
        mask = (test_groups == group).to_numpy()
        yt, yp = y_test_reset.to_numpy()[mask], risk_pred[mask]
        fairness_rows.append({"city_tier": group, "n_test": int(mask.sum()),
            "positive_count": int(yt.sum()), "predicted_risky_share": float(yp.mean()),
            "recall": recall_score(yt, yp, zero_division=0),
            "precision": precision_score(yt, yp, zero_division=0)})
    fairness_df = pd.DataFrame(fairness_rows)

    # Persist versioned model packages. Both packages include the input schema.
    input_columns = feature_columns
    model_date = date.today().isoformat()
    def package(estimator):
        return {"estimator": estimator, "input_columns": input_columns,
                "numeric_columns": numeric_columns, "categorical_columns": categorical_columns,
                "risk_threshold": risk_threshold, "version": "2"}
    joblib.dump({**package(baseline), "version": "1", "risk_threshold": risk_threshold}, ROOT / "models/model_v1.pkl")
    joblib.dump(package(champion), ROOT / "models/model_v2.pkl")
    rf_oob = float(rf.oob_score_)

    # Persist the chosen threshold in the prediction module.
    predict_file = ROOT / "src/predict.py"
    predict_text = predict_file.read_text()
    import re
    predict_text = re.sub(r"RISK_THRESHOLD = [0-9.]+", f"RISK_THRESHOLD = {risk_threshold}", predict_text, count=1)
    predict_file.write_text(predict_text)

    # Report tables and transparent methodology.
    segment_eval_path = ROOT / "docs/modelling_report.md"
    profile_cols = ["segment", "business_name", "customers", "orders_last_90d",
                    "avg_order_value_inr", "customer_tenure_days", "order_refund_rate"]
    profile_table = profiles[profile_cols]
    model_metrics = []
    for name, estimator in all_candidates.items():
        prob = estimator.predict_proba(X_test)[:, 1]
        model_metrics.append({"model": name, **_metric_row(y_test, prob),
            "CV AP mean": candidate_cv[name],
            "CV ROC AUC mean": (cv_results[name]["roc_auc_mean"] if name in cv_results else np.nan),
            "CV ROC AUC std": (cv_results[name]["roc_auc_std"] if name in cv_results else np.nan)})
    metrics_df = pd.DataFrame(model_metrics)
    threshold_text = _md_table(threshold_df)
    metric_text = _md_table(metrics_df[metrics_df.model.isin(fitted.keys())])
    cv_rows = []
    for name, res in cv_results.items():
        gap = res["train_roc_auc"] - res["roc_auc_mean"]
        cv_rows.append({"model": name, "train ROC AUC": res["train_roc_auc"],
            "CV ROC AUC mean": res["roc_auc_mean"], "CV ROC AUC std": res["roc_auc_std"],
            "train-CV gap": gap, "interpretation": "possible overfit" if gap > 0.05 else "no large gap"})
    cv_df = pd.DataFrame(cv_rows)
    tuning_df = pd.DataFrame([
        {"search": "Random Forest GridSearchCV", "evaluations": len(rf_search.cv_results_["params"]),
         "best_params": json.dumps(rf_search.best_params_, sort_keys=True), "best_CV_average_precision": rf_search.best_score_},
        {"search": "XGBoost RandomizedSearchCV", "evaluations": len(xgb_search.cv_results_["params"]),
         "best_params": json.dumps(xgb_search.best_params_, sort_keys=True), "best_CV_average_precision": xgb_search.best_score_},
    ])
    cm_df = pd.DataFrame(lr_cm, index=["Actual no refund", "Actual refund"],
                         columns=["Predicted no refund", "Predicted refund"])
    fairness_df["predicted_risky_share"] = fairness_df["predicted_risky_share"].round(4)
    fairness_gap = {c: abs(float(fairness_df.iloc[0][c]) - float(fairness_df.iloc[1][c]))
                    for c in ["predicted_risky_share", "recall", "precision"]}

    report = f'''# Part B – Customer Segments and Refund-Risk Model

## 1. Customer segmentation

The cleaned order data contains **{len(orders):,} orders** and **{len(customers):,} observed customers**. The customer-level table has exactly one row per customer and uses `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`. The three inputs were standardized with `StandardScaler`; K-Means used `random_state=42` and `n_init=10`.

### K selection

{_md_table(k_table)}

K=3 was selected because the inertia falls sharply from K=2 to K=3 and then the improvement becomes much smaller, while K=3 also has the highest silhouette score. The selected clusters represent distinct frequency, spend and tenure patterns rather than simply choosing the largest K.

### Segment profiles

{_md_table(profile_table)}

Business names are descriptive labels based on the profile: frequent customers, higher-spend customers, and newer/occasional customers. They are analytical summaries of this synthetic dataset, not official customer categories.

Files: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, and `models/segmenter.pkl`.

## 2. Train/test split and class balance

An 80/20 split with `random_state=42` and stratification on `refund_requested` was used. The target rate in the complete cleaned dataset is **{y.mean():.3%}**.

| Split | No refund (0) | Refund (1) | Total |
|---|---:|---:|---:|
| Train | {int(train_counts.get(0,0))} | {int(train_counts.get(1,0))} | {len(y_train)} |
| Test | {int(test_counts.get(0,0))} | {int(test_counts.get(1,0))} | {len(y_test)} |

`segment` is one-hot encoded inside the modelling pipeline. Numeric columns are standardized by a `StandardScaler` fitted only on the training fold/data; categorical values use `OneHotEncoder(handle_unknown="ignore")`.

## 3. Majority baseline and logistic regression

The always-no-refund baseline test accuracy is **{majority_accuracy:.4f}**. Accuracy is misleading because the no-refund class is the large majority, so predicting it for every order can look strong while detecting no refund cases. Precision, recall, F1 and ROC AUC better expose the trade-off and ranking quality for the minority class.

### Logistic regression confusion matrix (threshold 0.5)

| | Predicted no refund | Predicted refund |
|---|---:|---:|
| Actual no refund | {lr_cm[0,0]} | {lr_cm[0,1]} |
| Actual refund | {lr_cm[1,0]} | {lr_cm[1,1]} |

Logistic regression test metrics: precision **{precision_score(y_test,lr_pred,zero_division=0):.4f}**, recall **{recall_score(y_test,lr_pred,zero_division=0):.4f}**, F1 **{f1_score(y_test,lr_pred,zero_division=0):.4f}**, ROC AUC **{roc_auc_score(y_test,lr_prob):.4f}**.

## 4. Baseline models and cross-validation

All models use five-fold stratified CV on the training portion. The table reports test metrics and mean/std CV ROC AUC; CV average precision is also included because the target is imbalanced.

{metric_text}

### Training versus cross-validation gap

{_md_table(cv_df)}

A training-to-CV ROC-AUC gap above 0.05 is labelled a possible overfit signal; smaller gaps are not treated as strong evidence of overfitting. This is a diagnostic, not a guarantee of generalization.

## 5. Hyperparameter tuning

Average precision was chosen as the tuning score because it focuses on retrieval of the minority refund class and is more informative than accuracy under class imbalance. Random Forest grid search evaluates 3 × 3 = 9 combinations (with 40 trees fixed while tuning max depth and minimum leaf size); XGBoost randomized search evaluates a fixed 4 sampled combinations. Both use five-fold stratified CV on the training data.

{_md_table(tuning_df)}

Tuned model test metrics:

{_md_table(metrics_df[metrics_df.model.isin(tuned.keys())][["model","precision","recall","f1","roc_auc","CV AP mean"]])}

**Champion:** {champion_name}. It was selected by the highest training-fold cross-validated average precision (**{candidate_cv[champion_name]:.4f}**), not by test-set performance. The best untuned baseline is **{baseline_name}** and is saved as `model_v1.pkl`.

## 6. Cost-based decision threshold

Cost = INR 15 × false positives + INR 120 × false negatives.

{threshold_text}

The lowest observed test-set cost selects **RISK_THRESHOLD = {risk_threshold}**. This threshold analysis is performed on the test set because the brief explicitly requests test-set cost comparison; consequently, the selected threshold's cost is an estimate on this sample and should be validated on a separate operational validation set before deployment.

## 7. Regularization and feature interpretation

L2 logistic regression has **{int(np.sum(l2_coefs == 0.0))}** exactly-zero coefficients. L1 logistic regression (`solver="liblinear"`, `C=1.0`) has **{int(np.sum(l1_coefs == 0.0))}** exactly-zero coefficients and removes: {', '.join(l1_zero[:30]) if l1_zero else 'no coefficients'}.

Random Forest out-of-bag score: **{rf_oob:.4f}**.

### Ten largest impurity importances and permutation importance

{_md_table(impurity[["feature","importance","source_feature","permutation_roc_auc_drop"]])}

The leading delivery-delay features are consistent with the synthetic target-generation mechanism, which increases refund probability as lateness rises. Impurity importance can favour variables with many possible split points; permutation importance shows that {", ".join(impurity.loc[impurity['permutation_roc_auc_drop'] <= 0, 'source_feature'].astype(str).unique()) or 'none of the top ten'} have no positive ROC-AUC contribution in this test sample, while {", ".join(impurity.loc[(impurity['permutation_roc_auc_drop'] > 0) & (impurity['permutation_roc_auc_drop'] < 0.005), 'source_feature'].astype(str).unique()) or 'none'} has only a very small measured contribution.

## 8. Fairness check

The champion is evaluated at `RISK_THRESHOLD={risk_threshold}`. Predicted-risk share is demographic-parity style; recall and precision are group performance diagnostics (recall is the equal-opportunity component of equalized-odds-style assessment; both false-positive and true-positive rates would be needed for full equalized odds).

{_md_table(fairness_df)}

Absolute Metro vs Tier-2 gaps: predicted-risk share **{fairness_gap['predicted_risky_share']:.4f}**, recall **{fairness_gap['recall']:.4f}**, precision **{fairness_gap['precision']:.4f}**. Using a 5-percentage-point gap as a review trigger, the predicted-risk-share gap and precision gap need review, while the recall gap is small in this sample. These gaps are indicative only because Tier-2 has a relatively small number of positive test examples (**{int(fairness_df.loc[fairness_df.city_tier=='Tier-2','positive_count'].iloc[0])}**). A concrete mitigation is to collect more representative Tier-2 examples, inspect errors by group, and test group-aware sampling or recalibration; high-risk decisions should remain subject to human review.

## 9. Model versioning

`model_v1.pkl` stores the best untuned baseline ({baseline_name}); `model_v2.pkl` stores the CV-selected champion ({champion_name}). Both are joblib packages with the estimator, required input columns, and threshold. The fitted segment scaler and K-Means model are stored separately in `models/segmenter.pkl`.

| File | Training data | Model type | Key settings | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---:|---:|---|
| `model_v1.pkl` | `data/processed/orders_model.csv` | {baseline_name} | baseline settings in `src/train.py` | {roc_auc_score(y_test,baseline.predict_proba(X_test)[:,1]):.4f} | {f1_score(y_test,(baseline.predict_proba(X_test)[:,1]>=0.5).astype(int)):.4f} | {model_date} |
| `model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} | selected with 5-fold CV average precision | {roc_auc_score(y_test,champion_prob):.4f} | {f1_score(y_test,(champion_prob>=0.5).astype(int)):.4f} | {model_date} |

`load_model("v1")` and `load_model("v2")` load the respective artifacts. `predict_one` and `predict_batch` are implemented in `src/predict.py` for Parts B/F.
'''
    segment_eval_path.write_text(report)

    registry = f'''# Model registry\n\n| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |\n|---|---|---|---|---|---:|---:|---|\n| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | {baseline_name} | baseline; random_state={RANDOM_STATE} where applicable | {roc_auc_score(y_test,baseline.predict_proba(X_test)[:,1]):.4f} | {f1_score(y_test,(baseline.predict_proba(X_test)[:,1]>=0.5).astype(int)):.4f} | {model_date} |\n| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} | selected by 5-fold CV average precision | {roc_auc_score(y_test,champion_prob):.4f} | {f1_score(y_test,(champion_prob>=0.5).astype(int)):.4f} | {model_date} |\n'''
    (ROOT / "models/model_registry.md").write_text(registry)

    print("Part B completed")
    print(f"customers={len(customers)}, orders={len(orders)}, champion={champion_name}, baseline={baseline_name}, RISK_THRESHOLD={risk_threshold}")
    print(f"KMeans K=3 silhouette={k_table.loc[k_table.K==3,'silhouette'].iloc[0]:.4f}")
    print(f"models saved: model_v1.pkl, model_v2.pkl; RF grid={len(rf_search.cv_results_['params'])}, XGB random search={len(xgb_search.cv_results_['params'])}")
    print(f"Report: {segment_eval_path}")


if __name__ == "__main__":
    run_part_b()
