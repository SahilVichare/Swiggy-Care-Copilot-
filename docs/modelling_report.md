# Part B – Customer Segments and Refund-Risk Model

## 1. Customer segmentation

The cleaned order data contains **4,000 orders** and **1,048 observed customers**. The customer-level table has exactly one row per customer and uses `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`. The three inputs were standardized with `StandardScaler`; K-Means used `random_state=42` and `n_init=10`.

### K selection

|      K |   inertia |   silhouette |
|-------:|----------:|-------------:|
| 2.0000 | 1473.6338 |       0.5337 |
| 3.0000 |  465.9061 |       0.7000 |
| 4.0000 |  362.4480 |       0.5825 |
| 5.0000 |  305.3022 |       0.5770 |
| 6.0000 |  260.3569 |       0.4918 |

K=3 was selected because the inertia falls sharply from K=2 to K=3 and then the improvement becomes much smaller, while K=3 also has the highest silhouette score. The selected clusters represent distinct frequency, spend and tenure patterns rather than simply choosing the largest K.

### Segment profiles

|   segment | business_name              |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   order_refund_rate |
|----------:|:---------------------------|------------:|------------------:|----------------------:|-----------------------:|--------------------:|
|         0 | New / Occasional Customers |         366 |            2.2213 |              325.9481 |                60.9863 |              0.1141 |
|         1 | Frequent Loyalists         |         412 |           14.0049 |              278.5850 |               704.5728 |              0.0990 |
|         2 | High-Value Regulars        |         270 |            5.1222 |              740.0037 |               510.9926 |              0.1278 |

Business names are descriptive labels based on the profile: frequent customers, higher-spend customers, and newer/occasional customers. They are analytical summaries of this synthetic dataset, not official customer categories.

Files: `data/processed/orders_model.csv`, `data/processed/customer_segments.csv`, and `models/segmenter.pkl`.

## 2. Train/test split and class balance

An 80/20 split with `random_state=42` and stratification on `refund_requested` was used. The target rate in the complete cleaned dataset is **10.675%**.

| Split | No refund (0) | Refund (1) | Total |
|---|---:|---:|---:|
| Train | 2858 | 342 | 3200 |
| Test | 715 | 85 | 800 |

`segment` is one-hot encoded inside the modelling pipeline. Numeric columns are standardized by a `StandardScaler` fitted only on the training fold/data; categorical values use `OneHotEncoder(handle_unknown="ignore")`.

## 3. Majority baseline and logistic regression

The always-no-refund baseline test accuracy is **0.8938**. Accuracy is misleading because the no-refund class is the large majority, so predicting it for every order can look strong while detecting no refund cases. Precision, recall, F1 and ROC AUC better expose the trade-off and ranking quality for the minority class.

### Logistic regression confusion matrix (threshold 0.5)

| | Predicted no refund | Predicted refund |
|---|---:|---:|
| Actual no refund | 532 | 183 |
| Actual refund | 29 | 56 |

Logistic regression test metrics: precision **0.2343**, recall **0.6588**, F1 **0.3457**, ROC AUC **0.7928**.

## 4. Baseline models and cross-validation

All models use five-fold stratified CV on the training portion. The table reports test metrics and mean/std CV ROC AUC; CV average precision is also included because the target is imbalanced.

| model               |   precision |   recall |     f1 |   roc_auc |   average_precision |   CV AP mean |   CV ROC AUC mean |   CV ROC AUC std |
|:--------------------|------------:|---------:|-------:|----------:|--------------------:|-------------:|------------------:|-----------------:|
| Logistic Regression |      0.2343 |   0.6588 | 0.3457 |    0.7928 |              0.4606 |       0.4151 |            0.7664 |           0.0225 |
| Random Forest       |      0.7727 |   0.2000 | 0.3178 |    0.7570 |              0.4246 |       0.3793 |            0.7490 |           0.0228 |
| XGBoost             |      0.2402 |   0.5765 | 0.3391 |    0.7659 |              0.4620 |       0.3854 |            0.7619 |           0.0253 |

### Training versus cross-validation gap

| model               |   train ROC AUC |   CV ROC AUC mean |   CV ROC AUC std |   train-CV gap | interpretation   |
|:--------------------|----------------:|------------------:|-----------------:|---------------:|:-----------------|
| Logistic Regression |          0.7963 |            0.7664 |           0.0225 |         0.0299 | no large gap     |
| Random Forest       |          1.0000 |            0.7490 |           0.0228 |         0.2510 | possible overfit |
| XGBoost             |          0.8940 |            0.7619 |           0.0253 |         0.1321 | possible overfit |

A training-to-CV ROC-AUC gap above 0.05 is labelled a possible overfit signal; smaller gaps are not treated as strong evidence of overfitting. This is a diagnostic, not a guarantee of generalization.

## 5. Hyperparameter tuning

Average precision was chosen as the tuning score because it focuses on retrieval of the minority refund class and is more informative than accuracy under class imbalance. Random Forest grid search evaluates 3 × 3 = 9 combinations (with 40 trees fixed while tuning max depth and minimum leaf size); XGBoost randomized search evaluates a fixed 4 sampled combinations. Both use five-fold stratified CV on the training data.

| search                     |   evaluations | best_params                                                                                                                                |   best_CV_average_precision |
|:---------------------------|--------------:|:-------------------------------------------------------------------------------------------------------------------------------------------|----------------------------:|
| Random Forest GridSearchCV |             9 | {"model__max_depth": 14, "model__min_samples_leaf": 4}                                                                                     |                      0.3775 |
| XGBoost RandomizedSearchCV |             4 | {"model__colsample_bytree": 0.8, "model__learning_rate": 0.05, "model__max_depth": 2, "model__n_estimators": 150, "model__subsample": 0.9} |                      0.4046 |

Tuned model test metrics:

| model               |   precision |   recall |     f1 |   roc_auc |   CV AP mean |
|:--------------------|------------:|---------:|-------:|----------:|-------------:|
| Tuned Random Forest |      0.4259 |   0.2706 | 0.3309 |    0.7605 |       0.3775 |
| Tuned XGBoost       |      0.2356 |   0.6235 | 0.3419 |    0.7846 |       0.4046 |

**Champion:** Logistic Regression. It was selected by the highest training-fold cross-validated average precision (**0.4151**), not by test-set performance. The best untuned baseline is **Logistic Regression** and is saved as `model_v1.pkl`.

## 6. Cost-based decision threshold

Cost = INR 15 × false positives + INR 120 × false negatives.

|   threshold |       TN |       FP |      FN |      TP |   precision |   recall |     F1 |   cost_INR |
|------------:|---------:|---------:|--------:|--------:|------------:|---------:|-------:|-----------:|
|      0.2000 | 146.0000 | 569.0000 |  3.0000 | 82.0000 |      0.1260 |   0.9647 | 0.2228 |  8895.0000 |
|      0.3000 | 293.0000 | 422.0000 |  4.0000 | 81.0000 |      0.1610 |   0.9529 | 0.2755 |  6810.0000 |
|      0.4000 | 430.0000 | 285.0000 | 18.0000 | 67.0000 |      0.1903 |   0.7882 | 0.3066 |  6435.0000 |
|      0.5000 | 532.0000 | 183.0000 | 29.0000 | 56.0000 |      0.2343 |   0.6588 | 0.3457 |  6225.0000 |

The lowest observed test-set cost selects **RISK_THRESHOLD = 0.5**. This threshold analysis is performed on the test set because the brief explicitly requests test-set cost comparison; consequently, the selected threshold's cost is an estimate on this sample and should be validated on a separate operational validation set before deployment.

## 7. Regularization and feature interpretation

L2 logistic regression has **0** exactly-zero coefficients. L1 logistic regression (`solver="liblinear"`, `C=1.0`) has **7** exactly-zero coefficients and removes: num__delivery_distance_km, num__promised_eta_min, num__membership_level_code, num__cuisine_category_North Indian, num__payment_mode_Wallet, cat__membership_level_Basic, cat__membership_level_Gold.

Random Forest out-of-bag score: **0.9025**.

### Ten largest impurity importances and permutation importance

| feature                   |   importance | source_feature       |   permutation_roc_auc_drop |
|:--------------------------|-------------:|:---------------------|---------------------------:|
| num__delay_ratio          |       0.1305 | delay_ratio          |                     0.0432 |
| num__delay_min            |       0.1085 | delay_min            |                     0.0258 |
| num__actual_delivery_min  |       0.0898 | actual_delivery_min  |                     0.0149 |
| num__restaurant_rating    |       0.0620 | restaurant_rating    |                     0.0340 |
| num__value_per_item       |       0.0524 | value_per_item       |                     0.0051 |
| num__avg_order_value_inr  |       0.0492 | avg_order_value_inr  |                     0.0076 |
| num__order_value_inr      |       0.0489 | order_value_inr      |                     0.0052 |
| num__customer_tenure_days |       0.0484 | customer_tenure_days |                     0.0075 |
| num__delivery_distance_km |       0.0472 | delivery_distance_km |                    -0.0049 |
| num__customer_age         |       0.0449 | customer_age         |                     0.0008 |

The leading delivery-delay features are consistent with the synthetic target-generation mechanism, which increases refund probability as lateness rises. Impurity importance can favour variables with many possible split points; permutation importance shows that delivery_distance_km have no positive ROC-AUC contribution in this test sample, while customer_age has only a very small measured contribution.

## 8. Fairness check

The champion is evaluated at `RISK_THRESHOLD=0.5`. Predicted-risk share is demographic-parity style; recall and precision are group performance diagnostics (recall is the equal-opportunity component of equalized-odds-style assessment; both false-positive and true-positive rates would be needed for full equalized odds).

| city_tier   |   n_test |   positive_count |   predicted_risky_share |   recall |   precision |
|:------------|---------:|-----------------:|------------------------:|---------:|------------:|
| Metro       |      634 |               67 |                  0.2792 |   0.6567 |      0.2486 |
| Tier-2      |      166 |               18 |                  0.3735 |   0.6667 |      0.1935 |

Absolute Metro vs Tier-2 gaps: predicted-risk share **0.0943**, recall **0.0100**, precision **0.0550**. Using a 5-percentage-point gap as a review trigger, the predicted-risk-share gap and precision gap need review, while the recall gap is small in this sample. These gaps are indicative only because Tier-2 has a relatively small number of positive test examples (**18**). A concrete mitigation is to collect more representative Tier-2 examples, inspect errors by group, and test group-aware sampling or recalibration; high-risk decisions should remain subject to human review.

## 9. Model versioning

`model_v1.pkl` stores the best untuned baseline (Logistic Regression); `model_v2.pkl` stores the CV-selected champion (Logistic Regression). Both are joblib packages with the estimator, required input columns, and threshold. The fitted segment scaler and K-Means model are stored separately in `models/segmenter.pkl`.

| File | Training data | Model type | Key settings | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---:|---:|---|
| `model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression | baseline settings in `src/train.py` | 0.7928 | 0.3457 | 2026-12-14 |
| `model_v2.pkl` | `data/processed/orders_model.csv` | Logistic Regression | selected with 5-fold CV average precision | 0.7928 | 0.3457 | 2026-12-14 |

`load_model("v1")` and `load_model("v2")` load the respective artifacts. `predict_one` and `predict_batch` are implemented in `src/predict.py` for Parts B/F.
