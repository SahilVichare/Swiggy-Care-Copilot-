# Data Audit – Part A

## Raw orders overview

- Raw shape: **4080 rows × 21 columns**
- Fully duplicated rows: **80**

### Data types

| Column | Data type |
|---|---|
| order_id | object |
| customer_id | object |
| order_date | object |
| order_hour | int64 |
| city | object |
| city_tier | object |
| cuisine_category | object |
| membership_level | object |
| payment_mode | object |
| weather | object |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

### Missing values

| Column | Missing count |
|---|---:|
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

### Numeric descriptive statistics

|                      |   count |    mean |     std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|--------:|--------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.283 |   3.78  |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.589 |   1.584 |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.344 | 370.4   |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.132 |   2.369 |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.512 |   9.917 |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.958 |  18.84  |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.084 |   0.492 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.798 |  13.889 |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.574 | 293.422 |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.913 |   5.775 |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72  | 184.174 | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.107 |   0.309 |   0   |   0    |   0   |   0   |     1 |

## Cleaning decisions

1. **Duplicates:** removed exact duplicate rows using `drop_duplicates(keep='first')`. The generator deliberately adds 80 duplicate rows; retaining duplicates would double-count orders and bias later analysis.
2. **Order date:** parsed using the explicit format `%d-%m-%Y` so day and month are not ambiguously interpreted.
3. **Restaurant rating:** missing values were filled with the cleaned-data median (4.10). The median is robust to skew and avoids the influence of unusually low or high ratings.
4. **Customer age:** missing values were filled with the cleaned-data median (41.0 years). The median is appropriate for a numeric demographic field and is less sensitive to extremes than the mean.
5. **High-value orders:** values outside the 1.5×IQR fences are flagged in `is_high_value_order` and retained. Removing them could discard genuine expensive orders and erase potentially useful refund-risk information; the flag lets later models identify them.
6. **Order-value IQR fences:** lower = INR -33.12; upper = INR 707.88.
7. **Distance bands:** edges in km = [0, 3, 6, 9, 12, inf]; labels = ['0-3 km', '3-6 km', '6-9 km', '9-12 km', '12+ km']. The final open-ended band covers distances above 12 km.
8. **Membership encoding:** Basic=0, Silver=1, Gold=2. This preserves the actual business order of membership levels. Alphabetical encoding would assign numbers according to spelling rather than benefits or rank, potentially reversing or distorting the intended order.
9. **One-hot encoding:** city tier, cuisine category, payment mode and weather are nominal categories, so separate indicator columns avoid imposing a false numeric order.
10. **Scaling:** no scaling is performed in Part A. Model-specific scaling must be fitted on training data only to avoid allowing test-set distribution information to influence training; the assignment intentionally computes cleaning and segmentation statistics on all rows as a known simplification.

## Cleaned output validation

- Cleaned shape: **4000 rows × 22 columns**
- Missing cells after cleaning: **0**
- Duplicate order IDs after cleaning: **0**
- High-value orders flagged: **410**
- Feature table shape: **4000 rows × 40 columns**
- Missing distance bands: **0**
