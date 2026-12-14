# EDA Findings – Part A

## Five-number summaries

| Column | Minimum | Q1 | Median | Q3 | Maximum |
|---|---:|---:|---:|---:|---:|
| order_value_inr | 95.000 | 244.750 | 312.000 | 430.000 | 8874.000 |
| delivery_distance_km | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| actual_delivery_min | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 2.500 | 3.700 | 4.100 | 4.400 | 5.000 |

## Skewness

The most skewed of the four columns is **order_value_inr** (absolute sample skewness = 12.3420). Its distribution has the strongest asymmetry; extreme order values contribute to the long right tail.

## Outliers by the 1.5 × IQR rule

| Column | Lower fence | Upper fence | Outlier count |
|---|---:|---:|---:|
| order_value_inr | -33.125 | 707.875 | 421 |
| delivery_distance_km | -2.100 | 9.900 | 106 |
| actual_delivery_min | 9.000 | 89.000 | 108 |
| restaurant_rating | 2.650 | 5.450 | 13 |

## Correlation with refund_requested

| Numeric column | Pearson correlation |
|---|---:|
| actual_delivery_min | 0.33432 |
| restaurant_rating | -0.12036 |
| order_hour | 0.07692 |
| items_count | 0.05116 |
| orders_last_90d | -0.03367 |
| avg_order_value_inr | 0.03337 |
| delivery_distance_km | 0.01971 |
| promised_eta_min | 0.01701 |
| customer_tenure_days | -0.01539 |
| customer_age | -0.00618 |
| order_value_inr | 0.00041 |

## Refund rate by categorical groups

### city_tier

| Group | Orders | Refund requests | Refund rate (%) |
|---|---:|---:|---:|
| Metro | 3242 | 326 | 10.06 |
| Tier-2 | 838 | 110 | 13.13 |

### payment_mode

| Group | Orders | Refund requests | Refund rate (%) |
|---|---:|---:|---:|
| Card | 758 | 83 | 10.95 |
| Cash on Delivery | 696 | 84 | 12.07 |
| UPI | 2208 | 221 | 10.01 |
| Wallet | 418 | 48 | 11.48 |

### weather

| Group | Orders | Refund requests | Refund rate (%) |
|---|---:|---:|---:|
| Clear | 3299 | 323 | 9.79 |
| Rain | 781 | 113 | 14.47 |
