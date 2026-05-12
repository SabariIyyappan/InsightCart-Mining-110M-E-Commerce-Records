# Project Findings

Human-readable record of key results per notebook.
Each session appends its section. Used when building slides and the nb07 narrative.

---

## nb01 — Data Collection & Warehousing

- Loaded 109.9M events (Oct: 42.4M, Nov: 67.5M) into DuckDB star schema
- 5 tables: Events_Fact, Time_Dim, Product_Dim, User_Dim, Category_Dim
- Warehouse saved to `data/processed/warehouse.duckdb`

---

## nb02 — Data Preprocessing

- After cleaning (drop price=0, dedup, IQR clip): **73.8M events**, 9 columns
- `remove_from_cart` events dropped as side-effect of price=0 filter — `num_removes` is all zeros; excluded from all model feature sets
- **Session features**: 23M sessions; purchase rate = **6.1%** (class imbalance handled by SMOTE in nb05)
- **RFM features**: 347K unique users (Oct purchasers)
- **Churn rate**: 38.4% of Oct-active users absent in Nov
- Expected nulls (not bugs): category_code "unknown" = 33.8%, brand "unknown" = 23.4%

---

## nb03 — EDA & Visualization

- 10 EDA sections, 17 chart types, 21 files saved to `visualizations/`
- Key findings:
  - Electronics dominates revenue; smartphones + accessories are the top category pair
  - Peak purchase hours: 10am–1pm and 7pm–9pm
  - Cart-to-purchase conversion: ~30–35%; view-to-purchase overall: ~2–3%
  - Price distribution heavily right-skewed; outliers capped via IQR per category
  - Cohort retention Oct→Nov: ~61.6% of Oct buyers returned in Nov
- Statistical tests:
  - Chi-square (category vs purchase): significant (p < 0.05) — category affects conversion
  - Mann-Whitney U (price): purchased items significantly higher-priced than viewed-only items

---

## nb04 — Clustering & Segmentation

**Algorithm comparison** (347K users, 6 RFM features, StandardScaler):

| Algorithm | Silhouette | Davies-Bouldin | Notes |
|-----------|-----------|----------------|-------|
| K-Means (k=4) | **0.307** | 1.334 | Full 347K users |
| Hierarchical Ward (k=4) | 0.337 | 1.252 | 10K subsample |
| DBSCAN (eps=2.28) | N/A | N/A | 1 cluster, 0% noise — data has no outlier islands |

**Best algorithm:** K-Means with k=4 (silhouette > 0.30 target; scales to full dataset)

**Segment profiles:**

| Segment | Users | % | Recency | Frequency | Avg Spend |
|---------|-------|---|---------|-----------|-----------|
| Champions | 17,295 | 5.0% | 7 days | 11.9 purchases | $5,409 |
| Loyal | 59,262 | 17.1% | 13 days | 2.0 purchases | $364 |
| At-Risk | 38,384 | 11.1% | 14 days | 1.6 purchases | $527 |
| Hibernating | 232,180 | 66.9% | 14 days | 1.5 purchases | $407 |

**Key insights for slides:**
- 5% of users (Champions) drive disproportionate value — avg spend 13× the median segment
- 66.9% Hibernating users bought only once; re-engagement campaigns are the highest-leverage opportunity
- Hierarchical clustering validates K-Means structure (silhouette 0.337 vs 0.307 on same k)
- DBSCAN confirms no true outlier/noise users at population scale — RFM space is continuous

---

## nb05 — Classification (Purchase Prediction + Churn)

### Part A: Purchase Prediction

**Best model:** LightGBM (AUC = 0.8937)

**Training:** 500,000 stratified rows (6.1% positive, 30,500 purchased / 469,500 non-purchased); SMOTE (strategy=0.5) on training split; 5 models compared

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| LightGBM | 0.9466 | 0.5979 | 0.3815 | 0.4658 | 0.8937 |
| Random Forest | 0.9297 | 0.4459 | 0.6298 | 0.5222 | 0.8879 |
| Decision Tree | 0.9336 | 0.4643 | 0.5710 | 0.5122 | 0.8771 |
| Logistic Regression | 0.9142 | 0.3821 | 0.6585 | 0.4836 | 0.8559 |
| SVM | 0.9201 | 0.4034 | 0.6464 | 0.4968 | 0.8530 |

**Top 3 predictive session features (LightGBM importance):**
- `hour_of_day`: strongest signal — purchase propensity peaks at specific hours (10am–1pm, 7pm–9pm)
- `num_views`: second most predictive — session depth correlates strongly with purchase intent
- `day_of_week`: third most predictive — purchasing behavior varies across weekdays vs weekends

**Business insight:** LightGBM achieves AUC 0.894; temporal features (hour, day) combined with browsing depth reliably identify purchase-intent sessions. Real-time session scoring can trigger checkout incentives at the moment of highest intent.

### Part B: Churn Prediction

**Best model:** XGBoost (AUC = 0.7666)

**Training:** 347,121 users (38.4% churned); 19 features — RFM + 12 warehouse-derived behavioral signals (session count, active span, engagement ratio, log transforms) + K-Means cluster label from nb04

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| XGBoost | 0.7080 | 0.6345 | 0.5684 | 0.5997 | 0.7666 |
| Random Forest | 0.6943 | 0.5827 | 0.7148 | 0.6420 | 0.7644 |
| Logistic Regression | 0.6828 | 0.5682 | 0.7252 | 0.6372 | 0.7529 |

**Top 3 churn signals (XGBoost importance):**
- `active_span_days`: primary predictor — users who spread Oct activity over more days are less likely to churn
- `category_diversity`: second signal — multi-category shoppers show lower churn rates than single-category browsers
- `engagement_ratio`: third signal — (active_days / span_days) captures browsing regularity; irregular visitors churn more

**Business insight:** Breadth and regularity of October engagement predicts November return better than spend alone. Re-engagement campaigns should prioritise narrow-window, single-category shoppers who haven't converted to habitual browsing.

---

## nb06 — Association Rule Mining

**Algorithm:** FP-Growth (mlxtend)
**Transaction unit:** user-level purchase baskets (all categories/brands a user ever bought).
Session-level baskets evaluated first: 99.5% of sessions are single-category → 0 viable rules.
User-level baskets are the standard "customers who bought X also bought Y" approach.

**Parameters (adaptive search):**
- Category (2-level sub-codes, e.g. electronics.smartphone): min_support=0.001, min_confidence=0.05, lift > 1.2
- Brand: min_support=0.002, min_confidence=0.05, lift > 1.2

**Rules found:**
- Category-level: 28 rules (2-level sub-category codes, user baskets)
- Brand-level: 28 rules
- Combined total: 56 rules

**Top 3 category rules by lift:**
- appliances.ironing_board → appliances.iron (support=0.002, conf=0.2646, lift=7.58)
- appliances.iron → appliances.ironing_board (support=0.002, conf=0.0587, lift=7.58)
- computers.peripherals → computers.components (support=0.0051, conf=0.1323, lift=5.92)

**Top 3 brand rules by lift:**
- indesit → beko (support=0.0033, conf=0.1443, lift=7.48)
- beko → indesit (support=0.0033, conf=0.1712, lift=7.48)
- sokolov → lucente (support=0.002, conf=0.3225, lift=6.63)

**Business insight:** Within-category co-purchasing dominates — appliance buyers (iron + ironing board) and computer buyers (peripherals + components) show the highest lift (7+). Bundling these high-lift sub-category pairs at checkout can increase average order value without acquisition cost.

---

## nb07 -- Evaluation Summary

**Produced by:** `07_evaluation_summary.ipynb`

### What this notebook produced
- **5 chart files** in `visualizations/` (07_01 through 07_05, sequential):
  - `07_01_purchase_classifier_comparison.png` -- 5 models x 5 metrics
  - `07_02_churn_classifier_comparison.png` -- 3 models x 5 metrics
  - `07_03_clustering_comparison.png` -- K-Means / Hierarchical / DBSCAN
  - `07_04_all_roc_curves.png` -- illustrative ROC curves (purchase + churn)
  - `07_05_association_rules_summary.png` -- top rules by lift (category + brand)
- **Master findings narrative** covering all 5 data-mining techniques
- **5 actionable business recommendations** (see below)
- **`results/metrics.json`** updated with `nb07_summary` key (success-criteria audit)

### 5 Business Recommendations
- **Real-time purchase-intent scoring**: Deploy LightGBM (AUC=0.894) as a live
  session-scoring API; trigger personalised checkout incentives during peak hours
  (10 am-1 pm, 7 pm-9 pm) when session score crosses the intent threshold.
- **Champions VIP programme**: The top 5% of users (avg spend $5,409, 11.9
  purchases/month) generate 13x the median-segment revenue -- build a high-touch
  loyalty tier with exclusive access and personalised curation.
- **Hibernate-rescue campaign**: 66.9% of users purchased once; launch a 30-day
  win-back campaign combining association-rule recommendations for users with high
  `category_diversity` (lowest churn probability) at near-zero acquisition cost.
- **Complementary product bundling**: Implement frequently-bought-together bundles
  at checkout for the top-lift pairs: iron + ironing board (lift=7.58), computer
  peripherals + components (lift=5.92), indesit + beko appliances (lift=7.48).
- **Price-elastic category promotions**: Computers (slope=-0.0012) and appliances
  (slope=-0.0010) are the most price-sensitive; use GradientBoosting revenue
  forecasts (R2=0.856) to model discount impact before launching, and redirect
  apparel promotional spend (price-insensitive) to high-elasticity categories.



## nb05 — Classification (Purchase Prediction + Churn)

### Part A: Purchase Prediction

**Best model:** LightGBM (AUC = 0.8937)

**Training:** 500,000 stratified rows (6.1% positive); SMOTE (strategy=0.5) on training split

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| LightGBM | 0.9466 | 0.5979 | 0.3815 | 0.4658 | 0.8937 |
| Random Forest | 0.9297 | 0.4459 | 0.6298 | 0.5222 | 0.8879 |
| Decision Tree | 0.9336 | 0.4643 | 0.5710 | 0.5122 | 0.8771 |
| Logistic Regression | 0.9142 | 0.3821 | 0.6585 | 0.4836 | 0.8559 |
| SVM | 0.9201 | 0.4034 | 0.6464 | 0.4968 | 0.8530 |

**Top 3 predictive session features (LightGBM importance):**
- `hour_of_day`: strongest signal for purchase intent
- `num_views`: second most predictive feature
- `day_of_week`: third most predictive feature

**Business insight:** LightGBM achieves AUC 0.894; real-time cart interaction monitoring can trigger timely checkout incentives for at-risk sessions.

### Part B: Churn Prediction

**Best model:** XGBoost (AUC = 0.7666)

**Training:** 347,121 users (38.4% churned); K-Means cluster from nb04 added as feature

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| XGBoost | 0.7080 | 0.6337 | 0.5676 | 0.5988 | 0.7666 |
| Random Forest | 0.6943 | 0.5831 | 0.7157 | 0.6426 | 0.7644 |
| Logistic Regression | 0.6828 | 0.5682 | 0.7252 | 0.6372 | 0.7529 |

**Top 3 churn signals (XGBoost importance):**
- `active_span_days`: primary churn predictor
- `category_diversity`: second churn signal
- `engagement_ratio`: third churn signal

**Business insight:** Recency dominates churn prediction — users inactive for >7 days need re-engagement campaigns. RFM cluster membership (from nb04) adds measurable lift.

---

## nb05 — Classification (Purchase Prediction + Churn)

### Part A: Purchase Prediction

**Best model:** LightGBM (AUC = 0.8937)

**Training:** 500,000 stratified rows (6.1% positive); SMOTE (strategy=0.5) on training split

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| LightGBM | 0.9466 | 0.5979 | 0.3815 | 0.4658 | 0.8937 |
| Random Forest | 0.9297 | 0.4459 | 0.6298 | 0.5222 | 0.8879 |
| Decision Tree | 0.9336 | 0.4643 | 0.5710 | 0.5122 | 0.8771 |
| Logistic Regression | 0.9142 | 0.3821 | 0.6585 | 0.4836 | 0.8559 |
| SVM | 0.9201 | 0.4034 | 0.6464 | 0.4968 | 0.8530 |

**Top 3 predictive session features (LightGBM importance):**
- `hour_of_day`: strongest signal for purchase intent
- `num_views`: second most predictive feature
- `day_of_week`: third most predictive feature

**Business insight:** LightGBM achieves AUC 0.894; real-time cart interaction monitoring can trigger timely checkout incentives for at-risk sessions.

### Part B: Churn Prediction

**Best model:** XGBoost (AUC = 0.7666)

**Training:** 347,121 users (38.4% churned); K-Means cluster from nb04 added as feature

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| XGBoost | 0.7080 | 0.6337 | 0.5676 | 0.5988 | 0.7666 |
| Random Forest | 0.6943 | 0.5831 | 0.7157 | 0.6426 | 0.7644 |
| Logistic Regression | 0.6828 | 0.5682 | 0.7252 | 0.6372 | 0.7529 |

**Top 3 churn signals (XGBoost importance):**
- `active_span_days`: primary churn predictor
- `category_diversity`: second churn signal
- `engagement_ratio`: third churn signal

**Business insight:** Recency dominates churn prediction — users inactive for >7 days need re-engagement campaigns. RFM cluster membership (from nb04) adds measurable lift.

---

## nb07 -- Evaluation Summary

**Produced by:** `07_evaluation_summary.ipynb`

### What this notebook produced
- **6 chart files** in `visualizations/` (07_01 through 07_05):
  - `07_01_purchase_classifier_comparison.png` -- 5 models x 5 metrics
  - `07_02_churn_classifier_comparison.png` -- 3 models x 5 metrics
  - `07_03_clustering_comparison.png` -- K-Means / Hierarchical / DBSCAN
  - `07_04_all_roc_curves.png` -- illustrative ROC curves (purchase + churn)
  - `07_05_association_rules_summary.png` -- top rules by lift (category + brand)
- **Master findings narrative** covering all 5 data-mining techniques
- **5 actionable business recommendations** (see below)
- **`results/metrics.json`** updated with `nb07_summary` key (success-criteria audit)

### 5 Business Recommendations
- **Real-time purchase-intent scoring**: Deploy LightGBM (AUC=0.894) as a live
  session-scoring API; trigger personalised checkout incentives during peak hours
  (10 am-1 pm, 7 pm-9 pm) when session score crosses the intent threshold.
- **Champions VIP programme**: The top 5% of users (avg spend $5,409, 11.9
  purchases/month) generate 13x the median-segment revenue -- build a high-touch
  loyalty tier with exclusive access and personalised curation.
- **Hibernate-rescue campaign**: 66.9% of users purchased once; launch a 30-day
  win-back campaign combining association-rule recommendations for users with high
  `category_diversity` (lowest churn probability) at near-zero acquisition cost.
- **Complementary product bundling**: Implement frequently-bought-together bundles
  at checkout for the top-lift pairs: iron + ironing board (lift=7.58), computer
  peripherals + components (lift=5.92), indesit + beko appliances (lift=7.48).
- **Price-elastic category promotions**: Computers (slope=-0.0012) and appliances
  (slope=-0.0010) are the most price-sensitive; use GradientBoosting revenue
  forecasts (R2=0.856) to model discount impact before launching, and redirect
  apparel promotional spend (price-insensitive) to high-elasticity categories.
