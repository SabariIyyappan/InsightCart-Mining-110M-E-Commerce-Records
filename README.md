# INSIGHT CART: E-Commerce Customer Behavior Analysis

**CMPE-255 Data Mining — San José State University**

Mining 109 million e-commerce events (Oct–Nov 2019) to uncover purchase drivers, customer segments, and product associations using five data-mining techniques.

---

## Dataset

| Property | Value |
|----------|-------|
| Source | [Kaggle — eCommerce Behavior Data from Multi-Category Store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) |
| Files | `2019-Oct.csv` (~5 GB, 42.4M rows) · `2019-Nov.csv` (~9 GB, 67.5M rows) |
| Events | view · cart · remove_from_cart · purchase |
| After cleaning | 73.8M events, 9 columns |

Download the raw data:
```bash
kaggle datasets download -d mkechinov/ecommerce-behavior-data-from-multi-category-store \
  -p data/raw/ --unzip
```

---

## Techniques & Key Results

| Technique | Algorithm | Best Metric |
|-----------|-----------|-------------|
| Customer Segmentation | K-Means (k=4) on RFM features | Silhouette = 0.307 |
| Purchase Prediction | LightGBM | AUC = 0.894 |
| Churn Prediction | XGBoost | AUC = 0.767 |
| Association Rule Mining | FP-Growth (user-level baskets) | Top lift = 7.58 (iron ↔ ironing board) |
| Funnel Drop-off Analysis | Chi-square + conversion rates | view→cart ≈ 5%, cart→purchase ≈ 30–35% |

### Customer Segments (K-Means, 347K users)

| Segment | Users | % | Avg Spend |
|---------|-------|----|-----------|
| Champions | 17,295 | 5.0% | $5,409 |
| Loyal | 59,262 | 17.1% | $364 |
| At-Risk | 38,384 | 11.1% | $527 |
| Hibernating | 232,180 | 66.9% | $407 |

---

## Project Structure

```
CMPE-255-Project/
├── data/
│   ├── raw/                   # 2019-Oct.csv, 2019-Nov.csv  (not tracked in git)
│   └── processed/             # warehouse.duckdb, parquet files  (not tracked)
├── notebooks/
│   ├── 01_data_collection_warehousing.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_eda_visualization.ipynb
│   ├── 04_clustering_segmentation.ipynb
│   ├── 05_classification_purchase.ipynb
│   ├── 06_association_rules.ipynb
│   └── 07_evaluation_summary.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   └── evaluation.py
├── visualizations/            # All saved .png / .html charts (44 files)
├── results/
│   └── metrics.json           # Machine-readable results from every notebook
├── FINDINGS.md                # Human-readable findings per notebook
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the Pipeline

Run notebooks in order. Each notebook reads from the previous one's output files.

```bash
# 1. Build DuckDB star-schema warehouse from raw CSVs
jupyter nbconvert --to notebook --execute notebooks/01_data_collection_warehousing.ipynb

# 2. Clean data and engineer session / RFM features
jupyter nbconvert --to notebook --execute notebooks/02_data_preprocessing.ipynb

# 3. EDA — 10 analyses, 21 visualisations
jupyter nbconvert --to notebook --execute notebooks/03_eda_visualization.ipynb

# 4. Customer segmentation (K-Means, Hierarchical, DBSCAN)
jupyter nbconvert --to notebook --execute notebooks/04_clustering_segmentation.ipynb

# 5. Purchase + churn prediction (5 classifiers each)
jupyter nbconvert --to notebook --execute notebooks/05_classification_purchase.ipynb

# 6. Association rule mining (FP-Growth, category + brand)
jupyter nbconvert --to notebook --execute notebooks/06_association_rules.ipynb

# 7. Cross-technique evaluation summary
jupyter nbconvert --to notebook --execute notebooks/07_evaluation_summary.ipynb
```

Or open any notebook interactively with `jupyter lab`.

> **Note:** Notebooks 01 and 02 process the full 109M-row dataset and take 30–60 minutes each. Notebooks 03–07 read from pre-built parquet files and run in minutes.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data warehouse | DuckDB |
| Data processing | pandas, pyarrow |
| Machine learning | scikit-learn, XGBoost, LightGBM |
| Class imbalance | imbalanced-learn (SMOTE) |
| Association rules | mlxtend (FP-Growth) |
| Visualisation | matplotlib, seaborn, plotly, networkx |

---

## Key Business Recommendations

1. **Real-time purchase scoring** — Deploy LightGBM (AUC 0.894) as a session-scoring API; trigger checkout incentives during peak hours (10 am–1 pm, 7 pm–9 pm).
2. **Champions VIP programme** — Top 5% of users average $5,409 spend and 11.9 purchases/month; a high-touch loyalty tier pays for itself.
3. **Hibernate-rescue campaign** — 66.9% of users bought only once; win-back sequences targeting high `category_diversity` users have near-zero acquisition cost.
4. **Complementary product bundling** — Iron + ironing board (lift 7.58), computer peripherals + components (lift 5.92) — add frequently-bought-together prompts at checkout.
5. **Churn early-warning** — XGBoost flags at-risk users from `active_span_days` and `engagement_ratio`; intervene before the 30-day inactivity window closes.
