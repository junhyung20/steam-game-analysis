# Steam Games Dataset Analysis

End-to-end data science pipeline on the Steam Games Dataset — EDA, preprocessing, classification, and regression.

**Dataset**: [Steam Games Dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) (Kaggle · FronkonGames · CC BY 4.0)

---

## Project Overview

| Task | Target | Best Model | Score |
|------|--------|------------|-------|
| Classification | Estimated owners ≥ 50,000 (binary) | Random Forest + StandardScaler | F1: 0.7856 |
| Regression (primary) | log1p(Peak CCU) | Random Forest | R²: 0.3344 |
| Regression (supplementary) | Positive review ratio | Random Forest | R²: 0.1872 |

---

## Repository Structure

```
steam-game-analysis/
├── steam_analyzer.py               # Open-source pipeline function (see below)
├── steam_EDA.ipynb                 # Exploratory data analysis
├── preprocess/
│   ├── preprocess_classification.py
│   └── preprocess_regression.py
├── classification/
│   ├── preprocess_classification.py
│   └── classification.py
├── regression/
│   ├── peak_ccu/
│   │   ├── preprocess_regression_peak_ccu.py
│   │   └── compare_peak_ccu_regression_models.py
│   └── positive_review_ratio/
│       ├── preprocess_regression_positive_review_ratio.py
│       └── compare_positive_review_ratio_regression_models.py
└── docs/
    └── Steam_Games_Report.pdf
```

---

## Open Source Function — `steam_analyzer.py`

A single top-level function that runs the full pipeline (preprocessing → training → evaluation → Top N ranking) on the raw CSV, written in the style of scikit-learn/pandas APIs.

### Quick Start

```python
from steam_analyzer import analyze_steam_games

# Classification
top5 = analyze_steam_games("games.csv", task="classification")

# Regression — Peak CCU (primary)
top5 = analyze_steam_games("games.csv", task="regression", target="peak_ccu")

# Regression — Positive review ratio (supplementary)
top5 = analyze_steam_games("games.csv", task="regression", target="positive_review_ratio")
```

### Function Signature

```python
analyze_steam_games(
    data_path,                              # str — path to raw games.csv
    task="classification",                  # 'classification' | 'regression'
    target="peak_ccu",                      # 'peak_ccu' | 'positive_review_ratio'
    scaling_methods=["standard","minmax","none"],
    cv=5,                                   # k-fold count
    top_n=5,                                # number of top combinations to return
    output_dir="outputs",
    random_state=42,
    verbose=True,
) -> pd.DataFrame
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_path` | str | — | Path to raw `games.csv` |
| `task` | str | `'classification'` | `'classification'` or `'regression'` |
| `target` | str | `'peak_ccu'` | Regression target. Ignored for classification. |
| `scaling_methods` | list | `['standard','minmax','none']` | Scaling strategies to compare |
| `cv` | int | `5` | k-fold count for GridSearchCV |
| `top_n` | int | `5` | Number of top combinations returned |
| `output_dir` | str | `'outputs'` | Directory for CSV and plot outputs |
| `random_state` | int | `42` | Random seed for reproducibility |
| `verbose` | bool | `True` | Print progress to stdout |

### Returns

`pd.DataFrame` — top `top_n` model–scaler combinations sorted by primary metric.

**Classification columns**: `Combination`, `Model`, `Scaler`, `Best_Params`, `Accuracy`, `Precision`, `Recall`, `F1_Score`

**Regression columns**: `Combination`, `Model`, `Scaler`, `Best_Params`, `MAE`, `RMSE`, `R2`

### Pipeline Steps

1. **Preprocessing**
   - Fixes malformed CSV header (39→40 columns)
   - `log1p` transform on Price, DLC count, Positive, Recommendations, Playtime
   - Platform flags (`Windows`/`Mac`/`Linux`) → 0/1
   - Supported languages → integer count
   - Genre multi-hot encoding (top 15)
   - **Classification only**: PCA(n=1) on [Positive, Recommendations, Playtime] → `pca_pc1` (explains 82.2% variance; used to handle r=0.74–0.90 multicollinearity)
   - **Regression**: `pca_pc1` excluded to prevent target leakage

2. **Training**: GridSearchCV over 3 models × 3 scalers × hyperparameter grids
   - Classification: Decision Tree, KNN, Random Forest (`class_weight='balanced'`)
   - Regression: Linear Regression, Decision Tree, Random Forest

3. **Evaluation**
   - Classification: F1, Accuracy, Precision, Recall (StratifiedKFold)
   - Regression: MAE, RMSE, R²

4. **Output**: ranked DataFrame + results CSV + bar chart PNG

---

## Requirements

```
python >= 3.10
numpy
pandas
scikit-learn
matplotlib
```

```bash
pip install numpy pandas scikit-learn matplotlib
```

---

## How to Run Individual Scripts

```bash
# EDA
jupyter notebook steam_EDA.ipynb

# Preprocessing
python preprocess/preprocess_classification.py
python preprocess/preprocess_regression.py

# Classification
python classification/preprocess_classification.py
python classification/classification.py

# Regression
python regression/peak_ccu/preprocess_regression_peak_ccu.py
python regression/peak_ccu/compare_peak_ccu_regression_models.py

python regression/positive_review_ratio/preprocess_regression_positive_review_ratio.py
python regression/positive_review_ratio/compare_positive_review_ratio_regression_models.py
```

Each script expects `data/raw/games.csv` relative to its location and writes outputs to `data/processed/` and `outputs/`.

---

## References

- Dataset: FronkonGames. *Steam Games Dataset*. Kaggle, 2023. CC BY 4.0
- scikit-learn: Pedregosa et al. JMLR 12, 2825–2830, 2011
- pandas: McKinney. Proc. SciPy 2010
