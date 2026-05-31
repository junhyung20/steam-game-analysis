"""
steam_analyzer.py

Preprocessing → model training → evaluation → Top N ranking in one function.
Dataset: Steam Games Dataset (Kaggle · FronkonGames · CC BY 4.0)

Usage:
    from steam_analyzer import analyze_steam_games
    top5 = analyze_steam_games("games.csv", task="classification")
    top5 = analyze_steam_games("games.csv", task="regression", target="peak_ccu")
    top5 = analyze_steam_games("games.csv", task="regression", target="positive_review_ratio")
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

# Original CSV header has 39 cols due to 'Discount'/'DLC count' being merged — force correct names
_CORRECT_COLS = [
    "AppID", "Name", "Release date", "Estimated owners", "Peak CCU",
    "Required age", "Price", "Discount", "DLC count", "About the game",
    "Supported languages", "Full audio languages", "Reviews", "Header image",
    "Website", "Support url", "Support email", "Windows", "Mac", "Linux",
    "Metacritic score", "Metacritic url", "User score", "Positive", "Negative",
    "Score rank", "Achievements", "Recommendations", "Notes",
    "Average playtime forever", "Average playtime two weeks",
    "Median playtime forever", "Median playtime two weeks",
    "Developers", "Publishers", "Categories", "Genres", "Tags",
    "Screenshots", "Movies",
]


def analyze_steam_games(
    data_path: str,
    task: str = "classification",
    target: str = "peak_ccu",
    scaling_methods: list[str] | None = None,
    cv: int = 5,
    top_n: int = 5,
    output_dir: str = "outputs",
    random_state: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run the full Steam Games analysis pipeline and return the top-N model combinations.

    Parameters
    ----------
    data_path : str
        Path to the raw games.csv (Kaggle download, 40 columns).

    task : {'classification', 'regression'}, default='classification'
        'classification' predicts binary success (Estimated owners >= 50,000).
        'regression' predicts a continuous target (see target parameter).

    target : {'peak_ccu', 'positive_review_ratio'}, default='peak_ccu'
        Regression target. Ignored when task='classification'.

    scaling_methods : list of {'standard', 'minmax', 'none'} or None, default=None
        Scaling strategies to compare. None uses all three.

    cv : int, default=5
        K-fold count for GridSearchCV. Classification uses StratifiedKFold.

    top_n : int, default=5
        Number of top combinations to return.

    output_dir : str, default='outputs'
        Directory for result CSV and plots.

    random_state : int, default=42
        Random seed for reproducibility.

    verbose : bool, default=True
        Print progress to stdout.

    Returns
    -------
    pd.DataFrame
        Top top_n combinations sorted by F1 (classification) or R2 (regression).

    Examples
    --------
    >>> from steam_analyzer import analyze_steam_games
    >>> top5 = analyze_steam_games("games.csv", task="classification")
    >>> top5 = analyze_steam_games("games.csv", task="regression", target="peak_ccu")
    """
    if task not in ("classification", "regression"):
        raise ValueError(f"task must be 'classification' or 'regression', got '{task}'")
    if task == "regression" and target not in ("peak_ccu", "positive_review_ratio"):
        raise ValueError(f"target must be 'peak_ccu' or 'positive_review_ratio', got '{target}'")
    if not Path(data_path).exists():
        raise FileNotFoundError(f"File not found: {data_path}")
    if scaling_methods is None:
        scaling_methods = ["standard", "minmax", "none"]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        if verbose: print(msg)

    log("\n[Step 1] Loading CSV...")
    raw_df = _load_games(data_path)
    log(f"         {len(raw_df):,} rows x {len(raw_df.columns)} cols")

    log("\n[Step 2] Preprocessing...")
    if task == "classification":
        model_df, feature_cols, target_col = _preprocess_classification(raw_df)
    else:
        model_df, feature_cols, target_col = _preprocess_regression(raw_df, target)
    log(f"         {len(model_df):,} rows | target: {target_col} | features: {len(feature_cols)}")

    log("\n[Step 3] Train/Test split (80:20)...")
    X, y = model_df[feature_cols], model_df[target_col]
    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=stratify
    )
    log(f"         Train: {len(X_train):,} | Test: {len(X_test):,}")

    if task == "classification":
        models = _get_classification_models(random_state)
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        scoring = "f1"
    else:
        models = _get_regression_models(random_state)
        cv_splitter = cv
        scoring = "r2"

    log(f"\n[Step 4] Grid search (cv={cv}, scoring='{scoring}', scalers={scaling_methods})")

    all_results = []
    for scaler_name in scaling_methods:
        X_tr, X_te = _apply_scaler(_make_scaler(scaler_name), X_train, X_test, feature_cols)
        for model_name, (model, param_grid) in models.items():
            combo = f"{model_name} ({scaler_name})"
            log(f"    {combo:<35s}", )

            grid = GridSearchCV(model, param_grid, cv=cv_splitter, scoring=scoring, n_jobs=-1)
            grid.fit(X_tr, y_train)
            y_pred = grid.best_estimator_.predict(X_te)

            row = {"Combination": combo, "Model": model_name,
                   "Scaler": scaler_name, "Best_Params": str(grid.best_params_)}

            if task == "classification":
                row.update({
                    "Accuracy":  accuracy_score(y_test, y_pred),
                    "Precision": precision_score(y_test, y_pred, zero_division=0),
                    "Recall":    recall_score(y_test, y_pred, zero_division=0),
                    "F1_Score":  f1_score(y_test, y_pred, zero_division=0),
                })
                log(f" → F1={row['F1_Score']:.4f} | Acc={row['Accuracy']:.4f}")
            else:
                row.update({
                    "MAE":  mean_absolute_error(y_test, y_pred),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                    "R2":   r2_score(y_test, y_pred),
                })
                log(f" → R2={row['R2']:.4f} | MAE={row['MAE']:.4f}")

            all_results.append(row)

    sort_col = "F1_Score" if task == "classification" else "R2"
    results_df = pd.DataFrame(all_results).sort_values(sort_col, ascending=False).reset_index(drop=True)
    top_df = results_df.head(top_n)

    csv_name = f"regression_{target}_results.csv" if task == "regression" else "classification_results.csv"
    results_df.to_csv(out_dir / csv_name, index=False)
    _plot_top_n(top_df, sort_col, task, out_dir)

    display_cols = (["Combination", "F1_Score", "Accuracy", "Precision", "Recall"]
                    if task == "classification" else ["Combination", "R2", "MAE", "RMSE"])
    log(f"\n[Result] Top {top_n} ({sort_col}):\n" + top_df[display_cols].round(4).to_string(index=False))
    log(f"\nSaved: {out_dir / csv_name}")

    return top_df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_games(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path, engine="python", quotechar='"', escapechar="\\",
        on_bad_lines="skip", header=0, names=_CORRECT_COLS,
    )


def _parse_list_count(value) -> int:
    # 'Supported languages' is stored as a string like "['English', 'French']"
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text or text == "[]":
        return 0
    clean = text.replace("[","").replace("]","").replace("'","").replace('"',"")
    return len([p for p in clean.split(",") if p.strip()])


def _add_shared_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_reviews"] = (pd.to_numeric(df["Positive"], errors="coerce").fillna(0)
                           + pd.to_numeric(df["Negative"], errors="coerce").fillna(0))
    # log1p to reduce skew; safe for zero values
    df["price_log"]     = np.log1p(pd.to_numeric(df["Price"],     errors="coerce").fillna(0))
    df["dlc_count_log"] = np.log1p(pd.to_numeric(df["DLC count"], errors="coerce").fillna(0))
    df["supported_language_count"] = df["Supported languages"].apply(_parse_list_count)
    for col in ["Windows", "Mac", "Linux"]:
        df[col.lower()] = df[col].astype(str).str.lower().isin(["true", "1"]).astype(int)
    df["release_year"] = pd.to_datetime(df["Release date"], errors="coerce", format="mixed").dt.year.fillna(0)
    return df


def _add_genre_features(df: pd.DataFrame, top_n: int = 15) -> tuple[pd.DataFrame, list[str]]:
    # Multi-hot encode top N genres; full one-hot creates too many sparse columns
    genre_series = df["Genres"].dropna().str.split(",").explode().str.strip()
    top_genres = genre_series[genre_series != ""].value_counts().head(top_n).index.tolist()
    df = df.copy()
    genre_cols = []
    for genre in top_genres:
        safe = genre.lower().replace(" ","_").replace("-","_").replace("/","_").replace("&","and")
        col = f"genre_{safe}"
        df[col] = df["Genres"].fillna("").str.split(",").apply(
            lambda vals: int(genre in [v.strip() for v in vals])
        )
        genre_cols.append(col)
    return df, genre_cols


def _preprocess_classification(raw_df, min_reviews=20, owners_threshold=50_000):
    df = _add_shared_features(raw_df)
    df = df.loc[df["total_reviews"] >= min_reviews].copy()
    df, genre_cols = _add_genre_features(df)

    # Extract lower bound from range string e.g. '20,000 - 50,000' → 20000
    min_owners = df["Estimated owners"].astype(str).str.split("-").str[0].str.replace(",","",regex=False)
    df["success_binary"] = (pd.to_numeric(min_owners, errors="coerce").fillna(0) >= owners_threshold).astype(int)

    # Positive/Recommendations/Playtime are highly correlated (r=0.74–0.90) → compress into one PCA component
    df["positive_log"]        = np.log1p(pd.to_numeric(df["Positive"],                errors="coerce").fillna(0))
    df["recommendations_log"] = np.log1p(pd.to_numeric(df["Recommendations"],         errors="coerce").fillna(0))
    df["playtime_log"]        = np.log1p(pd.to_numeric(df["Average playtime forever"], errors="coerce").fillna(0))

    pca_cols = ["positive_log", "recommendations_log", "playtime_log"]
    valid_mask = df[pca_cols].notna().all(axis=1)
    pc1 = PCA(n_components=1).fit_transform(
        StandardScaler().fit_transform(df.loc[valid_mask, pca_cols])
    ).flatten()
    df["pca_pc1"] = np.nan
    df.loc[valid_mask, "pca_pc1"] = pc1

    feature_cols = ["pca_pc1", "price_log", "supported_language_count",
                    "windows", "mac", "linux", "dlc_count_log", "release_year"] + genre_cols
    target_col = "success_binary"
    model_df = df[feature_cols + [target_col]].dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    return model_df, feature_cols, target_col


def _preprocess_regression(raw_df, target, min_reviews=20):
    df = _add_shared_features(raw_df)

    if target == "positive_review_ratio":
        df["positive_review_ratio"] = np.where(
            df["total_reviews"] > 0,
            pd.to_numeric(df["Positive"], errors="coerce").fillna(0) / df["total_reviews"],
            np.nan,
        )
        target_col = "positive_review_ratio"
    else:
        df["peak_ccu_log"] = np.log1p(pd.to_numeric(df["Peak CCU"], errors="coerce").fillna(0))
        target_col = "peak_ccu_log"

    df = df.loc[df["total_reviews"] >= min_reviews].copy()
    df, genre_cols = _add_genre_features(df)

    # pca_pc1 excluded — Positive directly determines the targets (leakage risk)
    feature_cols = ["price_log", "supported_language_count",
                    "windows", "mac", "linux", "dlc_count_log", "release_year"] + genre_cols
    model_df = df[feature_cols + [target_col]].dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    return model_df, feature_cols, target_col


def _make_scaler(name: str):
    if name == "standard": return StandardScaler()
    if name == "minmax":   return MinMaxScaler()
    return None


def _apply_scaler(scaler, X_train, X_test, feature_cols):
    if scaler is None:
        return X_train.copy(), X_test.copy()
    # Fit on train only to prevent leakage
    X_tr = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_te = pd.DataFrame(scaler.transform(X_test),      columns=feature_cols)
    return X_tr, X_te


def _get_classification_models(random_state):
    return {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
            {"max_depth": [5, 10, 15], "min_samples_split": [10, 20]},
        ),
        "KNN": (
            KNeighborsClassifier(),  # class_weight not supported
            {"n_neighbors": [5, 11], "weights": ["uniform", "distance"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [15, 20],
             "min_samples_split": [10], "max_features": ["sqrt"]},
        ),
    }


def _get_regression_models(random_state):
    return {
        "Linear Regression": (
            LinearRegression(), {},
        ),
        "Decision Tree Regression": (
            DecisionTreeRegressor(random_state=random_state),
            {"max_depth": [5, 8, 12], "min_samples_leaf": [10, 30]},
        ),
        "Random Forest Regression": (
            RandomForestRegressor(random_state=random_state, n_jobs=-1),
            {"n_estimators": [100], "max_depth": [8, 12], "min_samples_leaf": [10]},
        ),
    }


def _plot_top_n(top_df, metric_col, task, out_dir):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(top_df["Combination"][::-1], top_df[metric_col][::-1], color="#4C72B0")
    ax.set_xlabel(metric_col)
    ax.set_title(f"Top {len(top_df)} Combinations — {task.capitalize()} ({metric_col})")
    for i, val in enumerate(top_df[metric_col][::-1]):
        ax.text(val + 0.002, i, f"{val:.4f}", va="center", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_dir / f"{task}_top{len(top_df)}_{metric_col}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# python steam_analyzer.py games.csv classification
# python steam_analyzer.py games.csv regression peak_ccu
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    data = sys.argv[1] if len(sys.argv) > 1 else "games.csv"
    task = sys.argv[2] if len(sys.argv) > 2 else "classification"
    tgt  = sys.argv[3] if len(sys.argv) > 3 else "peak_ccu"
    analyze_steam_games(data, task=task, target=tgt)
