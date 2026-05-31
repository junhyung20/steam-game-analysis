from __future__ import annotations

import ast
import json
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "games.csv"

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "games_classification.csv"
DIAGNOSTIC_PATH = PROJECT_ROOT / "outputs" / "preprocessing" / "classification_diagnostics.json"

MIN_TOTAL_REVIEWS = 20
TOP_GENRE_COUNT = 15
OWNERS_THRESHOLD = 50000  # Success criteria: Games with 50,000 or more copies sold

# List of expected column names in the raw CSV for reference and validation
CORRECT_COLS = [
    "AppID", "Name", "Release date", "Estimated owners", "Peak CCU",
    "Required age", "Price", "Discount", "DLC count", "About the game",
    "Supported languages", "Full audio languages", "Reviews", "Header image",
    "Website", "Support url", "Support email", "Windows", "Mac", "Linux",
    "Metacritic score", "Metacritic url", "User score", "Positive", "Negative",
    "Score rank", "Achievements", "Recommendations", "Notes",
    "Average playtime forever", "Average playtime two weeks",
    "Median playtime forever", "Median playtime two weeks",
    "Developers", "Publishers", "Categories", "Genres", "Tags",
    "Screenshots", "Movies"
]

# engine, quotechar, and escapechar options are explicitly set to prevent CSV parsing errors caused by long text columns
def load_games(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(
        path,
        engine="python",
        quotechar='"',
        escapechar="\\",
        on_bad_lines="skip",
        header=0,           # Drop the malformed header row (39 cols) from the original CSV
        names=CORRECT_COLS, # Force correct 40 column names defined in CORRECT_COLS
    )

def parse_list_count(value: object) -> int:
    if pd.isna(value):  # Return 0 for missing values
        return 0
    text = str(value).strip()
    if not text or text == "[]":  # Return 0 for empty strings or empty lists
        return 0

    # Strip list brackets and quotes, then split by comma to count items
    clean_text = text.replace("[", "").replace("]", "").replace("'", "").replace('"', "")
    parts = [part for part in clean_text.split(",") if part.strip()]
    return len(parts)


# Creates the classification target and basic numeric/categorical features
def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["total_reviews"] = df["Positive"] + df["Negative"]

    # numeric features
    # log1p(x) = log(1 + x)
    df["price_log"] = np.log1p(pd.to_numeric(df["Price"], errors="coerce").fillna(0))
    df["dlc_count_log"] = np.log1p(
        pd.to_numeric(df["DLC count"], errors="coerce").fillna(0)
    )

    # Supported languages is a list string, so it is converted to an integer count
    df["supported_language_count"] = df["Supported languages"].apply(parse_list_count)

    # platform features
    # True/False strings are converted to 1/0 integers
    for column in ["Windows", "Mac", "Linux"]:
        df[column.lower()] = (
            df[column].astype(str).str.lower().isin(["true", "1"]).astype(int)
        )

    # time feature
    df["release_year"] = pd.to_datetime(df["Release date"], errors="coerce", format="mixed").dt.year.fillna(0)

    # Log1p transform three variables to be used for PCA input in advance
    df["positive_log"] = np.log1p(pd.to_numeric(df["Positive"], errors="coerce").fillna(0))
    df["recommendations_log"] = np.log1p(
        pd.to_numeric(df["Recommendations"], errors="coerce").fillna(0)
    )
    df["playtime_log"] = np.log1p(
        pd.to_numeric(df["Average playtime forever"], errors="coerce").fillna(0)
    )

    return df


def add_genre_features(
    df: pd.DataFrame, top_genre_count: int = TOP_GENRE_COUNT
) -> tuple[pd.DataFrame, list[str]]:

    genre_series = df["Genres"].dropna().str.split(",").explode().str.strip()
    genre_series = genre_series[genre_series != ""]
    top_genres = genre_series.value_counts().head(top_genre_count).index.tolist()

    df = df.copy()
    for genre in top_genres:
        safe_name = (
            genre.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("/", "_")
            .replace("&", "and")
        )
        column = f"genre_{safe_name}"
        df[column] = (
            df["Genres"]
            .fillna("")
            .str.split(",")
            .apply(lambda values: int(genre in [value.strip() for value in values]))
        )

    genre_columns = [
        f"genre_{genre.lower().replace(' ', '_').replace('-', '_').replace('/', '_').replace('&', 'and')}"
        for genre in top_genres
    ]
    return df, genre_columns


def add_target_and_pca_feature(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = df.copy()

    # Create target (Estimated owners >= 50,000)
    min_owners = (
        df["Estimated owners"]
        .astype(str)
        .str.split("-").str[0]
        .str.replace(",", "", regex=False)
    )
    owners_numeric = pd.to_numeric(min_owners, errors="coerce").fillna(0)
    df["success_binary"] = (owners_numeric >= OWNERS_THRESHOLD).astype(int)

    # Create PCA feature (Input: positive_log, recommendations_log, playtime_log)
    pca_input_cols = ["positive_log", "recommendations_log", "playtime_log"]

    # Drop rows where any PCA input column is NaN before fitting
    valid_mask = df[pca_input_cols].notna().all(axis=1)
    pca_data = df.loc[valid_mask, pca_input_cols].values

    scaler = StandardScaler()
    pca_data_scaled = scaler.fit_transform(pca_data)

    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(pca_data_scaled).flatten()

    # Assign PC1 scores back as a feature
    df["pca_pc1"] = np.nan
    df.loc[valid_mask, "pca_pc1"] = pc1

    pca_diagnostics = {
        "pca_input_columns": pca_input_cols,
        "explained_variance_ratio_pc1": float(pca.explained_variance_ratio_[0]),
        "pca_loadings": {
            col: float(loading)
            for col, loading in zip(pca_input_cols, pca.components_[0])
        },
    }

    return df, pca_diagnostics


def build_classification_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    df = add_base_features(raw_df)

    # Games with few reviews can have extreme ratio values of 0 or 1
    # Only games with total_reviews >= 20 are used for training
    df = df.loc[df["total_reviews"] >= MIN_TOTAL_REVIEWS].copy()
    df, genre_columns = add_genre_features(df)

    # Create target (50k copies) and PCA features
    df, pca_diagnostics = add_target_and_pca_feature(df)

    # Feature composition (including pca_pc1 feature)
    feature_columns = [
        "pca_pc1",
        "price_log",
        "supported_language_count",
        "windows",
        "mac",
        "linux",
        "dlc_count_log",
        "release_year",
        *genre_columns,
    ]

    target_column = "success_binary"

    # Keep AppID so it can be used directly in classification.py without merging by AppID
    model_df = df[["AppID"] + feature_columns + [target_column]].copy()
    before_dropna = len(model_df)

    # Drop rows with missing values introduced during feature engineering (excluding AppID)
    model_df = model_df.dropna(subset=feature_columns + [target_column])

    # Save a preprocessing summary
    diagnostics = {
        "raw_rows": int(len(raw_df)),
        "rows_with_total_reviews_ge_20": int(
            (raw_df["Positive"] + raw_df["Negative"] >= MIN_TOTAL_REVIEWS).sum()
        ),
        "rows_after_feature_dropna": int(len(model_df)),
        "dropped_after_feature_dropna": int(before_dropna - len(model_df)),
        "target": target_column,
        "min_total_reviews": MIN_TOTAL_REVIEWS,
        "feature_columns": feature_columns,
        "top_genres": [column.replace("genre_", "") for column in genre_columns],
        "target_summary": model_df[target_column].describe().to_dict(),
        "pca_diagnostics": pca_diagnostics,
    }

    return model_df, diagnostics


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DIAGNOSTIC_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_games()
    model_df, diagnostics = build_classification_dataset(raw_df)
    model_df.to_csv(OUTPUT_PATH, index=False)
    DIAGNOSTIC_PATH.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved classification dataset: {OUTPUT_PATH}")
    print(f"Shape: {model_df.shape}")
    print(f"Target: {diagnostics['target']}")
    print(f"Target distribution (Mean): {model_df[diagnostics['target']].mean():.2f}")
    print(f"Rows with total reviews >= {MIN_TOTAL_REVIEWS}: {diagnostics['rows_with_total_reviews_ge_20']}")
    print(f"PCA PC1 explained variance ratio: {diagnostics['pca_diagnostics']['explained_variance_ratio_pc1']:.4f}")
    print(f"PCA loadings: {diagnostics['pca_diagnostics']['pca_loadings']}")


if __name__ == "__main__":
    main()