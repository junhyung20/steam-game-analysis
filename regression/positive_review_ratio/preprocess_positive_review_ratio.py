"""Build the regression dataset for positive review ratio prediction.

- target: Positive / (Positive + Negative)
- rows: games with total_reviews >= 20 for stable ratio values
- features: price, genre, supported language count, platform flags, DLC count, release year
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "games.csv"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "positive_review_ratio_regression_dataset.csv"
)
DIAGNOSTIC_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "preprocessing"
    / "positive_review_ratio_regression_diagnostics.json"
)

MIN_TOTAL_REVIEWS = 20
TOP_GENRE_COUNT = 15


def load_games(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load raw Steam CSV file.

    Python engine and explicit quotechar/escapechar prevent parsing errors
    caused by long text columns (e.g. 'About the game').
    """
    return pd.read_csv(
        path,
        engine="python",
        quotechar='"',
        escapechar="\\",
        on_bad_lines="skip",
    )


def parse_list_count(value: object) -> int:
    """Count items in a list-formatted string (e.g. "['English', 'Korean']" → 2).

    Empty lists and NaN return 0.
    Falls back to comma-split counting if literal_eval fails.
    """
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text or text == "[]":
        return 0
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return len([part for part in text.split(",") if part.strip()])
    if isinstance(parsed, list):
        return len(parsed)
    return 0


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create regression target and base numeric/categorical features."""
    df = df.copy()

    # positive_review_ratio: proportion of positive reviews (0~1)
    # Undefined when total_reviews == 0 → assign NaN
    df["total_reviews"] = df["Positive"] + df["Negative"]
    df["positive_review_ratio"] = np.where(
        df["total_reviews"] > 0,
        df["Positive"] / df["total_reviews"],
        np.nan,
    )

    # log1p to compress right-skewed distributions; safe for zero values
    df["price_log"] = np.log1p(pd.to_numeric(df["Price"], errors="coerce").fillna(0))
    df["dlc_count_log"] = np.log1p(
        pd.to_numeric(df["DLC count"], errors="coerce").fillna(0)
    )

    df["supported_language_count"] = df["Supported languages"].apply(parse_list_count)

    # 'True'/'False' strings → 1/0 integers
    for column in ["Windows", "Mac", "Linux"]:
        df[column.lower()] = (
            df[column].astype(str).str.lower().isin(["true", "1"]).astype(int)
        )

    df["release_year"] = pd.to_datetime(df["Release date"], errors="coerce").dt.year
    return df


def add_genre_features(
    df: pd.DataFrame, top_genre_count: int = TOP_GENRE_COUNT
) -> tuple[pd.DataFrame, list[str]]:
    """Multi-hot encode top N genres by frequency.

    Genres column stores multiple genres per game as a comma-separated string,
    so multi-hot encoding is used instead of label encoding.
    Restricting to top N avoids excessive sparse feature columns.
    """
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


def build_regression_dataset(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    df = add_base_features(raw_df)

    # Games with very few reviews produce extreme ratio values (0.0 or 1.0)
    # e.g. a game with 1 positive review has ratio = 1.0
    # Keep only games with total_reviews >= 20 for stable training signal
    df = df.loc[df["total_reviews"] >= MIN_TOTAL_REVIEWS].copy()
    df, genre_columns = add_genre_features(df)

    # Exclude Positive, Negative, Recommendations: directly used to compute the target → leakage
    # Exclude Estimated owners: classification success metric, not relevant here
    feature_columns = [
        "price_log",
        "supported_language_count",
        "windows",
        "mac",
        "linux",
        "dlc_count_log",
        "release_year",
        *genre_columns,
    ]
    target_column = "positive_review_ratio"

    model_df = df[feature_columns + [target_column]].copy()
    before_dropna = len(model_df)
    # Drop rows with NaN introduced during feature engineering (e.g. missing release_year)
    model_df = model_df.dropna(subset=feature_columns + [target_column])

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
    }

    return model_df, diagnostics


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DIAGNOSTIC_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_df = load_games()
    model_df, diagnostics = build_regression_dataset(raw_df)
    model_df.to_csv(OUTPUT_PATH, index=False)
    DIAGNOSTIC_PATH.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved regression dataset: {OUTPUT_PATH}")
    print(f"Shape: {model_df.shape}")
    print(f"Saved diagnostics: {DIAGNOSTIC_PATH}")
    print(f"Target: {diagnostics['target']}")
    print(
        f"Rows with total reviews >= {MIN_TOTAL_REVIEWS}: {diagnostics['rows_with_total_reviews_ge_20']}"
    )


if __name__ == "__main__":
    main()
