"""Compare regression models for positive review ratio prediction.

Compares three models on positive_review_ratio as the target:
- Linear Regression
- Decision Tree Regression
- Random Forest Regression
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parents[2] / "outputs" / "mpl_cache"),
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "positive_review_ratio_regression_dataset.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "regression_positive_review_ratio_comparison"
TARGET_COLUMN = "positive_review_ratio"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data() -> pd.DataFrame:
    """Load preprocessed positive review ratio regression dataset."""
    return pd.read_csv(DATA_PATH)


def evaluate_model(
    model_name: str,
    model: object,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, float | str], np.ndarray]:
    """Train model and compute MAE, RMSE, R2."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "model": model_name,
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "R2": r2_score(y_test, y_pred),
    }
    return metrics, y_pred


def save_prediction_plot(
    y_test: pd.Series,
    prediction_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save actual vs predicted scatter plots for all three models."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True, sharey=True)

    for ax, column in zip(axes, prediction_df.columns):
        ax.scatter(y_test, prediction_df[column], alpha=0.22, s=10, color="#2f6f9f")
        ax.plot([0, 1], [0, 1], color="#c03a2b", linewidth=1.8, linestyle="--")
        ax.set_title(column)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Predicted positive_review_ratio")
    for ax in axes:
        ax.set_xlabel("Actual positive_review_ratio")

    fig.suptitle("Actual vs Predicted: Positive Review Ratio", y=1.03)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )

    metrics_rows = []
    predictions = pd.DataFrame({"actual": y_test.to_numpy()})

    # Linear Regression is sensitive to feature scale → fit StandardScaler on train only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    linear_model = LinearRegression()
    linear_metrics, linear_pred = evaluate_model(
        "Linear Regression", linear_model,
        X_train_scaled, X_test_scaled, y_train, y_test,
    )
    metrics_rows.append(linear_metrics)
    predictions["Linear Regression"] = linear_pred

    # max_depth and min_samples_leaf limit overfitting
    tree_model = DecisionTreeRegressor(
        max_depth=8, min_samples_leaf=30, random_state=RANDOM_STATE,
    )
    tree_metrics, tree_pred = evaluate_model(
        "Decision Tree Regression", tree_model,
        X_train, X_test, y_train, y_test,
    )
    metrics_rows.append(tree_metrics)
    predictions["Decision Tree Regression"] = tree_pred

    # Ensemble of decision trees; reduces variance compared to a single tree
    forest_model = RandomForestRegressor(
        n_estimators=100, max_depth=12, min_samples_leaf=10,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    forest_metrics, forest_pred = evaluate_model(
        "Random Forest Regression", forest_model,
        X_train, X_test, y_train, y_test,
    )
    metrics_rows.append(forest_metrics)
    predictions["Random Forest Regression"] = forest_pred

    metrics_df = pd.DataFrame(metrics_rows).sort_values("R2", ascending=False)
    metrics_df.to_csv(
        OUTPUT_DIR / "positive_review_ratio_regression_model_metrics.csv", index=False,
    )
    predictions.to_csv(
        OUTPUT_DIR / "positive_review_ratio_regression_model_predictions.csv", index=False,
    )

    save_prediction_plot(
        y_test,
        predictions.drop(columns=["actual"]),
        OUTPUT_DIR / "actual_vs_predicted_positive_ratio_models.png",
    )

    print("Positive review ratio model comparison complete.")
    print(f"Input data: {DATA_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
