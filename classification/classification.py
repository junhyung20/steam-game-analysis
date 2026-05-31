"""
Compare Analysis of Classification Models for Predicting Steam Game Success

Target Definition:
- Estimated owners >= 50,000 → 1 (Success), 0 (Failure)
- Target (success_binary) and PCA features (pca_pc1) are already generated in preprocess.py
  and the values saved in games_classification.csv are used as is.
  (Removed redundant recalculations in classification.py)

PCA Role:
- Positive + Recommendations + Average playtime forever → Added PC1 as an input feature
- Applied PCA(n_components=1) after log1p transformation + StandardScaler (processed in preprocess.py)

Imbalance Handling:
- Decision Tree, Random Forest: Applied class_weight='balanced'
- KNN: class_weight is not supported due to algorithm characteristics → Proceeded without weights
  (KNN did not make it to the Top 5 due to poor performance caused by lack of class_weight support)

Evaluation:
- k-fold cross-validation (Applied k=5: considering computation speed and data scale)
- Accuracy, Precision, Recall, F1-Score
"""

import warnings
import joblib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)
from sklearn.model_selection import GridSearchCV, train_test_split, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# Data path
RAW_PROCESSED_PATH = "data/processed/games_classification.csv"

# Target criteria (Constant for reference: actual target uses the success_binary column of the CSV)
OWNERS_THRESHOLD = 50_000


def run_steam_classification(
    feat_path:       str  = RAW_PROCESSED_PATH,
    cv:              int  = 5,
    scaling_methods: list = ["standard", "minmax", "none"],
    output_dir:      str  = "outputs/classification"
):
    print("[Steam Games Classification]")

    # Load data
    # Load the CSV where pca_pc1 and success_binary are already generated from preprocess.py.
    df = pd.read_csv(feat_path)

    print(f"\n1. Load Data")
    print(f"   Feature file  : {feat_path}  ({len(df):,} rows)")
    print(f"   Target criteria  : Estimated owners >= {OWNERS_THRESHOLD:,} (applied in preprocess.py)")

    target_col = "success_binary"
    class_dist = df[target_col].value_counts().sort_index().to_dict()
    print(f"   Class distribution : {class_dist}  (Success rate {df[target_col].mean()*100:.1f}%)")

    # Feature selection
    base_feature_cols = [
        "pca_pc1",                  # PCA 1st principal component calculated in preprocess.py
        "price_log",
        "supported_language_count",
        "windows", "mac", "linux",
        "dlc_count_log",
        "release_year",
    ]
    genre_cols   = [c for c in df.columns if c.startswith("genre_")]
    feature_cols = base_feature_cols + genre_cols

    df_model = df[feature_cols + [target_col]].dropna().reset_index(drop=True)
    X = df_model[feature_cols]
    y = df_model[target_col]

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n2. Train/Test Split (8:2, stratify applied)")
    print(f"   Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    # Model & Parameter setup
    models = {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42, class_weight='balanced'),
            {
                # [Tuning] Limit maximum growth depth of the tree
                "max_depth": [5, 10, 15],
                # [Tuning] Minimum number of samples required to split an internal node
                "min_samples_split": [10, 20],
            }
        ),
        "KNN": (
            KNeighborsClassifier(),  # class_weight not supported → proceed without weights
            {
                # [Tuning] Number of nearest neighbors (K) to reflect in prediction
                "n_neighbors": [5, 11],
                # [Tuning] Distance-based weight allocation method
                "weights": ["uniform", "distance"],
            }
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1),
            {
                # [Tuning] Number of base estimators (individual trees) to use in the ensemble
                "n_estimators": [100, 200],
                # [Tuning] Maximum depth limit for individual base estimators
                "max_depth": [15, 20],
                # [Tuning] Minimum number of samples required for internal node splitting
                "min_samples_split": [10],
                # [Tuning] Maximum number of features to randomly subsample during node splitting
                "max_features": ["sqrt"],
            }
        ),
    }

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    print(f"\n3. Scaling & Model combination search")
    print(f"   CV Folds : {cv}")
    for model_name, (_, param_grid) in models.items():
        param_combo_count = np.prod([len(v) for v in param_grid.values()])
        print(f"   - {model_name:<15s}: Parameter combinations {param_combo_count:2d} | Total Fits {param_combo_count * cv:3d} (per scaler)")

    all_results         = []
    trained_models      = {}
    best_overall_f1     = -1
    best_overall_y_pred = None

    # Training and tuning
    for scaler_name in scaling_methods:
        if scaler_name == "standard":
            scaler = StandardScaler()
            X_tr = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
            X_te = pd.DataFrame(scaler.transform(X_test),      columns=feature_cols)
        elif scaler_name == "minmax":
            scaler = MinMaxScaler()
            X_tr = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
            X_te = pd.DataFrame(scaler.transform(X_test),      columns=feature_cols)
        else:
            X_tr = X_train.copy()
            X_te = X_test.copy()

        print(f"\n[Scaler] {scaler_name.upper()}")

        for model_name, (model, param_grid) in models.items():
            combo_name = f"{model_name} ({scaler_name})"
            print(f"    {combo_name:<25s}", end=" ", flush=True)

            grid = GridSearchCV(model, param_grid, cv=skf, scoring='f1', n_jobs=-1)
            grid.fit(X_tr, y_train)

            best_est = grid.best_estimator_
            trained_models[combo_name] = best_est

            y_pred     = best_est.predict(X_te)
            acc        = accuracy_score(y_test, y_pred)
            prec       = precision_score(y_test, y_pred, zero_division=0)
            rec        = recall_score(y_test, y_pred, zero_division=0)
            current_f1 = f1_score(y_test, y_pred, zero_division=0)

            print(f" → F1: {current_f1:.4f} | Acc: {acc:.4f} | Best Params: {grid.best_params_}")

            all_results.append({
                "Combination": combo_name,
                "Model":       model_name,
                "Scaler":      scaler_name,
                "Best_Params": str(grid.best_params_),
                "Accuracy":    acc,
                "Precision":   prec,
                "Recall":      rec,
                "F1_Score":    current_f1,
            })

            if current_f1 > best_overall_f1:
                best_overall_f1     = current_f1
                best_overall_y_pred = y_pred

    # Save results and visualization
    results_df = (
        pd.DataFrame(all_results)
        .sort_values("F1_Score", ascending=False)
        .reset_index(drop=True)
    )
    top5       = results_df.head(5)
    best_combo = top5.iloc[0]["Combination"]
    best_model = trained_models[best_combo]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "classification_model_results.csv", index=False)
    joblib.dump(best_model, out_dir / "best_classification_model.pkl")

    # Visualization: Top 5 F1 Score
    plt.figure(figsize=(12, 6))
    sns.barplot(data=top5, x="F1_Score", y="Combination", palette="viridis")
    plt.title("Top 5 Classification Combinations (F1-Score)")
    plt.xlim(0, 1.0)
    for i, val in enumerate(top5["F1_Score"]):
        plt.text(val + 0.005, i, f"{val:.4f}", va='center', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_dir / "top5_performance.png")
    plt.close()

    # Visualization: Feature Importance (if provided by the best model)
    if hasattr(best_model, 'feature_importances_'):
        imp_df = (
            pd.DataFrame({"Feature": feature_cols,
                          "Importance": best_model.feature_importances_})
            .sort_values("Importance", ascending=False)
            .head(15)
        )
        plt.figure(figsize=(12, 7))
        sns.barplot(data=imp_df, x="Importance", y="Feature", palette="magma")
        plt.title(f"Best Model ({best_combo}) - Top 15 Feature Importance")
        plt.tight_layout()
        plt.savefig(out_dir / "feature_importance.png")
        plt.close()
        print(f"\nFeature Importance graph for the best model ({best_combo}) has been saved.")
    else:
        print(f"\nThe best model ({best_combo}) does not provide Feature Importance, skipping graph generation.")

    print(f"\n4. All results successfully saved in '{out_dir}'")

    # Print detailed classification report of the best model
    print("<Best Model Classification Report>")
    print(f"Model: {best_combo}\n")
    print(classification_report(y_test, best_overall_y_pred))

    # Print final Top 5 combination results
    print("<Top 5 Classification Combinations>")
    print(top5[["Combination", "F1_Score", "Accuracy", "Precision", "Recall"]]
          .round(4).to_string(index=False))

    return top5, best_model


if __name__ == "__main__":
    top5, best_model = run_steam_classification()