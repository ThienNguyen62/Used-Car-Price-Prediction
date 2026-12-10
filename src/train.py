"""Compare regression pipelines with grouped cross-validation on Train."""

import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocess import TARGET, build_preprocessor, load_saved_split, prepare_raw_labeled_split


def build_random_forest_pipeline() -> Pipeline:
    """Return the unfitted Random Forest configuration used for model selection."""
    return Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=False)),
        ("model", RandomForestRegressor(random_state=42)),
    ])


def load_training_data(project_dir: Path | str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Reuse the saved Train rows and rebuild the original raw-input groups."""
    project_dir = Path(project_dir)
    train, _ = load_saved_split(project_dir)
    X, y = prepare_raw_labeled_split(train)
    manifest = json.loads((project_dir / "data/splits/train_test_split.json").read_text(encoding="utf-8"))
    group_columns = manifest["group_columns"]
    if len(group_columns) != 12 or TARGET in group_columns or set(group_columns) != set(X.columns):
        raise ValueError("The split manifest must group by the 12 raw input columns.")
    groups = X.groupby(group_columns, sort=False, dropna=False).ngroup()
    return X, y, groups


def compare_models(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-fold scores and an MAE-ranked summary without fitting a final model."""
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    for fit_rows, validation_rows in folds:
        if set(groups.iloc[fit_rows]) & set(groups.iloc[validation_rows]):
            raise ValueError("A cross-validation fold shares groups across its partitions.")

    candidates = {
        "DummyRegressor": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=False)),
            ("model", DummyRegressor(strategy="median")),
        ]),
        "LinearRegression": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", LinearRegression()),
        ]),
        "RandomForestRegressor": build_random_forest_pipeline(),
    }
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    fold_results = []
    for name, pipeline in candidates.items():
        scores = cross_validate(pipeline, X, y, cv=folds, scoring=scoring, error_score="raise")
        fold_results.append(pd.DataFrame({
            "model": name,
            "fold": range(1, len(folds) + 1),
            "MAE": -scores["test_mae"],
            "RMSE": -scores["test_rmse"],
            "R2": scores["test_r2"],
        }))

    per_fold = pd.concat(fold_results, ignore_index=True)
    summary = per_fold.groupby("model", sort=False).agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
    ).sort_values("MAE_mean")
    return per_fold, summary


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    X, y, groups = load_training_data(project_dir)
    _, summary = compare_models(X, y, groups)
    print(f"{len(X):,} Train rows, {groups.nunique():,} groups")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
