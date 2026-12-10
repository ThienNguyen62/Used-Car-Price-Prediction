"""Evaluate the selected Phase 5 pipeline on the saved Test split."""

import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.preprocess import load_saved_split, prepare_raw_labeled_split
from src.train import build_random_forest_pipeline


# Recorded Random Forest results from the Phase 5 notebook, to four decimal places.
PHASE5_CV = {
    "mae": {"mean": 79544.0603, "std": 5777.1950},
    "rmse": {"mean": 167736.4059, "std": 50864.3387},
    "r2": {"mean": 0.8989, "std": 0.0278},
}


def evaluate_holdout(project_dir: Path | str) -> tuple[dict, pd.DataFrame]:
    """Fit once on all Train rows and return aggregate metrics and Test residuals."""
    train_raw, test_raw = load_saved_split(project_dir)
    X_train, y_train = prepare_raw_labeled_split(train_raw)
    X_test, y_test = prepare_raw_labeled_split(test_raw)
    pipeline = build_random_forest_pipeline()
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predicted)),
        "rmse": float(root_mean_squared_error(y_test, predicted)),
        "r2": float(r2_score(y_test, predicted)),
    }
    errors = X_test.loc[:, ["name", "year", "km_driven", "fuel", "transmission"]].copy()
    errors.index.name = "source_row"
    errors["actual"] = y_test
    errors["predicted"] = predicted
    errors["residual"] = errors["actual"] - errors["predicted"]
    errors["absolute_error"] = errors["residual"].abs()

    model = pipeline.named_steps["model"]
    report = {
        "model": type(model).__name__,
        "model_parameters": model.get_params(deep=False),
        "scale_numeric": False,
        "scikit_learn_version": sklearn.__version__,
        "split": "data/splits/train_test_split.json",
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "price_unit": "INR",
        "test_metrics": metrics,
        "phase5_cv": {
            "source": "notebooks/04_model_experiments.ipynb",
            "folds": 5,
            "metrics": PHASE5_CV,
        },
        "test_minus_cv_mean": {
            name: value - PHASE5_CV[name]["mean"] for name, value in metrics.items()
        },
    }
    return report, errors


def save_metrics(project_dir: Path | str, report: dict) -> Path:
    path = Path(project_dir) / "reports/metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    report, _ = evaluate_holdout(project_dir)
    path = save_metrics(project_dir, report)
    print(json.dumps(report["test_metrics"], indent=2))
    print(f"Saved {path.relative_to(project_dir).as_posix()}")


if __name__ == "__main__":
    main()
