"""Load the persisted car-price pipeline and predict in INR."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models/model.joblib"


def load_model(path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the project's trusted Joblib artifact."""
    return joblib.load(path)


def predict_prices(rows: pd.DataFrame, pipeline: Pipeline) -> pd.Series:
    """Predict one price per raw input row, preserving its index."""
    return pd.Series(pipeline.predict(rows), index=rows.index, name="predicted_price_inr")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict used car prices in INR.")
    parser.add_argument("input", help="JSON file with one object or a list of objects, or - for stdin.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    try:
        text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8-sig")
        records = json.loads(text)
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list) or not records or not all(isinstance(row, dict) for row in records):
            raise ValueError("Input must contain a JSON object or a non-empty list of objects.")
        prices = predict_prices(pd.DataFrame.from_records(records), load_model(args.model))
        output = json.dumps({"predicted_price_inr": prices.tolist()}, allow_nan=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
