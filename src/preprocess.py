"""Prepare raw car records and build a reusable preprocessing pipeline."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


TARGET = "selling_price"
_PASSTHROUGH = ["year", "km_driven", "fuel", "seller_type", "transmission", "owner", "seats"]
_RAW_INPUTS = [*_PASSTHROUGH, "name", "mileage", "engine", "max_power"]
_NUMBER = r"[+]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_MULTIWORD_BRANDS = {"land rover": "Land Rover", "ashok leyland": "Ashok Leyland"}
_NUMERIC_FEATURES = ["year", "km_driven", "seats", "mileage_value", "engine", "max_power"]
_CATEGORICAL_FEATURES = ["fuel", "seller_type", "transmission", "owner", "brand", "mileage_unit"]


def load_saved_split(
    project_dir: Path | str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the raw Train and Test frames in the order stored in the manifest."""
    project_dir = Path(project_dir)
    raw = (project_dir / "data/raw/cars.csv").read_bytes()
    manifest = json.loads((project_dir / "data/splits/train_test_split.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The source CSV does not match the saved split.")

    data = pd.read_csv(BytesIO(raw))
    train_indices = manifest["train_indices"]
    test_indices = manifest["test_indices"]
    indices = train_indices + test_indices
    if (
        not train_indices
        or not test_indices
        or any(type(index) is not int for index in indices)
        or sorted(indices) != list(range(len(data)))
    ):
        raise ValueError("The saved indices must assign each CSV row to exactly one split.")
    return data.iloc[train_indices].copy(), data.iloc[test_indices].copy()


def _positive_measurement(values: pd.Series, unit: str) -> pd.Series:
    text = values.astype("string").str.strip().str.lower()
    magnitude = text.str.extract(rf"^({_NUMBER})\s*{unit}$", expand=False)
    numeric = pd.to_numeric(magnitude, errors="coerce").astype("Float64")
    return numeric.where(numeric.gt(0))


def transform_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert raw inputs to features without fitting, dropping rows, or needing labels."""
    missing_columns = [column for column in _RAW_INPUTS if column not in frame]
    if missing_columns:
        raise ValueError(f"Missing input columns: {', '.join(missing_columns)}")

    features = frame.loc[:, _PASSTHROUGH].copy()
    name = frame["name"].astype("string").str.strip()
    brand = name.str.extract(r"^(\S+)", expand=False)
    prefix = name.str.extract(r"^(\S+\s+\S+)", expand=False)
    canonical = prefix.str.replace(r"\s+", " ", regex=True).str.lower().map(_MULTIWORD_BRANDS)
    features["brand"] = canonical.fillna(brand).astype("string")

    mileage = frame["mileage"].astype("string").str.strip().str.lower().str.extract(
        rf"^({_NUMBER})\s*(kmpl|km\s*/\s*(?:l|kg))$"
    )
    mileage_value = pd.to_numeric(mileage[0], errors="coerce").astype("Float64")
    features["mileage_value"] = mileage_value
    features["mileage_unit"] = (
        mileage[1].str.replace(r"\s+", "", regex=True)
        .replace("kmpl", "km/l")
        .where(mileage_value.notna())
    )
    features["engine"] = _positive_measurement(frame["engine"], "cc")
    features["max_power"] = _positive_measurement(frame["max_power"], "bhp")
    return features


def prepare_raw_labeled_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Deduplicate one labeled split and return raw inputs for the pipeline."""
    unique_rows = frame.drop_duplicates(keep="first")
    return unique_rows.drop(columns=TARGET), unique_rows[TARGET].copy()


def prepare_labeled_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the engineered inputs and labels for a cleaning-stage inspection."""
    raw_features, target = prepare_raw_labeled_split(frame)
    return transform_features(raw_features), target


def _prepare_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = transform_features(frame)
    numeric = features[_NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").astype("float64")
    numeric = numeric.where(np.isfinite(numeric))
    year = numeric["year"]
    seats = numeric["seats"]
    numeric["year"] = year.where(year.between(1000, 9999) & year.mod(1).eq(0))
    numeric["km_driven"] = numeric["km_driven"].where(numeric["km_driven"].ge(0))
    numeric["seats"] = seats.where(seats.gt(0) & seats.mod(1).eq(0))

    categorical = features[_CATEGORICAL_FEATURES].astype("string").apply(lambda column: column.str.strip())
    categorical = categorical.mask(categorical.eq("")).astype(object)
    categorical = categorical.where(categorical.notna(), np.nan)
    return pd.concat([numeric, categorical], axis=1)


def _model_feature_names(transformer, input_features) -> list[str]:
    return [*_NUMERIC_FEATURES, *_CATEGORICAL_FEATURES]


def build_preprocessor(*, scale_numeric: bool = True) -> Pipeline:
    """Build an unfitted pipeline that accepts raw features for training or prediction."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if scale_numeric else "passthrough"),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, _NUMERIC_FEATURES),
        ("categorical", categorical, _CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("features", FunctionTransformer(_prepare_model_features, feature_names_out=_model_feature_names)),
        ("columns", columns),
    ])
