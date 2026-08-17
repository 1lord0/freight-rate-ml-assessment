"""Quote-independent structural models for the neutral inference regime."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_COLUMNS = [
    "distance",
    "log_distance",
    "sqrt_distance",
    "inverse_distance",
    "weight",
    "weight_per_mile",
    "ton_miles",
    "weight_missing",
    "weight_was_negative",
    "weight_at_cap",
    "market_index",
    "market_index_missing",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "lat_delta",
    "lon_delta",
    "abs_lat_delta",
    "abs_lon_delta",
    "day_of_month",
    "day_of_week",
    "is_weekend",
]
CATEGORICAL_COLUMNS = ["equipment"]


@dataclass(frozen=True)
class StructuralSpec:
    name: str
    estimator: str
    target_mode: str = "rpm"
    random_seed: int = 2026


STRUCTURAL_SPECS = {
    "extra_rpm": StructuralSpec("extra_rpm", "extra_trees"),
    "lgb_l1_rpm": StructuralSpec("lgb_l1_rpm", "lightgbm_l1"),
}


def structural_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a compact table that deliberately contains no quote or target data."""
    required = {
        "date",
        "distance",
        "weight",
        "market_index",
        "equipment",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Structural model input is missing columns: {sorted(missing)}")
    result = frame[list(required)].copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    raw_weight = pd.to_numeric(result["weight"], errors="coerce")
    result["weight_missing"] = raw_weight.isna().astype(float)
    result["weight_was_negative"] = raw_weight.lt(0.0).astype(float)
    result["weight_at_cap"] = raw_weight.abs().ge(47_500.0).astype(float)
    result["weight"] = raw_weight.abs()
    result["market_index_missing"] = result["market_index"].isna().astype(float)
    distance = pd.to_numeric(result["distance"], errors="coerce")
    result["distance"] = distance
    result["log_distance"] = np.log1p(distance.clip(lower=0.0))
    result["sqrt_distance"] = np.sqrt(distance.clip(lower=0.0))
    result["inverse_distance"] = 1.0 / distance.clip(lower=1.0)
    result["weight_per_mile"] = result["weight"] / distance.clip(lower=1.0)
    result["ton_miles"] = result["weight"] * distance / 1_000.0
    result["lat_delta"] = result["delivery_lat"] - result["pickup_lat"]
    result["lon_delta"] = result["delivery_lon"] - result["pickup_lon"]
    result["abs_lat_delta"] = result["lat_delta"].abs()
    result["abs_lon_delta"] = result["lon_delta"].abs()
    result["day_of_month"] = result["date"].dt.day.astype(float)
    result["day_of_week"] = result["date"].dt.dayofweek.astype(float)
    result["is_weekend"] = result["date"].dt.dayofweek.ge(5).astype(float)
    return result[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]


def build_structural_pipeline(spec: StructuralSpec) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    if spec.estimator == "extra_trees":
        estimator = ExtraTreesRegressor(
            n_estimators=650,
            min_samples_leaf=10,
            max_features=0.8,
            n_jobs=-1,
            random_state=spec.random_seed,
        )
    elif spec.estimator == "lightgbm_l1":
        estimator = LGBMRegressor(
            objective="regression_l1",
            n_estimators=900,
            learning_rate=0.025,
            num_leaves=24,
            min_child_samples=100,
            reg_lambda=10.0,
            verbosity=-1,
            n_jobs=-1,
            random_state=spec.random_seed,
        )
    else:
        raise ValueError(f"Unknown structural estimator: {spec.estimator}")
    return Pipeline([("preprocessor", preprocessor), ("estimator", estimator)])


def fit_structural_model(spec: StructuralSpec, frame: pd.DataFrame) -> Pipeline:
    model = build_structural_pipeline(spec)
    if spec.target_mode == "rpm":
        target = frame["posted_rate"].to_numpy(dtype=float) / frame["distance"].to_numpy(dtype=float)
    elif spec.target_mode == "direct":
        target = frame["posted_rate"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target mode: {spec.target_mode}")
    model.fit(structural_table(frame), target)
    return model


def predict_structural_model(
    spec: StructuralSpec,
    model: Pipeline,
    frame: pd.DataFrame,
) -> np.ndarray:
    prediction = np.asarray(model.predict(structural_table(frame)), dtype=float)
    if spec.target_mode == "rpm":
        prediction *= frame["distance"].to_numpy(dtype=float)
    return np.clip(prediction, 50.0, None)
