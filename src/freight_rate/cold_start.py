"""Deterministic entity cold-start stress testing.

This module is deliberately separate from the temporal OOF runner.  The temporal
folds answer "will the model travel forward in time?"; these folds answer "will
it survive a city token that did not occur during fitting?".  Combining the two
questions in one split makes it difficult to tell which failure mode caused an
error.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import OneHotEncoder

from .data import load_data_bundle
from .features import FeatureTransformer
from .metrics import regression_metrics
from .modeling import (
    ModelSpec,
    fit_catboost,
    fit_regime_catboost,
    predict_catboost,
    predict_regime_catboost,
    select_feature_profile,
)


@dataclass(frozen=True)
class CityHoldoutFold:
    """A split where every row touching a selected city is held out."""

    name: str
    held_cities: tuple[str, ...]
    train: pd.DataFrame
    validation: pd.DataFrame
    validation_fraction: float


def balanced_city_holdout_folds(
    frame: pd.DataFrame,
    *,
    fold_count: int = 3,
    target_fraction: float = 0.12,
    random_seed: int = 2026,
) -> list[CityHoldoutFold]:
    """Build disjoint deterministic city folds close to a requested row share.

    A seeded city starts each fold.  Additional still-available cities are added
    greedily only while they move the held-row fraction closer to the target.
    Selection uses no target or feature values, so it cannot leak ``posted_rate``.
    """

    required_columns = {"pickup", "delivery"}
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"City holdout requires columns: {sorted(missing)}")
    if not 0.0 < target_fraction < 1.0:
        raise ValueError("target_fraction must be between zero and one.")
    if fold_count < 2:
        raise ValueError("At least two folds are required for blend validation.")

    cities = sorted(set(frame["pickup"].astype(str)) | set(frame["delivery"].astype(str)))
    if len(cities) < fold_count:
        raise ValueError("Not enough cities to construct disjoint folds.")

    endpoint_masks = {
        city: (
            frame["pickup"].astype(str).eq(city) | frame["delivery"].astype(str).eq(city)
        ).to_numpy()
        for city in cities
    }
    rng = np.random.default_rng(random_seed)
    available = set(cities)
    folds: list[CityHoldoutFold] = []
    assigned_validation = np.zeros(len(frame), dtype=bool)

    for fold_index in range(fold_count):
        seed_city = str(rng.choice(sorted(available)))
        held_cities = [seed_city]
        holdout_mask = endpoint_masks[seed_city].copy()
        available.remove(seed_city)

        while available:
            current_fraction = float((holdout_mask & ~assigned_validation).mean())
            current_gap = abs(current_fraction - target_fraction)
            candidates: list[tuple[float, str, np.ndarray]] = []
            for city in sorted(available):
                candidate_mask = holdout_mask | endpoint_masks[city]
                exclusive_mask = candidate_mask & ~assigned_validation
                gap = abs(float(exclusive_mask.mean()) - target_fraction)
                candidates.append((gap, city, candidate_mask))
            best_gap, best_city, best_mask = min(candidates, key=lambda item: (item[0], item[1]))
            if best_gap >= current_gap - 1e-12:
                break
            held_cities.append(best_city)
            holdout_mask = best_mask
            available.remove(best_city)

        held_set = set(held_cities)
        validation_mask = holdout_mask & ~assigned_validation
        train = frame.loc[~holdout_mask].copy().reset_index(drop=True)
        validation = frame.loc[validation_mask].copy().reset_index(drop=True)
        train_endpoints = set(train["pickup"].astype(str)) | set(train["delivery"].astype(str))
        if train_endpoints & held_set:
            raise AssertionError("A held city leaked into the training partition.")
        if validation.empty or train.empty:
            raise AssertionError("Cold-start split produced an empty partition.")
        assigned_validation |= validation_mask
        folds.append(
            CityHoldoutFold(
                name=f"balanced_city_holdout_{fold_index + 1}",
                held_cities=tuple(held_cities),
                train=train,
                validation=validation,
                validation_fraction=float(validation_mask.mean()),
            )
        )

    return folds


def _specs(iterations: int) -> list[ModelSpec]:
    common = {
        "target_mode": "rpm",
        "loss_function": "MAE",
        "iterations": iterations,
        "depth": 7,
        "learning_rate": 0.06,
        "l2_leaf_reg": 8.0,
        "random_strength": 0.4,
        "bagging_temperature": 0.5,
        "random_seed": 2026,
    }
    return [
        ModelSpec(name="cb_rpm_full", family="catboost", feature_profile="full", **common),
        ModelSpec(name="cb_rpm_geo", family="catboost", feature_profile="geo", **common),
        ModelSpec(name="regime_rpm_full", family="regime", feature_profile="full", **common),
        ModelSpec(name="regime_rpm_geo", family="regime", feature_profile="geo", **common),
    ]


def _structural_geo_profile(
    features: pd.DataFrame,
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Return the geo profile after removing every quote-derived feature.

    The name-based guard intentionally covers the raw quote column as well as
    interactions such as ``market_quote_product`` and ``distance_market_quote``.
    This keeps the stress test useful when quote_signal carries no information at
    the real inference horizon.
    """

    geo_spec = ModelSpec(name="structural_geo_selector", target_mode="rpm", feature_profile="geo")
    geo_features, geo_categories = select_feature_profile(
        geo_spec, features, categorical_columns
    )
    columns = [column for column in geo_features.columns if "quote" not in column.lower()]
    if any("quote" in column.lower() for column in columns):  # pragma: no cover
        raise AssertionError("A quote-derived column survived structural feature selection.")
    return geo_features[columns], [column for column in geo_categories if column in columns]


def _fit_predict_extra_trees_rpm(
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    categorical_columns: list[str],
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    estimators: int,
) -> np.ndarray:
    """Fit a target-robust ExtraTrees RPM baseline on structural features."""

    numeric_columns = [
        column for column in train_features.columns if column not in categorical_columns
    ]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=True),
                categorical_columns,
            ),
            ("numbers", "passthrough", numeric_columns),
        ],
        remainder="drop",
    )
    train_matrix = preprocessor.fit_transform(train_features)
    validation_matrix = preprocessor.transform(validation_features)
    distance = np.maximum(train_frame["distance"].to_numpy(dtype=float), 1e-6)
    target_rpm = train_frame["posted_rate"].to_numpy(dtype=float) / distance
    # The labeled data contains roughly 1.4% extreme label anomalies.  Winsorizing
    # only the fitting target makes squared-error trees usable without removing a
    # single validation row or changing the reported RMSE/MAE population.
    lower, upper = np.quantile(target_rpm, [0.007, 0.993])
    target_rpm = np.clip(target_rpm, lower, upper)
    model = ExtraTreesRegressor(
        n_estimators=estimators,
        criterion="squared_error",
        max_features=0.8,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=2026,
    )
    model.fit(train_matrix, target_rpm)
    prediction_rpm = model.predict(validation_matrix)
    prediction = prediction_rpm * validation_frame["distance"].to_numpy(dtype=float)
    return np.clip(prediction, 50.0, None)


def _convex_weights(matrix: np.ndarray, target: np.ndarray, objective: str) -> np.ndarray:
    initial = np.full(matrix.shape[1], 1.0 / matrix.shape[1])

    def loss(weights: np.ndarray) -> float:
        error = matrix @ weights - target
        if objective == "mae":
            return float(np.mean(np.abs(error)))
        if objective == "rmse":
            return float(np.sqrt(np.mean(error**2)))
        raise ValueError(objective)

    result = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * matrix.shape[1],
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
        options={"maxiter": 1_000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Cold-start blend optimization failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def _metric_record(
    model: str,
    fold: str,
    actual: np.ndarray,
    prediction: np.ndarray,
    *,
    scope: str,
) -> dict[str, object]:
    return {
        "model": model,
        "fold": fold,
        "risk_scope": scope,
        "rows": len(actual),
        **regression_metrics(actual, prediction),
    }


def run_cold_start_experiment(
    root: str | Path,
    *,
    run_name: str = "cold_start_v1",
    iterations: int = 300,
    fold_count: int = 3,
    target_fraction: float = 0.12,
) -> Path:
    """Run entity-only stress folds and leakage-free leave-one-fold-out blends."""

    base = Path(root)
    output = base / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    train_data = load_data_bundle(base).train
    folds = balanced_city_holdout_folds(
        train_data,
        fold_count=fold_count,
        target_fraction=target_fraction,
    )
    specs = _specs(iterations)
    model_names = [spec.name for spec in specs] + ["quote_proxy"]
    prediction_frames: list[pd.DataFrame] = []
    metric_records: list[dict[str, object]] = []
    fold_records: list[dict[str, object]] = []

    for fold in folds:
        transformer = FeatureTransformer()
        train_features = transformer.fit_transform(fold.train)
        validation_features = transformer.transform(fold.validation)
        actual = fold.validation["posted_rate"].to_numpy(dtype=float)

        predictions: dict[str, np.ndarray] = {}
        for spec in specs:
            fit_features, categories = select_feature_profile(
                spec, train_features, transformer.categorical_columns
            )
            predict_features, _ = select_feature_profile(
                spec, validation_features, transformer.categorical_columns
            )
            if spec.family == "catboost":
                model = fit_catboost(spec, fit_features, fold.train, categories)
                predictions[spec.name] = predict_catboost(
                    spec, model, predict_features, fold.validation
                )
            elif spec.family == "regime":
                model = fit_regime_catboost(spec, fit_features, fold.train, categories)
                predictions[spec.name] = predict_regime_catboost(
                    spec, model, predict_features, fold.validation
                )
            else:  # pragma: no cover - specs above make this defensive only
                raise ValueError(spec.family)
        predictions["quote_proxy"] = (
            fold.validation["quote_signal"].to_numpy(dtype=float)
            * fold.validation["distance"].to_numpy(dtype=float)
        )

        held = set(fold.held_cities)
        unseen_count = (
            fold.validation["pickup"].astype(str).isin(held).astype(int)
            + fold.validation["delivery"].astype(str).isin(held).astype(int)
        ).to_numpy()
        frame = pd.DataFrame(
            {
                "load_id": fold.validation["load_id"].to_numpy(),
                "fold": fold.name,
                "actual": actual,
                "unseen_endpoint_count": unseen_count,
                **predictions,
            }
        )
        prediction_frames.append(frame)
        for model_name, prediction in predictions.items():
            # Every validation lane is unseen because at least one endpoint is held out.
            metric_records.append(
                _metric_record(
                    model_name,
                    fold.name,
                    actual,
                    prediction,
                    scope="unseen_city_and_lane",
                )
            )
            for endpoint_count in (1, 2):
                mask = unseen_count == endpoint_count
                if mask.any():
                    metric_records.append(
                        _metric_record(
                            model_name,
                            fold.name,
                            actual[mask],
                            prediction[mask],
                            scope=f"{endpoint_count}_unseen_endpoints",
                        )
                    )
        fold_records.append(
            {
                "fold": fold.name,
                "held_cities": " | ".join(fold.held_cities),
                "held_city_count": len(fold.held_cities),
                "train_rows": len(fold.train),
                "validation_rows": len(fold.validation),
                "validation_fraction": fold.validation_fraction,
            }
        )

    pooled = pd.concat(prediction_frames, ignore_index=True)
    if pooled["load_id"].duplicated().any():
        raise AssertionError("Cold-start validation rows must be exclusive across folds.")
    blend_metadata: dict[str, object] = {"model_order": model_names, "fold_weights": {}}
    for objective in ("mae", "rmse"):
        blend_column = f"lofo_blend_{objective}"
        pooled[blend_column] = np.nan
        objective_weights: dict[str, dict[str, float]] = {}
        for heldout_fold in pooled["fold"].unique():
            fitting = pooled["fold"] != heldout_fold
            evaluating = ~fitting
            weights = _convex_weights(
                pooled.loc[fitting, model_names].to_numpy(dtype=float),
                pooled.loc[fitting, "actual"].to_numpy(dtype=float),
                objective,
            )
            pooled.loc[evaluating, blend_column] = (
                pooled.loc[evaluating, model_names].to_numpy(dtype=float) @ weights
            )
            objective_weights[str(heldout_fold)] = {
                name: float(weight) for name, weight in zip(model_names, weights, strict=True)
            }
        blend_metadata["fold_weights"][blend_column] = objective_weights

    for model_name in model_names + ["lofo_blend_mae", "lofo_blend_rmse"]:
        metric_records.append(
            _metric_record(
                model_name,
                "pooled_cold_start",
                pooled["actual"].to_numpy(dtype=float),
                pooled[model_name].to_numpy(dtype=float),
                scope="unseen_city_and_lane",
            )
        )
        for endpoint_count in (1, 2):
            mask = pooled["unseen_endpoint_count"].to_numpy() == endpoint_count
            if mask.any():
                metric_records.append(
                    _metric_record(
                        model_name,
                        "pooled_cold_start",
                        pooled.loc[mask, "actual"].to_numpy(dtype=float),
                        pooled.loc[mask, model_name].to_numpy(dtype=float),
                        scope=f"{endpoint_count}_unseen_endpoints",
                    )
                )

    metrics = pd.DataFrame(metric_records)
    summary = metrics.loc[
        (metrics["fold"] == "pooled_cold_start")
        & (metrics["risk_scope"] == "unseen_city_and_lane")
    ].sort_values(["mae", "rmse"])
    pooled.to_csv(output / "cold_start_predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(fold_records).to_csv(output / "fold_manifest.csv", index=False)
    (output / "blend_weights.json").write_text(
        json.dumps(blend_metadata, indent=2), encoding="utf-8"
    )
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "iterations": iterations,
                "target_fraction": target_fraction,
                "fold_count": fold_count,
                "random_seed": 2026,
                "specs": [asdict(spec) for spec in specs],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output


def run_quote_neutral_cold_start_experiment(
    root: str | Path,
    *,
    run_name: str = "cold_start_quote_neutral_v1",
    catboost_iterations: int = 275,
    extra_trees_estimators: int = 300,
    fold_count: int = 3,
    target_fraction: float = 0.12,
) -> Path:
    """Compare quote-neutral CatBoost and ExtraTrees on unseen-city folds."""

    base = Path(root)
    output = base / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    train_data = load_data_bundle(base).train
    folds = balanced_city_holdout_folds(
        train_data,
        fold_count=fold_count,
        target_fraction=target_fraction,
    )
    catboost_spec = ModelSpec(
        name="cb_rpm_structural_geo_mae",
        target_mode="rpm",
        family="catboost",
        loss_function="MAE",
        iterations=catboost_iterations,
        depth=7,
        learning_rate=0.06,
        l2_leaf_reg=8.0,
        random_strength=0.4,
        bagging_temperature=0.5,
        feature_profile="geo",
        random_seed=2026,
    )
    model_names = ["cb_rpm_structural_geo_mae", "extra_trees_rpm_structural_geo"]
    prediction_frames: list[pd.DataFrame] = []
    metric_records: list[dict[str, object]] = []
    fold_records: list[dict[str, object]] = []
    structural_columns: list[str] | None = None

    for fold in folds:
        transformer = FeatureTransformer()
        train_features = transformer.fit_transform(fold.train)
        validation_features = transformer.transform(fold.validation)
        structural_train, structural_categories = _structural_geo_profile(
            train_features, transformer.categorical_columns
        )
        structural_validation, _ = _structural_geo_profile(
            validation_features, transformer.categorical_columns
        )
        if structural_columns is None:
            structural_columns = list(structural_train.columns)
        elif structural_columns != list(structural_train.columns):
            raise AssertionError("Structural feature columns changed across folds.")

        catboost = fit_catboost(
            catboost_spec,
            structural_train,
            fold.train,
            structural_categories,
        )
        catboost_prediction = predict_catboost(
            catboost_spec,
            catboost,
            structural_validation,
            fold.validation,
        )
        extra_trees_prediction = _fit_predict_extra_trees_rpm(
            structural_train,
            structural_validation,
            structural_categories,
            fold.train,
            fold.validation,
            estimators=extra_trees_estimators,
        )
        predictions = {
            "cb_rpm_structural_geo_mae": catboost_prediction,
            "extra_trees_rpm_structural_geo": extra_trees_prediction,
        }
        actual = fold.validation["posted_rate"].to_numpy(dtype=float)
        held = set(fold.held_cities)
        unseen_count = (
            fold.validation["pickup"].astype(str).isin(held).astype(int)
            + fold.validation["delivery"].astype(str).isin(held).astype(int)
        ).to_numpy()
        prediction_frames.append(
            pd.DataFrame(
                {
                    "load_id": fold.validation["load_id"].to_numpy(),
                    "fold": fold.name,
                    "actual": actual,
                    "unseen_endpoint_count": unseen_count,
                    **predictions,
                }
            )
        )
        for model_name, prediction in predictions.items():
            metric_records.append(
                _metric_record(
                    model_name,
                    fold.name,
                    actual,
                    prediction,
                    scope="unseen_city_and_lane",
                )
            )
            for endpoint_count in (1, 2):
                mask = unseen_count == endpoint_count
                if mask.any():
                    metric_records.append(
                        _metric_record(
                            model_name,
                            fold.name,
                            actual[mask],
                            prediction[mask],
                            scope=f"{endpoint_count}_unseen_endpoints",
                        )
                    )
        fold_records.append(
            {
                "fold": fold.name,
                "held_cities": " | ".join(fold.held_cities),
                "held_city_count": len(fold.held_cities),
                "train_rows": len(fold.train),
                "validation_rows": len(fold.validation),
                "validation_fraction": fold.validation_fraction,
            }
        )

    pooled = pd.concat(prediction_frames, ignore_index=True)
    if pooled["load_id"].duplicated().any():
        raise AssertionError("Cold-start validation rows must be exclusive across folds.")
    blend_weights: dict[str, dict[str, float]] = {}
    pooled["lofo_blend_mae"] = np.nan
    for heldout_fold in pooled["fold"].unique():
        fitting = pooled["fold"] != heldout_fold
        evaluating = ~fitting
        weights = _convex_weights(
            pooled.loc[fitting, model_names].to_numpy(dtype=float),
            pooled.loc[fitting, "actual"].to_numpy(dtype=float),
            "mae",
        )
        pooled.loc[evaluating, "lofo_blend_mae"] = (
            pooled.loc[evaluating, model_names].to_numpy(dtype=float) @ weights
        )
        blend_weights[str(heldout_fold)] = {
            name: float(weight) for name, weight in zip(model_names, weights, strict=True)
        }

    for model_name in model_names + ["lofo_blend_mae"]:
        actual = pooled["actual"].to_numpy(dtype=float)
        prediction = pooled[model_name].to_numpy(dtype=float)
        metric_records.append(
            _metric_record(
                model_name,
                "pooled_cold_start",
                actual,
                prediction,
                scope="unseen_city_and_lane",
            )
        )
        for endpoint_count in (1, 2):
            mask = pooled["unseen_endpoint_count"].to_numpy() == endpoint_count
            if mask.any():
                metric_records.append(
                    _metric_record(
                        model_name,
                        "pooled_cold_start",
                        actual[mask],
                        prediction[mask],
                        scope=f"{endpoint_count}_unseen_endpoints",
                    )
                )

    metrics = pd.DataFrame(metric_records)
    summary = metrics.loc[
        (metrics["fold"] == "pooled_cold_start")
        & (metrics["risk_scope"] == "unseen_city_and_lane")
    ].sort_values(["mae", "rmse"])
    pooled.to_csv(output / "cold_start_predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(fold_records).to_csv(output / "fold_manifest.csv", index=False)
    (output / "blend_weights.json").write_text(
        json.dumps({"model_order": model_names, "fold_weights": blend_weights}, indent=2),
        encoding="utf-8",
    )
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "catboost_spec": asdict(catboost_spec),
                "extra_trees_estimators": extra_trees_estimators,
                "extra_trees_target_winsor_quantiles": [0.007, 0.993],
                "target_fraction": target_fraction,
                "fold_count": fold_count,
                "random_seed": 2026,
                "structural_columns": structural_columns,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output
