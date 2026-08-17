"""Joint forward-time and unseen-city stress test for the selected estimator.

The ordinary August holdout tests time shift while the city-only folds test
entity cold start.  This module deliberately combines both risks: models fit
only January--July rows and every row involving a held city is removed from
that historical fitting population before evaluating held-city loads in
August.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_manifest, load_data_bundle
from .features import FeatureTransformer
from .metrics import regression_metrics
from .modeling import (
    HIGH_CARDINALITY_COLUMNS,
    POST_HOC_CYCLE_COLUMNS,
    QUOTE_COLUMNS,
    ModelSpec,
    fit_catboost,
    predict_catboost,
    select_feature_profile,
)


@dataclass(frozen=True)
class JointStressFold:
    """A January--July training set and exclusive August held-city slice."""

    name: str
    held_cities: tuple[str, ...]
    train: pd.DataFrame
    validation: pd.DataFrame
    august_rows: int
    raw_touch_rows: int
    validation_fraction: float


def _endpoint_mask(frame: pd.DataFrame, cities: set[str]) -> np.ndarray:
    return (
        frame["pickup"].astype(str).isin(cities)
        | frame["delivery"].astype(str).isin(cities)
    ).to_numpy()


def _greedy_city_set(
    city_masks: dict[str, np.ndarray],
    available: set[str],
    assigned_validation: np.ndarray,
    target_fraction: float,
) -> tuple[str, ...]:
    """Choose the best deterministic greedy set using endpoint incidence only."""

    def grow(seed: str) -> tuple[float, tuple[str, ...]]:
        selected = [seed]
        mask = city_masks[seed].copy()
        remaining = available - {seed}
        while remaining:
            current_gap = abs(float((mask & ~assigned_validation).mean()) - target_fraction)
            candidates: list[tuple[float, str, np.ndarray]] = []
            for city in sorted(remaining):
                candidate_mask = mask | city_masks[city]
                gap = abs(
                    float((candidate_mask & ~assigned_validation).mean()) - target_fraction
                )
                candidates.append((gap, city, candidate_mask))
            best_gap, best_city, best_mask = min(candidates, key=lambda item: (item[0], item[1]))
            if best_gap >= current_gap - 1e-12:
                break
            selected.append(best_city)
            mask = best_mask
            remaining.remove(best_city)
        final_gap = abs(float((mask & ~assigned_validation).mean()) - target_fraction)
        return final_gap, tuple(sorted(selected))

    candidates = [grow(city) for city in sorted(available)]
    _, cities = min(candidates, key=lambda item: (item[0], len(item[1]), item[1]))
    return cities


def build_joint_stress_folds(
    frame: pd.DataFrame,
    *,
    fold_count: int = 2,
    target_fraction: float = 0.12,
) -> list[JointStressFold]:
    """Create deterministic, target-free August unseen-city folds.

    City choice sees only date, load ID and endpoint incidence.  ``posted_rate``
    is retained only after split construction so changing every target value
    cannot affect selected cities or validation IDs.
    """

    required = {"load_id", "pickup", "delivery", "date"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Joint stress test requires columns: {sorted(missing)}")
    if fold_count < 2:
        raise ValueError("At least two joint stress folds are required.")
    if not 0.0 < target_fraction < 0.5:
        raise ValueError("target_fraction must be between zero and 0.5.")

    dates = pd.to_datetime(frame["date"], errors="raise")
    historical = frame.loc[dates < pd.Timestamp("2025-08-01")].copy().reset_index(drop=True)
    august = frame.loc[
        dates.between(pd.Timestamp("2025-08-01"), pd.Timestamp("2025-08-31"))
    ].copy().reset_index(drop=True)
    if historical.empty or august.empty:
        raise ValueError("Joint stress test needs January--July history and August labels.")
    if historical["load_id"].duplicated().any() or august["load_id"].duplicated().any():
        raise ValueError("load_id must be unique before constructing joint stress folds.")

    # Deliberately construct the selector from covariates only.  This local frame
    # is the complete information boundary for held-city choice.
    selector = august[["load_id", "pickup", "delivery"]].copy()
    historical_cities = set(historical["pickup"].astype(str)) | set(
        historical["delivery"].astype(str)
    )
    august_cities = set(selector["pickup"].astype(str)) | set(selector["delivery"].astype(str))
    candidates = sorted(historical_cities & august_cities)
    if len(candidates) < fold_count:
        raise ValueError("Not enough repeated cities to create joint stress folds.")
    city_masks = {
        city: (
            selector["pickup"].astype(str).eq(city)
            | selector["delivery"].astype(str).eq(city)
        ).to_numpy()
        for city in candidates
    }

    available = set(candidates)
    assigned_validation = np.zeros(len(august), dtype=bool)
    folds: list[JointStressFold] = []
    held_across_folds: set[str] = set()
    validation_ids: set[str] = set()
    for fold_index in range(fold_count):
        held_cities = _greedy_city_set(
            city_masks,
            available,
            assigned_validation,
            target_fraction,
        )
        held = set(held_cities)
        touch_mask = np.logical_or.reduce([city_masks[city] for city in held_cities])
        validation_mask = touch_mask & ~assigned_validation
        historical_touch_mask = _endpoint_mask(historical, held)
        train = historical.loc[~historical_touch_mask].copy().reset_index(drop=True)
        validation = august.loc[validation_mask].copy().reset_index(drop=True)

        # Leakage assertions are intentionally runtime checks, not just tests.
        train_endpoints = set(train["pickup"].astype(str)) | set(train["delivery"].astype(str))
        if held & train_endpoints:
            raise AssertionError("A held city leaked into January--July model training.")
        if held & held_across_folds:
            raise AssertionError("Held-city sets must be disjoint across folds.")
        if validation.empty or train.empty:
            raise AssertionError("Joint stress split produced an empty partition.")
        if not _endpoint_mask(validation, held).all():
            raise AssertionError("Every validation row must touch a held city.")
        if pd.to_datetime(train["date"]).max() >= pd.Timestamp("2025-08-01"):
            raise AssertionError("August or later rows leaked into model training.")
        validation_dates = pd.to_datetime(validation["date"])
        if not validation_dates.between("2025-08-01", "2025-08-31").all():
            raise AssertionError("Joint validation must contain August rows only.")
        fold_ids = set(validation["load_id"].astype(str))
        if fold_ids & validation_ids:
            raise AssertionError("Validation load_id values must be exclusive across folds.")

        folds.append(
            JointStressFold(
                name=f"august_unseen_city_{fold_index + 1}",
                held_cities=held_cities,
                train=train,
                validation=validation,
                august_rows=len(august),
                raw_touch_rows=int(touch_mask.sum()),
                validation_fraction=float(validation_mask.mean()),
            )
        )
        available -= held
        held_across_folds |= held
        validation_ids |= fold_ids
        assigned_validation |= validation_mask

    return folds


def _honest_profile(
    spec: ModelSpec,
    features: pd.DataFrame,
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    selected, categories = select_feature_profile(spec, features, categorical_columns)
    forbidden = (
        set(selected.columns) & QUOTE_COLUMNS
        | set(selected.columns) & POST_HOC_CYCLE_COLUMNS
        | set(selected.columns) & HIGH_CARDINALITY_COLUMNS
    )
    if forbidden:
        raise AssertionError(f"Forbidden features survived honest selection: {sorted(forbidden)}")
    if any("quote" in column.lower() for column in selected.columns):
        raise AssertionError("A quote-derived feature survived honest selection.")
    if "posted_rate" in selected.columns or "load_id" in selected.columns:
        raise AssertionError("An identifier or target leaked into model features.")
    return selected, categories


def _metric_record(
    fold: str,
    scope: str,
    actual: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, object]:
    return {
        "model": "cb_rpm_structural_honest_geo_d6_mae",
        "fold": fold,
        "risk_scope": scope,
        "rows": len(actual),
        **regression_metrics(actual, prediction),
    }


def run_joint_stress_experiment(
    root: str | Path,
    *,
    run_name: str = "joint_stress_august_v1",
    iterations: int = 550,
    fold_count: int = 2,
    target_fraction: float = 0.12,
) -> Path:
    """Fit the selected final estimator on joint time/entity stress folds."""

    base = Path(root)
    output = base / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    bundle = load_data_bundle(base)
    folds = build_joint_stress_folds(
        bundle.train,
        fold_count=fold_count,
        target_fraction=target_fraction,
    )
    spec = ModelSpec(
        name="cb_rpm_structural_honest_geo_d6_mae",
        target_mode="rpm",
        family="catboost",
        loss_function="MAE",
        iterations=iterations,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        random_strength=0.4,
        bagging_temperature=0.5,
        feature_profile="structural_honest_geo",
        random_seed=2026,
    )

    file_manifest(base).to_csv(output / "input_manifest.csv", index=False)
    prediction_frames: list[pd.DataFrame] = []
    metric_records: list[dict[str, object]] = []
    fold_records: list[dict[str, object]] = []
    selected_columns: list[str] | None = None
    for fold in folds:
        transformer = FeatureTransformer()
        train_features = transformer.fit_transform(fold.train)
        validation_features = transformer.transform(fold.validation)
        fit_features, categories = _honest_profile(
            spec,
            train_features,
            transformer.categorical_columns,
        )
        predict_features, _ = _honest_profile(
            spec,
            validation_features,
            transformer.categorical_columns,
        )
        if list(fit_features.columns) != list(predict_features.columns):
            raise AssertionError("Train and validation feature columns are not aligned.")
        if selected_columns is None:
            selected_columns = list(fit_features.columns)
        elif selected_columns != list(fit_features.columns):
            raise AssertionError("Selected feature columns changed across joint folds.")

        model = fit_catboost(spec, fit_features, fold.train, categories)
        prediction = predict_catboost(spec, model, predict_features, fold.validation)
        actual = fold.validation["posted_rate"].to_numpy(dtype=float)
        held = set(fold.held_cities)
        unseen_count = (
            fold.validation["pickup"].astype(str).isin(held).astype(int)
            + fold.validation["delivery"].astype(str).isin(held).astype(int)
        ).to_numpy()
        if not np.isin(unseen_count, [1, 2]).all():
            raise AssertionError("Every validation row must have one or two unseen endpoints.")

        prediction_frames.append(
            pd.DataFrame(
                {
                    "load_id": fold.validation["load_id"].to_numpy(),
                    "date": fold.validation["date"].to_numpy(),
                    "fold": fold.name,
                    "actual": actual,
                    "prediction": prediction,
                    "unseen_endpoint_count": unseen_count,
                }
            )
        )
        metric_records.append(
            _metric_record(fold.name, "joint_unseen_city_and_time", actual, prediction)
        )
        one_unseen = unseen_count == 1
        if one_unseen.any():
            metric_records.append(
                _metric_record(
                    fold.name,
                    "one_unseen_endpoint",
                    actual[one_unseen],
                    prediction[one_unseen],
                )
            )
        two_unseen = unseen_count == 2
        if two_unseen.any():
            metric_records.append(
                _metric_record(
                    fold.name,
                    "two_unseen_endpoints",
                    actual[two_unseen],
                    prediction[two_unseen],
                )
            )
        fold_records.append(
            {
                "fold": fold.name,
                "held_cities": " | ".join(fold.held_cities),
                "held_city_count": len(fold.held_cities),
                "train_rows": len(fold.train),
                "validation_rows": len(fold.validation),
                "august_rows": fold.august_rows,
                "raw_touch_rows": fold.raw_touch_rows,
                "validation_coverage": fold.validation_fraction,
                "one_unseen_rows": int(one_unseen.sum()),
                "one_unseen_share": float(one_unseen.mean()),
                "two_unseen_rows": int(two_unseen.sum()),
            }
        )

    pooled = pd.concat(prediction_frames, ignore_index=True)
    if pooled["load_id"].duplicated().any():
        raise AssertionError("Pooled joint stress validation IDs must remain exclusive.")
    actual = pooled["actual"].to_numpy(dtype=float)
    prediction = pooled["prediction"].to_numpy(dtype=float)
    metric_records.append(
        _metric_record("pooled_joint_stress", "joint_unseen_city_and_time", actual, prediction)
    )
    one_unseen = pooled["unseen_endpoint_count"].to_numpy() == 1
    if one_unseen.any():
        metric_records.append(
            _metric_record(
                "pooled_joint_stress",
                "one_unseen_endpoint",
                actual[one_unseen],
                prediction[one_unseen],
            )
        )
    two_unseen = pooled["unseen_endpoint_count"].to_numpy() == 2
    if two_unseen.any():
        metric_records.append(
            _metric_record(
                "pooled_joint_stress",
                "two_unseen_endpoints",
                actual[two_unseen],
                prediction[two_unseen],
            )
        )

    metrics = pd.DataFrame(metric_records)
    summary = metrics.loc[metrics["fold"].eq("pooled_joint_stress")].sort_values(
        ["risk_scope"]
    )
    pooled.to_csv(output / "joint_stress_predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(fold_records).to_csv(output / "fold_manifest.csv", index=False)
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "selection_reason": (
                    "Combined forward-time and unseen-city stress: train on January-July, "
                    "validate exclusive held-city rows in August."
                ),
                "city_selection_columns": ["load_id", "pickup", "delivery"],
                "city_selection_uses_target": False,
                "fold_count": fold_count,
                "target_fraction_per_fold": target_fraction,
                "spec": asdict(spec),
                "selected_feature_columns": selected_columns,
                "leakage_assertions": [
                    "held cities absent from every January-July fitting row",
                    "training dates end before August",
                    "validation dates are August only",
                    "held city sets and validation load_id values are exclusive",
                    "quote, post-hoc cycle, high-cardinality city tokens, target, and ID excluded",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output
