"""Leakage-safe OOF experiment runner and blend evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .data import file_manifest, load_data_bundle
from .features import FeatureTransformer
from .metrics import regression_metrics
from .modeling import (
    DEFAULT_SPECS,
    ModelSpec,
    QuoteCycleModel,
    fit_catboost,
    fit_regime_catboost,
    predict_catboost,
    predict_regime_catboost,
    select_feature_profile,
)
from .validation import expanding_temporal_folds


def _segment_labels(frame: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    result["distance_segment"] = pd.cut(
        frame["distance"],
        [-np.inf, 300.0, 800.0, np.inf],
        labels=["short", "medium", "long"],
        right=False,
    ).astype(str)
    result["equipment_segment"] = frame["equipment"].astype(str)
    train_lanes = set(zip(train["pickup"], train["delivery"], strict=False))
    validation_lanes = list(zip(frame["pickup"], frame["delivery"], strict=False))
    endpoint_seen = frame["pickup"].isin(set(train["pickup"])) & frame["delivery"].isin(
        set(train["delivery"])
    )
    lane_seen = pd.Series([lane in train_lanes for lane in validation_lanes], index=frame.index)
    result["cold_start_segment"] = np.where(
        ~endpoint_seen, "unseen_endpoint", np.where(~lane_seen, "unseen_lane", "seen_lane")
    )
    rpm = frame["posted_rate"] / frame["distance"]
    result["tail_segment"] = np.where((rpm < 1.253) | (rpm > 4.058), "tail", "central")
    return result


def _metrics_record(
    model_name: str,
    fold_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    segment_type: str = "overall",
    segment_value: str = "all",
) -> dict[str, object]:
    return {
        "model": model_name,
        "fold": fold_name,
        "segment_type": segment_type,
        "segment_value": segment_value,
        "rows": len(y_true),
        **regression_metrics(y_true, y_pred),
    }


def _optimal_convex_weights(predictions: np.ndarray, target: np.ndarray, objective: str) -> np.ndarray:
    count = predictions.shape[1]
    initial = np.full(count, 1.0 / count)

    def loss(weights: np.ndarray) -> float:
        combined = predictions @ weights
        error = combined - target
        if objective == "mae":
            return float(np.mean(np.abs(error)))
        if objective == "rmse":
            return float(np.sqrt(np.mean(error**2)))
        raise ValueError(objective)

    result = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Blend optimization failed: {result.message}")
    return np.asarray(result.x)


def run_oof_experiment(
    root: str | Path,
    spec_names: list[str],
    run_name: str | None = None,
    iteration_override: int | None = None,
) -> Path:
    base = Path(root)
    bundle = load_data_bundle(base)
    run_id = run_name or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = base / "runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    file_manifest(base).to_csv(output / "input_manifest.csv", index=False)

    requested_specs: list[ModelSpec] = []
    include_rule = False
    for name in spec_names:
        if name == "quote_cycle_rule":
            include_rule = True
            continue
        if name not in DEFAULT_SPECS:
            raise KeyError(f"Unknown spec {name}. Available: {sorted(DEFAULT_SPECS)}")
        spec = DEFAULT_SPECS[name]
        if iteration_override is not None:
            spec = ModelSpec(**{**asdict(spec), "iterations": iteration_override})
        requested_specs.append(spec)

    folds = expanding_temporal_folds(bundle.train)
    predictions_by_model: dict[str, list[pd.DataFrame]] = {spec.name: [] for spec in requested_specs}
    if include_rule:
        predictions_by_model["quote_cycle_rule"] = []
    metric_records: list[dict[str, object]] = []

    for fold, train, validation in folds:
        transformer = FeatureTransformer()
        train_features = transformer.fit_transform(train)
        validation_features = transformer.transform(validation)
        y_true = validation["posted_rate"].to_numpy(dtype=float)
        segments = _segment_labels(validation, train).reset_index(drop=True)

        fold_predictions: dict[str, np.ndarray] = {}
        for spec in requested_specs:
            model_train_features, model_categories = select_feature_profile(
                spec, train_features, transformer.categorical_columns
            )
            model_validation_features, _ = select_feature_profile(
                spec, validation_features, transformer.categorical_columns
            )
            if spec.family == "catboost":
                model = fit_catboost(spec, model_train_features, train, model_categories)
                prediction = predict_catboost(spec, model, model_validation_features, validation)
            elif spec.family == "regime":
                model = fit_regime_catboost(spec, model_train_features, train, model_categories)
                prediction = predict_regime_catboost(spec, model, model_validation_features, validation)
            else:
                raise ValueError(f"Unsupported model family: {spec.family}")
            fold_predictions[spec.name] = prediction

        if include_rule:
            rule_model = QuoteCycleModel.fit(train)
            fold_predictions["quote_cycle_rule"] = rule_model.predict(validation)

        for model_name, prediction in fold_predictions.items():
            frame = pd.DataFrame(
                {
                    "load_id": validation["load_id"].to_numpy(),
                    "date": validation["date"].to_numpy(),
                    "actual": y_true,
                    "prediction": prediction,
                    "fold": fold.name,
                    **{column: segments[column].to_numpy() for column in segments.columns},
                }
            )
            predictions_by_model[model_name].append(frame)
            metric_records.append(_metrics_record(model_name, fold.name, y_true, prediction))
            for segment_type in segments.columns:
                for segment_value in sorted(segments[segment_type].unique()):
                    mask = segments[segment_type].to_numpy() == segment_value
                    metric_records.append(
                        _metrics_record(
                            model_name,
                            fold.name,
                            y_true[mask],
                            prediction[mask],
                            segment_type,
                            str(segment_value),
                        )
                    )

    pooled_frames: dict[str, pd.DataFrame] = {}
    for model_name, frames in predictions_by_model.items():
        pooled = pd.concat(frames, ignore_index=True)
        pooled_frames[model_name] = pooled
        pooled.to_csv(output / f"oof_{model_name}.csv", index=False)
        metric_records.append(
            _metrics_record(
                model_name,
                "pooled_oof",
                pooled["actual"].to_numpy(),
                pooled["prediction"].to_numpy(),
            )
        )

    if len(pooled_frames) >= 2:
        model_names = list(pooled_frames)
        reference_ids = pooled_frames[model_names[0]]["load_id"].tolist()
        for name in model_names[1:]:
            if pooled_frames[name]["load_id"].tolist() != reference_ids:
                raise AssertionError("OOF prediction rows are not aligned across models.")
        matrix = np.column_stack([pooled_frames[name]["prediction"].to_numpy() for name in model_names])
        target = pooled_frames[model_names[0]]["actual"].to_numpy()
        blend_metadata: dict[str, dict[str, dict[str, float]]] = {}
        for objective in ("mae", "rmse"):
            name = f"lofo_blend_{objective}"
            prediction = np.full(len(target), np.nan, dtype=float)
            fold_weights: dict[str, dict[str, float]] = {}
            fold_labels = pooled_frames[model_names[0]]["fold"].to_numpy()
            for heldout_fold in sorted(set(fold_labels)):
                fitting = fold_labels != heldout_fold
                evaluating = ~fitting
                weights = _optimal_convex_weights(matrix[fitting], target[fitting], objective)
                prediction[evaluating] = matrix[evaluating] @ weights
                fold_weights[str(heldout_fold)] = {
                    model: float(weight)
                    for model, weight in zip(model_names, weights, strict=True)
                }
            if not np.isfinite(prediction).all():
                raise AssertionError("Cross-fitted blend left missing predictions.")
            metric_records.append(_metrics_record(name, "pooled_oof", target, prediction))
            blend_metadata[name] = fold_weights
            blend_frame = pooled_frames[model_names[0]][["load_id", "date", "actual", "fold"]].copy()
            blend_frame["prediction"] = prediction
            blend_frame.to_csv(output / f"{name}.csv", index=False)
        (output / "blend_weights.json").write_text(json.dumps(blend_metadata, indent=2), encoding="utf-8")

    metrics = pd.DataFrame(metric_records)
    metrics.to_csv(output / "metrics.csv", index=False)
    summary = metrics.loc[
        (metrics["fold"] == "pooled_oof") & (metrics["segment_type"] == "overall")
    ].sort_values(["mae", "rmse"])
    summary.to_csv(output / "summary.csv", index=False)
    configuration = {
        "run_id": run_id,
        "specs": [asdict(spec) for spec in requested_specs],
        "include_quote_cycle_rule": include_rule,
        "folds": [asdict(fold) for fold, _, _ in folds],
    }
    (output / "run_config.json").write_text(
        json.dumps(configuration, indent=2, default=str), encoding="utf-8"
    )
    return output
