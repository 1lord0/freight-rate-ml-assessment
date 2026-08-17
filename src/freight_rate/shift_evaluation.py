"""Evaluation on the historical month matching the unlabeled quote-neutral regime."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .data import file_manifest, load_data_bundle
from .features import FeatureTransformer
from .metrics import regression_metrics
from .modeling import (
    DEFAULT_SPECS,
    ModelSpec,
    fit_catboost,
    predict_catboost,
    select_feature_profile,
)
from .structural_models import (
    STRUCTURAL_SPECS,
    fit_structural_model,
    predict_structural_model,
)


def equal_weight_prediction(predictions: dict[str, np.ndarray]) -> np.ndarray:
    """Average aligned model predictions without fitting weights on the holdout."""
    if len(predictions) < 2:
        raise ValueError("An equal-weight ensemble requires at least two components.")
    arrays = [np.asarray(values, dtype=float) for values in predictions.values()]
    expected_shape = arrays[0].shape
    if any(values.shape != expected_shape for values in arrays[1:]):
        raise ValueError("Ensemble component predictions are not shape-aligned.")
    matrix = np.column_stack(arrays)
    if not np.isfinite(matrix).all():
        raise ValueError("Ensemble component predictions must be finite.")
    return matrix.mean(axis=1)


def run_neutral_shift_experiment(
    root: str | Path,
    spec_names: list[str],
    run_name: str,
    iteration_override: int | None = None,
    include_equal_ensemble: bool = False,
) -> Path:
    """Train through July and validate on August, the known neutral-quote month."""
    base = Path(root)
    bundle = load_data_bundle(base)
    dates = pd.to_datetime(bundle.train["date"], errors="raise")
    train = bundle.train.loc[dates < pd.Timestamp("2025-08-01")].reset_index(drop=True)
    validation = bundle.train.loc[
        dates.between(pd.Timestamp("2025-08-01"), pd.Timestamp("2025-08-31"))
    ].reset_index(drop=True)
    if train.empty or len(validation) != 4_759:
        raise AssertionError("The expected January-July to August shift fold was not constructed.")

    output = base / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    file_manifest(base).to_csv(output / "input_manifest.csv", index=False)
    transformer = FeatureTransformer()
    train_features = transformer.fit_transform(train)
    validation_features = transformer.transform(validation)
    records: list[dict[str, object]] = []
    configuration: list[dict[str, object]] = []
    component_predictions: dict[str, np.ndarray] = {}
    for name in spec_names:
        if name in DEFAULT_SPECS:
            spec = DEFAULT_SPECS[name]
            if spec.family != "catboost":
                raise ValueError("Neutral-shift runner supports plain CatBoost specs only.")
            if iteration_override is not None:
                spec = ModelSpec(**{**asdict(spec), "iterations": iteration_override})
            fit_features, categories = select_feature_profile(
                spec, train_features, transformer.categorical_columns
            )
            predict_features, _ = select_feature_profile(
                spec, validation_features, transformer.categorical_columns
            )
            model = fit_catboost(spec, fit_features, train, categories)
            prediction = predict_catboost(spec, model, predict_features, validation)
            serialized_spec = asdict(spec)
        elif name in STRUCTURAL_SPECS:
            if iteration_override is not None:
                raise ValueError("--iterations cannot override sklearn structural estimators.")
            structural_spec = STRUCTURAL_SPECS[name]
            model = fit_structural_model(structural_spec, train)
            prediction = predict_structural_model(structural_spec, model, validation)
            serialized_spec = asdict(structural_spec)
        else:
            raise KeyError(f"Unknown neutral-shift spec: {name}")
        metrics = regression_metrics(validation["posted_rate"].to_numpy(), prediction)
        records.append({"model": name, "rows": len(validation), **metrics})
        result = validation[["load_id", "date", "posted_rate"]].rename(
            columns={"posted_rate": "actual"}
        )
        result = result.assign(prediction=prediction)
        result.to_csv(output / f"august_{name}.csv", index=False)
        configuration.append(serialized_spec)
        component_predictions[name] = np.asarray(prediction, dtype=float)

    if include_equal_ensemble:
        ensemble_prediction = equal_weight_prediction(component_predictions)
        metrics = regression_metrics(
            validation["posted_rate"].to_numpy(), ensemble_prediction
        )
        ensemble_name = "equal_weight_ensemble"
        records.append({"model": ensemble_name, "rows": len(validation), **metrics})
        ensemble_result = validation[["load_id", "date", "posted_rate"]].rename(
            columns={"posted_rate": "actual"}
        )
        ensemble_result.assign(prediction=ensemble_prediction).to_csv(
            output / f"august_{ensemble_name}.csv", index=False
        )

    pd.DataFrame(records).sort_values(["mae", "rmse"]).to_csv(
        output / "summary.csv", index=False
    )
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "selection_reason": "August is the labeled quote-neutral analogue of Nov-Dec.",
                "train_end": "2025-07-31",
                "validation_start": "2025-08-01",
                "validation_end": "2025-08-31",
                "specs": configuration,
                "equal_weight_ensemble": include_equal_ensemble,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output
