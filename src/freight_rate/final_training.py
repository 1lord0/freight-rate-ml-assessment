"""Fit the selected quote-neutral ensemble and create the official artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import DECEMBER_COLUMNS, enrich_december_features, file_manifest, load_data_bundle
from .features import FeatureTransformer
from .modeling import (
    DEFAULT_SPECS,
    fit_catboost,
    predict_catboost,
    select_feature_profile,
)
from .regime import classify_quote_regime_by_month
from .structural_models import (
    STRUCTURAL_SPECS,
    fit_structural_model,
    predict_structural_model,
)


@dataclass(frozen=True)
class EnsembleComponent:
    name: str
    weight: float


def _read_configuration(path: Path) -> tuple[list[EnsembleComponent], float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    components = [
        EnsembleComponent(name=str(item["name"]), weight=float(item["weight"]))
        for item in raw["components"]
    ]
    if not components or any(component.weight < 0.0 for component in components):
        raise ValueError("Final ensemble requires non-negative component weights.")
    total = sum(component.weight for component in components)
    if not np.isclose(total, 1.0, atol=1e-8):
        raise ValueError(f"Final ensemble weights must sum to one, got {total}.")
    calibration = float(raw.get("calibration_dollars", 0.0))
    return components, calibration


def _aligned_submission(
    template: pd.DataFrame,
    validation: pd.DataFrame,
    prediction: np.ndarray,
) -> pd.DataFrame:
    if len(prediction) != len(validation) or not np.isfinite(prediction).all():
        raise ValueError("Validation predictions must be finite and row-aligned.")
    if (np.asarray(prediction) <= 0.0).any():
        raise ValueError("Validation predictions must be positive.")
    keyed = validation[["load_id"]].assign(predicted_rate=np.round(prediction, 2))
    result = template[["load_id"]].merge(keyed, on="load_id", how="left", validate="one_to_one")
    if result["predicted_rate"].isna().any():
        raise AssertionError("A template load_id is missing a prediction.")
    if result["load_id"].tolist() != template["load_id"].tolist():
        raise AssertionError("Submission row order changed during load_id alignment.")
    if len(result) != len(validation) or result["load_id"].nunique() != len(result):
        raise AssertionError("Submission row cardinality is invalid.")
    return result[["load_id", "predicted_rate"]]


def _prediction_summary(frame: pd.DataFrame) -> dict[str, object]:
    percentiles = frame["predicted_rate"].quantile([0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "rows": len(frame),
        "minimum": float(frame["predicted_rate"].min()),
        "maximum": float(frame["predicted_rate"].max()),
        "mean": float(frame["predicted_rate"].mean()),
        "p01": float(percentiles.loc[0.01]),
        "p05": float(percentiles.loc[0.05]),
        "median": float(percentiles.loc[0.50]),
        "p95": float(percentiles.loc[0.95]),
        "p99": float(percentiles.loc[0.99]),
    }


def train_final_ensemble(
    root: str | Path,
    config_path: str | Path,
    run_name: str | None = None,
) -> Path:
    base = Path(root)
    configuration_path = Path(config_path)
    components, calibration = _read_configuration(configuration_path)
    bundle = load_data_bundle(base)
    validation_regimes = classify_quote_regime_by_month(bundle.validation)
    if not validation_regimes["quote_regime"].eq("neutral").all():
        raise RuntimeError(
            "The selected ensemble is only valid for quote-neutral inference months; "
            f"observed {validation_regimes[['month', 'quote_regime']].to_dict('records')}."
        )

    run_id = run_name or datetime.now(UTC).strftime("final_%Y%m%dT%H%M%SZ")
    output = base / "runs" / run_id
    model_directory = output / "models"
    model_directory.mkdir(parents=True, exist_ok=False)
    config_text = configuration_path.read_text(encoding="utf-8")
    try:
        config_source = configuration_path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        config_source = str(configuration_path.resolve())
    (output / "final_ensemble_config.json").write_text(config_text, encoding="utf-8")
    file_manifest(base).to_csv(output / "input_manifest.csv", index=False)
    validation_regimes.to_csv(output / "validation_quote_regimes.csv", index=False)

    december_features = enrich_december_features(bundle.december, bundle.train, bundle.validation)
    transformer = FeatureTransformer()
    train_features = transformer.fit_transform(bundle.train)
    validation_features = transformer.transform(bundle.validation)
    december_engineered = transformer.transform(december_features)
    joblib.dump(transformer, model_directory / "feature_transformer.joblib")

    validation_components: dict[str, np.ndarray] = {}
    december_components: dict[str, np.ndarray] = {}
    component_metadata: list[dict[str, object]] = []
    for component in components:
        if component.name in DEFAULT_SPECS:
            spec = DEFAULT_SPECS[component.name]
            if spec.family != "catboost" or not spec.feature_profile.startswith("structural"):
                raise ValueError(f"Final CatBoost component is not quote-independent: {component.name}")
            fit_features, categories = select_feature_profile(
                spec, train_features, transformer.categorical_columns
            )
            validation_selected, _ = select_feature_profile(
                spec, validation_features, transformer.categorical_columns
            )
            december_selected, _ = select_feature_profile(
                spec, december_engineered, transformer.categorical_columns
            )
            model = fit_catboost(spec, fit_features, bundle.train, categories)
            validation_prediction = predict_catboost(
                spec, model, validation_selected, bundle.validation
            )
            december_prediction = predict_catboost(
                spec, model, december_selected, december_features
            )
            model.save_model(str(model_directory / f"{component.name}.cbm"))
            model_spec = asdict(spec)
        elif component.name in STRUCTURAL_SPECS:
            spec = STRUCTURAL_SPECS[component.name]
            model = fit_structural_model(spec, bundle.train)
            validation_prediction = predict_structural_model(spec, model, bundle.validation)
            december_prediction = predict_structural_model(spec, model, december_features)
            joblib.dump(model, model_directory / f"{component.name}.joblib")
            model_spec = asdict(spec)
        else:
            raise KeyError(f"Unknown final component: {component.name}")
        validation_components[component.name] = validation_prediction
        december_components[component.name] = december_prediction
        component_metadata.append(
            {"name": component.name, "weight": component.weight, "specification": model_spec}
        )

    validation_prediction = np.full(len(bundle.validation), calibration, dtype=float)
    december_prediction = np.full(len(bundle.december), calibration, dtype=float)
    for component in components:
        validation_prediction += component.weight * validation_components[component.name]
        december_prediction += component.weight * december_components[component.name]
    validation_prediction = np.clip(validation_prediction, 50.0, None)
    december_prediction = np.clip(december_prediction, 50.0, None)

    submission = _aligned_submission(bundle.template, bundle.validation, validation_prediction)
    december_output = bundle.december.copy()
    december_output["predicted_rate"] = np.round(december_prediction, 2)
    december_output = december_output[DECEMBER_COLUMNS]
    if (
        december_output["predicted_rate"].isna().any()
        or not np.isfinite(december_output["predicted_rate"]).all()
        or (december_output["predicted_rate"] <= 0.0).any()
    ):
        raise AssertionError("December output contains invalid predictions.")

    submission.to_csv(base / "validation_predictions.csv", index=False)
    december_output.to_csv(base / "december_predictions.csv", index=False)
    submission.to_csv(output / "validation_predictions.csv", index=False)
    december_output.to_csv(output / "december_predictions.csv", index=False)

    audit = bundle.validation[["load_id", "date"]].copy()
    for name, prediction in validation_components.items():
        audit[name] = prediction
    audit["ensemble_prediction"] = validation_prediction
    audit.to_csv(output / "validation_component_predictions.csv", index=False)

    metadata = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "selection_basis": "January-July train to quote-neutral August holdout",
        "quote_regime_requirement": "neutral",
        "components": component_metadata,
        "calibration_dollars": calibration,
        "validation_prediction_summary": _prediction_summary(submission),
        "output_sha256": {
            "validation_predictions.csv": sha256(
                (base / "validation_predictions.csv").read_bytes()
            ).hexdigest(),
            "december_predictions.csv": sha256(
                (base / "december_predictions.csv").read_bytes()
            ).hexdigest(),
        },
        "packages": {
            package: version(package)
            for package in ["catboost", "lightgbm", "numpy", "pandas", "scikit-learn"]
        },
        "config_source": config_source,
        "config_sha256": sha256(config_text.encode("utf-8")).hexdigest(),
    }
    (output / "final_run_manifest.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return output
