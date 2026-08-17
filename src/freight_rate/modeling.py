"""Model specifications and target transformations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


@dataclass(frozen=True)
class ModelSpec:
    name: str
    target_mode: str
    family: str = "catboost"
    loss_function: str = "MAE"
    iterations: int = 700
    depth: int = 8
    learning_rate: float = 0.045
    l2_leaf_reg: float = 8.0
    random_strength: float = 0.4
    bagging_temperature: float = 0.5
    recency_half_life_days: float | None = None
    trim_rpm_quantile: float = 0.0
    feature_profile: str = "full"
    random_seed: int = 2026


DEFAULT_SPECS: dict[str, ModelSpec] = {
    "cb_direct_mae": ModelSpec(name="cb_direct_mae", target_mode="direct"),
    "cb_rpm_mae": ModelSpec(name="cb_rpm_mae", target_mode="rpm"),
    "cb_log_mae": ModelSpec(name="cb_log_mae", target_mode="log"),
    "cb_residual_rpm_mae": ModelSpec(name="cb_residual_rpm_mae", target_mode="residual_rpm"),
    "cb_quote_ratio_mae": ModelSpec(name="cb_quote_ratio_mae", target_mode="quote_ratio"),
    "cb_log_quote_ratio_mae": ModelSpec(name="cb_log_quote_ratio_mae", target_mode="log_quote_ratio"),
    "cb_rpm_rmse": ModelSpec(name="cb_rpm_rmse", target_mode="rpm", loss_function="RMSE"),
    "cb_quote_ratio_rmse": ModelSpec(
        name="cb_quote_ratio_rmse", target_mode="quote_ratio", loss_function="RMSE"
    ),
    "cb_residual_rpm_rmse": ModelSpec(
        name="cb_residual_rpm_rmse", target_mode="residual_rpm", loss_function="RMSE"
    ),
    "cb_rpm_mae_trim": ModelSpec(name="cb_rpm_mae_trim", target_mode="rpm", trim_rpm_quantile=0.007),
    "cb_residual_rpm_mae_trim": ModelSpec(
        name="cb_residual_rpm_mae_trim", target_mode="residual_rpm", trim_rpm_quantile=0.007
    ),
    "cb_quote_ratio_mae_trim": ModelSpec(
        name="cb_quote_ratio_mae_trim", target_mode="quote_ratio", trim_rpm_quantile=0.007
    ),
    "cb_residual_rpm_mae_recent": ModelSpec(
        name="cb_residual_rpm_mae_recent",
        target_mode="residual_rpm",
        recency_half_life_days=120.0,
    ),
    "cb_rpm_mae_geo": ModelSpec(name="cb_rpm_mae_geo", target_mode="rpm", feature_profile="geo"),
    "cb_residual_rpm_mae_geo": ModelSpec(
        name="cb_residual_rpm_mae_geo", target_mode="residual_rpm", feature_profile="geo"
    ),
    "cb_rpm_structural_mae": ModelSpec(
        name="cb_rpm_structural_mae", target_mode="rpm", feature_profile="structural"
    ),
    "cb_rpm_structural_rmse": ModelSpec(
        name="cb_rpm_structural_rmse",
        target_mode="rpm",
        loss_function="RMSE",
        feature_profile="structural",
    ),
    "cb_rpm_structural_mae_trim": ModelSpec(
        name="cb_rpm_structural_mae_trim",
        target_mode="rpm",
        feature_profile="structural",
        trim_rpm_quantile=0.007,
    ),
    "cb_direct_structural_mae": ModelSpec(
        name="cb_direct_structural_mae", target_mode="direct", feature_profile="structural"
    ),
    "cb_rpm_structural_geo_mae": ModelSpec(
        name="cb_rpm_structural_geo_mae", target_mode="rpm", feature_profile="structural_geo"
    ),
    "cb_rpm_structural_geo_d6_mae": ModelSpec(
        name="cb_rpm_structural_geo_d6_mae",
        target_mode="rpm",
        feature_profile="structural_geo",
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
    ),
    "cb_rpm_structural_geo_d7_mae": ModelSpec(
        name="cb_rpm_structural_geo_d7_mae",
        target_mode="rpm",
        feature_profile="structural_geo",
        iterations=800,
        depth=7,
        learning_rate=0.04,
        l2_leaf_reg=9.0,
    ),
    "cb_rpm_structural_geo_rmse": ModelSpec(
        name="cb_rpm_structural_geo_rmse",
        target_mode="rpm",
        loss_function="RMSE",
        feature_profile="structural_geo",
    ),
    "cb_rpm_structural_honest_geo_d6_mae": ModelSpec(
        name="cb_rpm_structural_honest_geo_d6_mae",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
    ),
    "cb_rpm_structural_honest_geo_d6_seed17": ModelSpec(
        name="cb_rpm_structural_honest_geo_d6_seed17",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        random_seed=17,
    ),
    "cb_rpm_structural_honest_geo_d6_seed73": ModelSpec(
        name="cb_rpm_structural_honest_geo_d6_seed73",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        random_seed=73,
    ),
    "cb_rpm_structural_honest_geo_d7_mae": ModelSpec(
        name="cb_rpm_structural_honest_geo_d7_mae",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
        iterations=800,
        depth=7,
        learning_rate=0.04,
        l2_leaf_reg=9.0,
    ),
    "cb_rpm_structural_honest_geo_recent120": ModelSpec(
        name="cb_rpm_structural_honest_geo_recent120",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        recency_half_life_days=120.0,
    ),
    "cb_rpm_structural_honest_geo_recent60": ModelSpec(
        name="cb_rpm_structural_honest_geo_recent60",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
        iterations=900,
        depth=6,
        learning_rate=0.04,
        l2_leaf_reg=10.0,
        recency_half_life_days=60.0,
    ),
    "cb_rpm_structural_core_geo_mae": ModelSpec(
        name="cb_rpm_structural_core_geo_mae",
        target_mode="rpm",
        feature_profile="structural_core_geo",
    ),
    "cb_rpm_structural_core_geo_rmse": ModelSpec(
        name="cb_rpm_structural_core_geo_rmse",
        target_mode="rpm",
        loss_function="RMSE",
        feature_profile="structural_core_geo",
    ),
    "cb_rpm_structural_core_geo_trim": ModelSpec(
        name="cb_rpm_structural_core_geo_trim",
        target_mode="rpm",
        feature_profile="structural_core_geo",
        trim_rpm_quantile=0.007,
    ),
    "regime_rpm_mae": ModelSpec(name="regime_rpm_mae", target_mode="rpm", family="regime"),
    "regime_residual_rpm_mae": ModelSpec(
        name="regime_residual_rpm_mae", target_mode="residual_rpm", family="regime"
    ),
    "regime_rpm_mae_trim": ModelSpec(
        name="regime_rpm_mae_trim",
        target_mode="rpm",
        family="regime",
        trim_rpm_quantile=0.007,
    ),
}


HIGH_CARDINALITY_COLUMNS = {
    "pickup",
    "delivery",
    "lane",
    "reverse_lane",
    "pickup_equipment",
    "delivery_equipment",
    "equipment_month",
    "pickup_frequency",
    "delivery_frequency",
    "lane_frequency",
    "reverse_lane_frequency",
    "log_pickup_frequency",
    "log_delivery_frequency",
    "log_lane_frequency",
    "log_reverse_lane_frequency",
    "pickup_unseen",
    "delivery_unseen",
    "lane_unseen",
    "reverse_lane_unseen",
}

QUOTE_COLUMNS = {
    "quote_signal",
    "quote_signal_missing",
    "quote_rate_proxy",
    "market_quote_product",
    "quote_market_ratio",
    "distance_market_quote",
}

EXTRAPOLATING_TIME_COLUMNS = {
    "month",
    "day_of_month",
    "day_of_year",
    "week_of_year",
    "quarter",
    "month_in_quarter",
    "sin_doy",
    "cos_doy",
    "sin_month",
    "cos_month",
    "is_month_start",
    "is_month_end",
    "is_cycle_peak_month",
    "is_cycle_reset_month",
    "flatbed_cycle_peak",
    "reefer_cycle_peak",
    "days_to_next_holiday",
    "days_since_last_holiday",
    "pre_holiday_7d",
    "post_holiday_3d",
    "month_cat",
    "month_phase_cat",
    "equipment_month",
    "equipment_cycle",
}

POST_HOC_CYCLE_COLUMNS = {
    "is_cycle_peak_month",
    "is_cycle_reset_month",
    "flatbed_cycle_peak",
    "reefer_cycle_peak",
    "equipment_cycle",
}


def select_feature_profile(
    spec: ModelSpec,
    features: pd.DataFrame,
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    if spec.feature_profile == "full":
        columns = list(features.columns)
    elif spec.feature_profile == "geo":
        columns = [column for column in features.columns if column not in HIGH_CARDINALITY_COLUMNS]
    elif spec.feature_profile == "structural":
        columns = [column for column in features.columns if column not in QUOTE_COLUMNS]
    elif spec.feature_profile == "structural_geo":
        columns = [
            column
            for column in features.columns
            if column not in QUOTE_COLUMNS and column not in HIGH_CARDINALITY_COLUMNS
        ]
    elif spec.feature_profile == "structural_core_geo":
        columns = [
            column
            for column in features.columns
            if column not in QUOTE_COLUMNS
            and column not in HIGH_CARDINALITY_COLUMNS
            and column not in EXTRAPOLATING_TIME_COLUMNS
        ]
    elif spec.feature_profile == "structural_honest_geo":
        columns = [
            column
            for column in features.columns
            if column not in QUOTE_COLUMNS
            and column not in HIGH_CARDINALITY_COLUMNS
            and column not in POST_HOC_CYCLE_COLUMNS
        ]
    else:
        raise ValueError(f"Unknown feature profile: {spec.feature_profile}")
    categories = [column for column in categorical_columns if column in columns]
    return features[columns], categories


def transformed_target(spec: ModelSpec, frame: pd.DataFrame) -> np.ndarray:
    rate = frame["posted_rate"].to_numpy(dtype=float)
    distance = np.maximum(frame["distance"].to_numpy(dtype=float), 1e-6)
    quote = np.maximum(frame["quote_signal"].to_numpy(dtype=float), 1e-6)
    if spec.target_mode == "direct":
        return rate
    if spec.target_mode == "rpm":
        return rate / distance
    if spec.target_mode == "log":
        return np.log(rate)
    if spec.target_mode == "residual_rpm":
        return rate / distance - quote
    if spec.target_mode == "quote_ratio":
        return rate / (distance * quote)
    if spec.target_mode == "log_quote_ratio":
        return np.log(rate / (distance * quote))
    raise ValueError(f"Unknown target mode: {spec.target_mode}")


def inverse_target(spec: ModelSpec, prediction: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    values = np.asarray(prediction, dtype=float)
    distance = np.maximum(frame["distance"].to_numpy(dtype=float), 1e-6)
    quote = np.maximum(frame["quote_signal"].to_numpy(dtype=float), 1e-6)
    if spec.target_mode == "direct":
        rate = values
    elif spec.target_mode == "rpm":
        rate = values * distance
    elif spec.target_mode == "log":
        rate = np.exp(values)
    elif spec.target_mode == "residual_rpm":
        rate = (quote + values) * distance
    elif spec.target_mode == "quote_ratio":
        rate = values * quote * distance
    elif spec.target_mode == "log_quote_ratio":
        rate = np.exp(values) * quote * distance
    else:
        raise ValueError(f"Unknown target mode: {spec.target_mode}")
    return np.clip(rate, 50.0, None)


def recency_weights(spec: ModelSpec, frame: pd.DataFrame) -> np.ndarray | None:
    if spec.recency_half_life_days is None:
        return None
    dates = pd.to_datetime(frame["date"], errors="raise")
    age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    weights = np.power(0.5, age_days / spec.recency_half_life_days)
    return weights / np.mean(weights)


def fit_catboost(
    spec: ModelSpec,
    features: pd.DataFrame,
    raw_frame: pd.DataFrame,
    categorical_columns: list[str],
) -> CatBoostRegressor:
    fit_features = features
    fit_frame = raw_frame
    weights = recency_weights(spec, raw_frame)
    if spec.trim_rpm_quantile > 0.0:
        rpm = raw_frame["posted_rate"].to_numpy(dtype=float) / np.maximum(
            raw_frame["distance"].to_numpy(dtype=float), 1e-6
        )
        lower, upper = np.quantile(rpm, [spec.trim_rpm_quantile, 1.0 - spec.trim_rpm_quantile])
        keep = (rpm >= lower) & (rpm <= upper)
        fit_features = features.loc[keep].reset_index(drop=True)
        fit_frame = raw_frame.loc[keep].reset_index(drop=True)
        if weights is not None:
            weights = weights[keep]
    model = CatBoostRegressor(
        loss_function=spec.loss_function,
        iterations=spec.iterations,
        depth=spec.depth,
        learning_rate=spec.learning_rate,
        l2_leaf_reg=spec.l2_leaf_reg,
        random_strength=spec.random_strength,
        bootstrap_type="Bayesian",
        bagging_temperature=spec.bagging_temperature,
        random_seed=spec.random_seed,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        fit_features,
        transformed_target(spec, fit_frame),
        cat_features=categorical_columns,
        sample_weight=weights,
    )
    return model


def predict_catboost(
    spec: ModelSpec,
    model: CatBoostRegressor,
    features: pd.DataFrame,
    raw_frame: pd.DataFrame,
) -> np.ndarray:
    return inverse_target(spec, model.predict(features), raw_frame)


@dataclass
class QuoteCycleModel:
    """Rejected post-hoc ablation; never used by the final training pipeline."""

    group_medians: dict[tuple[str, int], float]
    equipment_medians: dict[str, float]
    global_median: float

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> QuoteCycleModel:
        data = frame.copy()
        date = pd.to_datetime(data["date"], errors="raise")
        cycle = ((date.dt.month >= 4) & (((date.dt.month - 1) % 3 + 1) <= 2)).astype(int)
        ratio = data["posted_rate"] / np.maximum(data["distance"] * data["quote_signal"], 1e-6)
        # Trim only for estimating robust medians; no training row is removed from learned models.
        lower, upper = ratio.quantile([0.02, 0.98])
        clean = data.loc[ratio.between(lower, upper), ["equipment"]].copy()
        clean["cycle"] = cycle.loc[clean.index]
        clean["ratio"] = ratio.loc[clean.index]
        group = clean.groupby(["equipment", "cycle"], observed=True)["ratio"].median()
        equipment = clean.groupby("equipment", observed=True)["ratio"].median()
        return cls(
            group_medians={(str(a), int(b)): float(v) for (a, b), v in group.items()},
            equipment_medians={str(k): float(v) for k, v in equipment.items()},
            global_median=float(clean["ratio"].median()),
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        date = pd.to_datetime(frame["date"], errors="raise")
        cycle = ((date.dt.month >= 4) & (((date.dt.month - 1) % 3 + 1) <= 2)).astype(int)
        ratios = []
        for equipment, flag in zip(frame["equipment"].astype(str), cycle, strict=True):
            ratios.append(
                self.group_medians.get(
                    (equipment, int(flag)), self.equipment_medians.get(equipment, self.global_median)
                )
            )
        return (
            np.asarray(ratios)
            * frame["quote_signal"].to_numpy(dtype=float)
            * frame["distance"].to_numpy(dtype=float)
        )


FittedModel = CatBoostRegressor | QuoteCycleModel | Any


@dataclass
class RegimeCatBoostModel:
    """Rejected calendar-gated ablation retained for experiment reproducibility."""

    peak_model: CatBoostRegressor


def _cycle_peak_mask(frame: pd.DataFrame) -> np.ndarray:
    month = pd.to_datetime(frame["date"], errors="raise").dt.month
    month_in_quarter = (month - 1) % 3 + 1
    return ((month >= 4) & (month_in_quarter <= 2)).to_numpy()


def fit_regime_catboost(
    spec: ModelSpec,
    features: pd.DataFrame,
    raw_frame: pd.DataFrame,
    categorical_columns: list[str],
) -> RegimeCatBoostModel:
    peak_mask = _cycle_peak_mask(raw_frame)
    if peak_mask.sum() < 500:
        raise ValueError("Not enough peak-regime rows to train the regime expert.")
    peak_features = features.loc[peak_mask].reset_index(drop=True)
    peak_frame = raw_frame.loc[peak_mask].reset_index(drop=True)
    peak_spec = ModelSpec(**{**spec.__dict__, "family": "catboost"})
    peak_model = fit_catboost(peak_spec, peak_features, peak_frame, categorical_columns)
    return RegimeCatBoostModel(peak_model=peak_model)


def predict_regime_catboost(
    spec: ModelSpec,
    model: RegimeCatBoostModel,
    features: pd.DataFrame,
    raw_frame: pd.DataFrame,
) -> np.ndarray:
    peak_mask = _cycle_peak_mask(raw_frame)
    prediction = raw_frame["quote_signal"].to_numpy(dtype=float) * raw_frame["distance"].to_numpy(dtype=float)
    if peak_mask.any():
        peak_features = features.loc[peak_mask].reset_index(drop=True)
        peak_frame = raw_frame.loc[peak_mask].reset_index(drop=True)
        prediction[peak_mask] = predict_catboost(spec, model.peak_model, peak_features, peak_frame)
    return np.clip(prediction, 50.0, None)
