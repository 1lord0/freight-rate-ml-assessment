"""Target-independent, fold-fitted feature engineering."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.cluster import KMeans

EARTH_RADIUS_MILES = 3958.7613


def _haversine(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> np.ndarray:
    phi1 = np.radians(lat1.astype(float).to_numpy())
    phi2 = np.radians(lat2.astype(float).to_numpy())
    dphi = phi2 - phi1
    dlambda = np.radians(lon2.astype(float).to_numpy() - lon1.astype(float).to_numpy())
    value = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return EARTH_RADIUS_MILES * 2.0 * np.arctan2(np.sqrt(value), np.sqrt(np.maximum(1.0 - value, 0.0)))


@dataclass
class FeatureTransformer:
    equipment_weight_medians: dict[str, float] = field(default_factory=dict)
    global_weight_median: float = 0.0
    global_market_median: float = 0.0
    global_quote_median: float = 0.0
    frequency_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    numeric_fill_values: dict[str, float] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    coordinate_kmeans: KMeans | None = None
    fitted: bool = False

    def fit(self, frame: pd.DataFrame) -> FeatureTransformer:
        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"], errors="raise")
        data["weight"] = pd.to_numeric(data["weight"], errors="coerce").abs()
        self.equipment_weight_medians = (
            data.groupby("equipment", observed=True)["weight"].median().astype(float).to_dict()
        )
        self.global_weight_median = float(data["weight"].median())
        self.global_market_median = float(data["market_index"].median())
        self.global_quote_median = float(data["quote_signal"].median())

        lane = data["pickup"].astype(str) + "->" + data["delivery"].astype(str)
        reverse_lane = data["delivery"].astype(str) + "->" + data["pickup"].astype(str)
        self.frequency_maps = {
            "pickup": data["pickup"].astype(str).value_counts().to_dict(),
            "delivery": data["delivery"].astype(str).value_counts().to_dict(),
            "lane": lane.value_counts().to_dict(),
            "reverse_lane": reverse_lane.value_counts().to_dict(),
        }
        endpoint_coordinates = pd.concat(
            [
                data[["pickup_lat", "pickup_lon"]].rename(columns={"pickup_lat": "lat", "pickup_lon": "lon"}),
                data[["delivery_lat", "delivery_lon"]].rename(
                    columns={"delivery_lat": "lat", "delivery_lon": "lon"}
                ),
            ],
            ignore_index=True,
        ).drop_duplicates()
        cluster_count = min(12, len(endpoint_coordinates))
        self.coordinate_kmeans = KMeans(
            n_clusters=cluster_count,
            n_init=20,
            random_state=2026,
        ).fit(endpoint_coordinates[["lat", "lon"]].to_numpy(dtype=float))

        engineered = self._engineer(data)
        self.categorical_columns = [
            column for column in engineered.columns if not is_numeric_dtype(engineered[column])
        ]
        numeric_columns = [column for column in engineered.columns if column not in self.categorical_columns]
        self.numeric_fill_values = {
            column: float(engineered[column].median()) if engineered[column].notna().any() else 0.0
            for column in numeric_columns
        }
        self.feature_columns = list(engineered.columns)
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("FeatureTransformer must be fitted before transform.")
        engineered = self._engineer(frame.copy())
        for column in self.feature_columns:
            if column not in engineered.columns:
                engineered[column] = "__MISSING__" if column in self.categorical_columns else 0.0
        engineered = engineered[self.feature_columns]
        for column in self.categorical_columns:
            engineered[column] = engineered[column].fillna("__MISSING__").astype(str)
        for column, fill_value in self.numeric_fill_values.items():
            engineered[column] = (
                pd.to_numeric(engineered[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(fill_value)
            )
        return engineered

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def _engineer(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = frame.copy()
        data["date"] = pd.to_datetime(data["date"], errors="raise")
        raw_weight = pd.to_numeric(data["weight"], errors="coerce")
        data["weight_missing"] = raw_weight.isna().astype(float)
        data["weight_was_negative"] = (raw_weight < 0.0).astype(float)
        data["weight_at_cap"] = (raw_weight.abs() >= 47_500.0).astype(float)
        data["weight"] = raw_weight.abs()
        data["market_index_missing"] = data["market_index"].isna().astype(float)
        data["quote_signal_missing"] = data["quote_signal"].isna().astype(float)

        data["weight"] = (
            data["weight"]
            .fillna(data["equipment"].map(self.equipment_weight_medians))
            .fillna(self.global_weight_median)
        )
        for column, fallback in [
            ("market_index", self.global_market_median),
            ("quote_signal", self.global_quote_median),
        ]:
            same_day = data.groupby("date", observed=True)[column].transform("median")
            data[column] = data[column].fillna(same_day).fillna(fallback)

        date = data["date"]
        data["month"] = date.dt.month.astype(float)
        data["day_of_month"] = date.dt.day.astype(float)
        data["day_of_week"] = date.dt.dayofweek.astype(float)
        data["day_of_year"] = date.dt.dayofyear.astype(float)
        data["week_of_year"] = date.dt.isocalendar().week.astype(float)
        data["quarter"] = date.dt.quarter.astype(float)
        data["month_in_quarter"] = ((date.dt.month - 1) % 3 + 1).astype(float)
        data["is_weekend"] = (date.dt.dayofweek >= 5).astype(float)
        data["is_month_start"] = date.dt.is_month_start.astype(float)
        data["is_month_end"] = date.dt.is_month_end.astype(float)
        data["sin_dow"] = np.sin(2.0 * np.pi * data["day_of_week"] / 7.0)
        data["cos_dow"] = np.cos(2.0 * np.pi * data["day_of_week"] / 7.0)
        data["sin_doy"] = np.sin(2.0 * np.pi * data["day_of_year"] / 365.25)
        data["cos_doy"] = np.cos(2.0 * np.pi * data["day_of_year"] / 365.25)
        data["sin_month"] = np.sin(2.0 * np.pi * data["month"] / 12.0)
        data["cos_month"] = np.cos(2.0 * np.pi * data["month"] / 12.0)

        # Experimental post-hoc calendar hypothesis retained for rejected-ablation
        # reproducibility. The selected ``structural_honest_geo`` profile explicitly
        # excludes these columns, so they cannot enter the final estimator.
        data["is_cycle_peak_month"] = ((data["month"] >= 4.0) & (data["month_in_quarter"] <= 2.0)).astype(
            float
        )
        data["is_cycle_reset_month"] = (data["month_in_quarter"] == 3.0).astype(float)
        data["flatbed_cycle_peak"] = (data["equipment"] == "Flatbed").astype(float) * data[
            "is_cycle_peak_month"
        ]
        data["reefer_cycle_peak"] = (data["equipment"] == "Reefer").astype(float) * data[
            "is_cycle_peak_month"
        ]

        holidays = pd.to_datetime(
            ["2025-01-01", "2025-05-26", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25"]
        )
        day_values = date.to_numpy(dtype="datetime64[D]")[:, None]
        holiday_values = holidays.to_numpy(dtype="datetime64[D]")[None, :]
        signed_days = (holiday_values - day_values).astype("timedelta64[D]").astype(float)
        future_days = np.where(signed_days >= 0, signed_days, np.inf)
        past_days = np.where(signed_days <= 0, -signed_days, np.inf)
        data["days_to_next_holiday"] = np.min(future_days, axis=1)
        data["days_since_last_holiday"] = np.min(past_days, axis=1)
        data["days_to_next_holiday"] = data["days_to_next_holiday"].replace(np.inf, 365.0)
        data["days_since_last_holiday"] = data["days_since_last_holiday"].replace(np.inf, 365.0)
        data["pre_holiday_7d"] = (data["days_to_next_holiday"] <= 7).astype(float)
        data["post_holiday_3d"] = (data["days_since_last_holiday"] <= 3).astype(float)

        data["haversine_distance"] = _haversine(
            data["pickup_lat"], data["pickup_lon"], data["delivery_lat"], data["delivery_lon"]
        )
        data["lat_delta"] = data["delivery_lat"] - data["pickup_lat"]
        data["lon_delta"] = data["delivery_lon"] - data["pickup_lon"]
        data["abs_lat_delta"] = data["lat_delta"].abs()
        data["abs_lon_delta"] = data["lon_delta"].abs()
        bearing = np.arctan2(data["lon_delta"], data["lat_delta"])
        data["bearing_sin"] = np.sin(bearing)
        data["bearing_cos"] = np.cos(bearing)
        data["circuity"] = data["distance"] / np.maximum(data["haversine_distance"], 1.0)
        data["distance_minus_haversine"] = data["distance"] - data["haversine_distance"]
        if self.coordinate_kmeans is not None:
            pickup_coordinates = data[["pickup_lat", "pickup_lon"]].to_numpy(dtype=float)
            delivery_coordinates = data[["delivery_lat", "delivery_lon"]].to_numpy(dtype=float)
            pickup_distances = self.coordinate_kmeans.transform(pickup_coordinates)
            delivery_distances = self.coordinate_kmeans.transform(delivery_coordinates)
            data["pickup_cluster"] = self.coordinate_kmeans.predict(pickup_coordinates).astype(str)
            data["delivery_cluster"] = self.coordinate_kmeans.predict(delivery_coordinates).astype(str)
            data["pickup_cluster_distance"] = pickup_distances.min(axis=1)
            data["delivery_cluster_distance"] = delivery_distances.min(axis=1)
            data["cluster_lane"] = data["pickup_cluster"] + "->" + data["delivery_cluster"]

        data["log_distance"] = np.log1p(np.maximum(data["distance"], 0.0))
        data["sqrt_distance"] = np.sqrt(np.maximum(data["distance"], 0.0))
        data["log_weight"] = np.log1p(np.maximum(data["weight"], 0.0))
        data["ton_miles"] = data["weight"] * data["distance"] / 1000.0
        data["weight_per_mile"] = data["weight"] / np.maximum(data["distance"], 1.0)
        data["quote_rate_proxy"] = data["quote_signal"] * data["distance"]
        data["market_rate_proxy"] = data["market_index"] * data["distance"]
        data["market_quote_product"] = data["market_index"] * data["quote_signal"]
        data["quote_market_ratio"] = data["quote_signal"] / np.maximum(data["market_index"], 1e-4)
        data["distance_market_quote"] = data["distance"] * data["market_index"] * data["quote_signal"]

        pickup = data["pickup"].astype(str)
        delivery = data["delivery"].astype(str)
        equipment = data["equipment"].astype(str)
        data["lane"] = pickup + "->" + delivery
        data["reverse_lane"] = delivery + "->" + pickup
        data["pickup_region"] = (
            data["pickup_lat"].round(0).astype(str) + "_" + data["pickup_lon"].round(0).astype(str)
        )
        data["delivery_region"] = (
            data["delivery_lat"].round(0).astype(str) + "_" + data["delivery_lon"].round(0).astype(str)
        )
        data["region_lane"] = data["pickup_region"] + "->" + data["delivery_region"]
        data["month_cat"] = date.dt.month.astype(str)
        data["month_phase_cat"] = data["month_in_quarter"].astype(int).astype(str)
        data["day_of_week_cat"] = date.dt.dayofweek.astype(str)
        data["equipment_month"] = equipment + "_" + data["month_cat"]
        data["equipment_cycle"] = equipment + "_" + data["is_cycle_peak_month"].astype(int).astype(str)
        data["pickup_equipment"] = pickup + "_" + equipment
        data["delivery_equipment"] = delivery + "_" + equipment

        lane = data["lane"]
        reverse_lane = data["reverse_lane"]
        for name, values in {
            "pickup": pickup,
            "delivery": delivery,
            "lane": lane,
            "reverse_lane": reverse_lane,
        }.items():
            counts = values.map(self.frequency_maps.get(name, {})).fillna(0.0).astype(float)
            data[f"{name}_frequency"] = counts
            data[f"log_{name}_frequency"] = np.log1p(counts)
            data[f"{name}_unseen"] = (counts == 0.0).astype(float)

        excluded = {"load_id", "date", "posted_rate", "predicted_rate"}
        return data[[column for column in data.columns if column not in excluded]].reset_index(drop=True)
