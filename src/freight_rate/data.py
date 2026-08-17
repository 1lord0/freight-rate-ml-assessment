"""Input loading, schema checks, manifests, and December feature enrichment."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]
VALIDATION_COLUMNS = TRAIN_COLUMNS[:-1]
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


@dataclass(frozen=True)
class DataBundle:
    train: pd.DataFrame
    validation: pd.DataFrame
    template: pd.DataFrame
    december: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _validate_columns(frame: pd.DataFrame, expected: list[str], name: str) -> None:
    if list(frame.columns) != expected:
        raise ValueError(f"{name} columns differ from the official schema: {list(frame.columns)}")


def _validate_load_ids(frame: pd.DataFrame, name: str) -> None:
    if frame["load_id"].isna().any():
        raise ValueError(f"{name} contains missing load_id values.")
    if frame["load_id"].duplicated().any():
        raise ValueError(f"{name} contains duplicate load_id values.")
    if not frame["load_id"].astype(str).str.fullmatch(r"(?:TR|TE)-\d{6}").all():
        raise ValueError(f"{name} contains malformed load_id values.")


def _validate_numeric_input(frame: pd.DataFrame, name: str, has_target: bool) -> None:
    required_finite = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "quote_signal",
    ]
    optional_finite = ["weight", "market_index"]
    if has_target:
        required_finite.append("posted_rate")
    for column in required_finite + optional_finite:
        values = pd.to_numeric(frame[column], errors="coerce")
        if column in required_finite and values.isna().any():
            raise ValueError(f"{name}.{column} must not be missing or non-numeric.")
        present = values.dropna().to_numpy(dtype=float)
        if not np.isfinite(present).all():
            raise ValueError(f"{name}.{column} contains infinite values.")
    if not pd.to_numeric(frame["distance"]).gt(0.0).all():
        raise ValueError(f"{name}.distance must be positive.")
    if not pd.to_numeric(frame["quote_signal"]).gt(0.0).all():
        raise ValueError(f"{name}.quote_signal must be positive.")
    for prefix in ("pickup", "delivery"):
        latitude = pd.to_numeric(frame[f"{prefix}_lat"])
        longitude = pd.to_numeric(frame[f"{prefix}_lon"])
        if not latitude.between(-90.0, 90.0).all() or not longitude.between(-180.0, 180.0).all():
            raise ValueError(f"{name} contains invalid {prefix} coordinates.")
    if frame["equipment"].isna().any() or frame["equipment"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name}.equipment must be present.")


def load_data_bundle(root: str | Path) -> DataBundle:
    base = Path(root)
    train = _read_csv(base / "train-test.csv")
    validation = _read_csv(base / "validation.csv")
    template = _read_csv(base / "validation-predictions-template.csv")
    december = _read_csv(base / "december-chart-inputs.csv")

    _validate_columns(train, TRAIN_COLUMNS, "train")
    _validate_columns(validation, VALIDATION_COLUMNS, "validation")
    _validate_columns(template, ["load_id", "predicted_rate"], "template")
    _validate_columns(december, DECEMBER_COLUMNS, "December")
    _validate_load_ids(train, "train")
    _validate_load_ids(validation, "validation")
    _validate_load_ids(template, "template")

    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Template IDs do not match validation IDs.")
    if set(train["load_id"]) & set(validation["load_id"]):
        raise ValueError("Train and validation load_id values overlap.")
    if train["posted_rate"].isna().any() or (train["posted_rate"] <= 0).any():
        raise ValueError("Training targets must be present and positive.")

    for frame in (train, validation, december):
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")

    _validate_numeric_input(train, "train", has_target=True)
    _validate_numeric_input(validation, "validation", has_target=False)

    if len(validation) != 12_000 or len(template) != 12_000:
        raise ValueError("The official validation and template must each contain 12,000 rows.")
    if len(december) != 31 or december["date"].nunique() != 31:
        raise ValueError("The December scenario must contain 31 unique dates.")
    if train["date"].min() != pd.Timestamp("2025-01-01") or train["date"].max() != pd.Timestamp(
        "2025-10-31"
    ):
        raise ValueError("Training dates must span 2025-01-01 through 2025-10-31.")
    if validation["date"].min() != pd.Timestamp("2025-11-01") or validation[
        "date"
    ].max() != pd.Timestamp("2025-12-31"):
        raise ValueError("Validation dates must span 2025-11-01 through 2025-12-31.")
    expected_december_dates = set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    if set(december["date"]) != expected_december_dates:
        raise ValueError("December scenario must contain one row for every day in December 2025.")
    fixed_values = {
        "pickup": "Lexington",
        "delivery": "Fort Wayne",
        "distance": 360.0,
        "equipment": "Dry Van",
        "weight": 32_000.0,
    }
    for column, expected in fixed_values.items():
        if isinstance(expected, (int, float)):
            matches = np.isclose(pd.to_numeric(december[column]), float(expected))
        else:
            matches = december[column].astype(str).eq(str(expected)).to_numpy()
        if not matches.all():
            raise ValueError(f"December scenario has unexpected {column} values.")

    return DataBundle(train=train, validation=validation, template=template, december=december)


def file_manifest(root: str | Path) -> pd.DataFrame:
    base = Path(root)
    names = [
        "train-test.csv",
        "validation.csv",
        "validation-predictions-template.csv",
        "december-chart-inputs.csv",
        "score.py",
        "freight-rate-ml-assessment.pdf",
    ]
    records: list[dict[str, object]] = []
    for name in names:
        path = base / name
        digest = sha256(path.read_bytes()).hexdigest()
        records.append({"file": name, "bytes": path.stat().st_size, "sha256": digest})
    return pd.DataFrame(records)


def enrich_december_features(
    december: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """Add known covariates to the fixed scenario without using any target values.

    The validation feature file contains the same December dates, so its same-day
    market and quote aggregates are legitimate inference-time covariates.
    """
    result = december.drop(columns=["predicted_rate"], errors="ignore").copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")

    daily = (
        validation.groupby("date", as_index=False)[["market_index", "quote_signal"]]
        .median(numeric_only=True)
        .sort_values("date")
    )
    result = result.merge(daily, on="date", how="left", validate="one_to_one")

    endpoint_rows = []
    for frame in (train, validation):
        endpoint_rows.append(
            frame[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            )
        )
        endpoint_rows.append(
            frame[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            )
        )
    city_coordinates = pd.concat(endpoint_rows, ignore_index=True).groupby("city")[["lat", "lon"]].median()
    result["pickup_lat"] = result["pickup"].map(city_coordinates["lat"])
    result["pickup_lon"] = result["pickup"].map(city_coordinates["lon"])
    result["delivery_lat"] = result["delivery"].map(city_coordinates["lat"])
    result["delivery_lon"] = result["delivery"].map(city_coordinates["lon"])

    required = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "market_index",
        "quote_signal",
    ]
    if result[required].isna().any().any():
        missing = result[required].isna().sum().loc[lambda values: values > 0].to_dict()
        raise ValueError(f"Could not enrich December scenario: {missing}")

    ordered = [column for column in VALIDATION_COLUMNS if column != "load_id"]
    return result[ordered]
