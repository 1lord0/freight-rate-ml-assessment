"""Calendar-aware outer validation folds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalFold:
    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


DEFAULT_FOLDS = (
    ("2025-05_to_2025-06", "2025-05-01", "2025-07-01"),
    ("2025-07_to_2025-08", "2025-07-01", "2025-09-01"),
    ("2025-09_to_2025-10", "2025-09-01", "2025-11-01"),
)


def expanding_temporal_folds(
    frame: pd.DataFrame,
    definitions: tuple[tuple[str, str, str], ...] = DEFAULT_FOLDS,
) -> list[tuple[TemporalFold, pd.DataFrame, pd.DataFrame]]:
    if "date" not in frame.columns:
        raise ValueError("Temporal validation requires a date column.")
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    folds: list[tuple[TemporalFold, pd.DataFrame, pd.DataFrame]] = []
    for name, validation_start_text, validation_end_text in definitions:
        validation_start = pd.Timestamp(validation_start_text)
        validation_end_exclusive = pd.Timestamp(validation_end_text)
        train = data.loc[data["date"] < validation_start].copy()
        validation = data.loc[
            (data["date"] >= validation_start) & (data["date"] < validation_end_exclusive)
        ].copy()
        if train.empty or validation.empty:
            raise ValueError(f"Fold {name} is empty.")
        if train["date"].max() >= validation["date"].min():
            raise AssertionError(f"Fold {name} contains temporal overlap.")
        fold = TemporalFold(
            name=name,
            train_start=train["date"].min(),
            train_end=train["date"].max(),
            validation_start=validation["date"].min(),
            validation_end=validation["date"].max(),
        )
        folds.append((fold, train.reset_index(drop=True), validation.reset_index(drop=True)))
    return folds


def city_cold_start_folds(
    frame: pd.DataFrame,
    fold_count: int = 3,
    cities_per_fold: int = 4,
    random_seed: int = 2026,
) -> list[tuple[str, tuple[str, ...], pd.DataFrame, pd.DataFrame]]:
    """Hold out every row touching selected cities to simulate unseen endpoints."""
    cities = np.array(sorted(set(frame["pickup"]) | set(frame["delivery"])), dtype=object)
    required = fold_count * cities_per_fold
    if len(cities) < required:
        raise ValueError("Not enough cities to build disjoint cold-start folds.")
    rng = np.random.default_rng(random_seed)
    shuffled = rng.permutation(cities)
    folds: list[tuple[str, tuple[str, ...], pd.DataFrame, pd.DataFrame]] = []
    for index in range(fold_count):
        held_cities = tuple(
            str(city) for city in shuffled[index * cities_per_fold : (index + 1) * cities_per_fold]
        )
        validation_mask = frame["pickup"].isin(held_cities) | frame["delivery"].isin(held_cities)
        train = frame.loc[~validation_mask].copy().reset_index(drop=True)
        validation = frame.loc[validation_mask].copy().reset_index(drop=True)
        train_cities = set(train["pickup"]) | set(train["delivery"])
        if train_cities & set(held_cities):
            raise AssertionError("Held city leaked into cold-start training rows.")
        folds.append((f"city_holdout_{index + 1}", held_cities, train, validation))
    return folds
