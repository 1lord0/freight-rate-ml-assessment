from pathlib import Path

import pytest

from freight_rate.data import load_data_bundle
from freight_rate.validation import city_cold_start_folds, expanding_temporal_folds

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "train-test.csv").is_file(),
    reason="Official assessment data is intentionally not committed.",
)


def test_temporal_folds_have_no_overlap() -> None:
    bundle = load_data_bundle(ROOT)
    for _, train, validation in expanding_temporal_folds(bundle.train):
        assert train["date"].max() < validation["date"].min()
        assert not (set(train["load_id"]) & set(validation["load_id"]))


def test_city_holdout_is_genuinely_unseen() -> None:
    bundle = load_data_bundle(ROOT)
    for _, held_cities, train, validation in city_cold_start_folds(bundle.train):
        train_cities = set(train["pickup"]) | set(train["delivery"])
        assert not (set(held_cities) & train_cities)
        assert validation["pickup"].isin(held_cities).any() or validation["delivery"].isin(held_cities).any()
