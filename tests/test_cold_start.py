import pandas as pd

from freight_rate.cold_start import _structural_geo_profile, balanced_city_holdout_folds
from freight_rate.modeling import ModelSpec, select_feature_profile


def _synthetic_city_frame() -> pd.DataFrame:
    cities = [f"city_{index:02d}" for index in range(20)]
    rows = []
    for index in range(400):
        rows.append(
            {
                "load_id": f"load_{index:04d}",
                "pickup": cities[index % len(cities)],
                "delivery": cities[(index * 7 + 3) % len(cities)],
                "posted_rate": float(1_000 + index),
            }
        )
    return pd.DataFrame(rows)


def test_balanced_city_folds_are_deterministic_disjoint_and_target_free() -> None:
    frame = _synthetic_city_frame()
    folds_a = balanced_city_holdout_folds(frame, target_fraction=0.20, random_seed=13)
    changed_target = frame.assign(posted_rate=frame["posted_rate"] * -999.0)
    folds_b = balanced_city_holdout_folds(changed_target, target_fraction=0.20, random_seed=13)

    assert [fold.held_cities for fold in folds_a] == [fold.held_cities for fold in folds_b]
    all_held: set[str] = set()
    for fold in folds_a:
        held = set(fold.held_cities)
        train_endpoints = set(fold.train["pickup"]) | set(fold.train["delivery"])
        assert not held & train_endpoints
        assert not held & all_held
        touches_held = fold.validation["pickup"].isin(held) | fold.validation["delivery"].isin(held)
        assert touches_held.all()
        assert 0.10 <= fold.validation_fraction <= 0.30
        all_held |= held


def test_every_validation_row_touches_a_held_city() -> None:
    folds = balanced_city_holdout_folds(_synthetic_city_frame(), target_fraction=0.20)
    validation_ids: list[str] = []
    for fold in folds:
        held = set(fold.held_cities)
        touches_held = fold.validation["pickup"].isin(held) | fold.validation["delivery"].isin(held)
        assert touches_held.all()
        validation_ids.extend(fold.validation["load_id"].tolist())
    assert len(validation_ids) == len(set(validation_ids))


def test_structural_geo_profile_removes_all_quote_features() -> None:
    features = pd.DataFrame(
        {
            "distance": [100.0],
            "quote_signal": [2.1],
            "quote_signal_missing": [0.0],
            "quote_rate_proxy": [210.0],
            "market_quote_product": [4.2],
            "distance_market_quote": [420.0],
            "equipment": ["Dry Van"],
            "pickup": ["A"],
        }
    )
    selected, categories = _structural_geo_profile(features, ["equipment", "pickup"])
    assert list(selected.columns) == ["distance", "equipment"]
    assert categories == ["equipment"]

    geo_spec = ModelSpec(name="test", target_mode="rpm", feature_profile="geo")
    ordinary_geo, _ = select_feature_profile(geo_spec, features, ["equipment", "pickup"])
    assert "quote_signal" in ordinary_geo.columns
