import numpy as np
import pandas as pd

from freight_rate.joint_stress import _honest_profile, build_joint_stress_folds
from freight_rate.modeling import ModelSpec


def _synthetic_temporal_frame() -> pd.DataFrame:
    cities = [f"city_{index:02d}" for index in range(30)]
    dates = pd.date_range("2025-01-01", "2025-08-31", freq="D")
    rows = []
    for index in range(2_400):
        rows.append(
            {
                "load_id": f"TR-{index:06d}",
                "date": dates[index % len(dates)],
                "pickup": cities[index % len(cities)],
                "delivery": cities[(index * 11 + 7) % len(cities)],
                "posted_rate": float(1_000 + index),
            }
        )
    return pd.DataFrame(rows).sort_values(["date", "load_id"]).reset_index(drop=True)


def test_joint_folds_are_temporal_exclusive_target_free_and_unseen() -> None:
    frame = _synthetic_temporal_frame()
    folds_a = build_joint_stress_folds(frame, target_fraction=0.12)
    changed_targets = frame.assign(posted_rate=np.arange(len(frame), dtype=float) * -99_999.0)
    folds_b = build_joint_stress_folds(changed_targets, target_fraction=0.12)

    assert [fold.held_cities for fold in folds_a] == [fold.held_cities for fold in folds_b]
    assert [fold.validation["load_id"].tolist() for fold in folds_a] == [
        fold.validation["load_id"].tolist() for fold in folds_b
    ]
    held_across_folds: set[str] = set()
    validation_ids: set[str] = set()
    for fold in folds_a:
        held = set(fold.held_cities)
        train_endpoints = set(fold.train["pickup"]) | set(fold.train["delivery"])
        assert not held & train_endpoints
        assert not held & held_across_folds
        assert pd.to_datetime(fold.train["date"]).max() < pd.Timestamp("2025-08-01")
        assert pd.to_datetime(fold.validation["date"]).dt.month.eq(8).all()
        touches = fold.validation["pickup"].isin(held) | fold.validation["delivery"].isin(held)
        assert touches.all()
        fold_ids = set(fold.validation["load_id"])
        assert not fold_ids & validation_ids
        assert abs(fold.validation_fraction - 0.12) <= 0.05
        held_across_folds |= held
        validation_ids |= fold_ids


def test_honest_profile_enforces_all_feature_exclusions() -> None:
    features = pd.DataFrame(
        {
            "distance": [100.0],
            "market_index": [2.0],
            "quote_signal": [2.1],
            "quote_rate_proxy": [210.0],
            "is_cycle_peak_month": [1.0],
            "pickup": ["A"],
            "lane": ["A->B"],
            "equipment": ["Dry Van"],
        }
    )
    spec = ModelSpec(
        name="test",
        target_mode="rpm",
        feature_profile="structural_honest_geo",
    )
    selected, categories = _honest_profile(spec, features, ["pickup", "lane", "equipment"])
    assert list(selected.columns) == ["distance", "market_index", "equipment"]
    assert categories == ["equipment"]
