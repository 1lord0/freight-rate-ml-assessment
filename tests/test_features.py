from pathlib import Path

import numpy as np
import pytest

from freight_rate.data import load_data_bundle
from freight_rate.features import FeatureTransformer
from freight_rate.modeling import (
    DEFAULT_SPECS,
    POST_HOC_CYCLE_COLUMNS,
    QUOTE_COLUMNS,
    select_feature_profile,
)

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "train-test.csv").is_file(),
    reason="Official assessment data is intentionally not committed.",
)


def test_features_do_not_include_identifiers_or_target() -> None:
    bundle = load_data_bundle(ROOT)
    transformer = FeatureTransformer()
    features = transformer.fit_transform(bundle.train.head(2_000))
    assert "load_id" not in features
    assert "posted_rate" not in features
    assert "date" not in features
    assert len(features) == 2_000
    assert np.isfinite(features.drop(columns=transformer.categorical_columns).to_numpy()).all()


def test_negative_weight_is_repaired_with_flag() -> None:
    bundle = load_data_bundle(ROOT)
    sample = bundle.train.head(100).copy()
    sample.loc[sample.index[0], "weight"] = -12_345.0
    transformer = FeatureTransformer()
    features = transformer.fit_transform(sample)
    assert features.loc[0, "weight"] == 12_345.0
    assert features.loc[0, "weight_was_negative"] == 1.0


def test_structural_profile_is_invariant_to_quote_signal() -> None:
    frame = load_data_bundle(ROOT).train.head(500).copy()
    transformer = FeatureTransformer()
    transformer.fit(frame)
    original = transformer.transform(frame)
    perturbed = transformer.transform(frame.assign(quote_signal=frame["quote_signal"] * -99.0))
    spec = DEFAULT_SPECS["cb_rpm_structural_geo_mae"]
    original_selected, _ = select_feature_profile(
        spec, original, transformer.categorical_columns
    )
    perturbed_selected, _ = select_feature_profile(
        spec, perturbed, transformer.categorical_columns
    )
    assert original_selected.equals(perturbed_selected)


def test_honest_final_profile_excludes_discovered_cycle_and_quote_features() -> None:
    frame = load_data_bundle(ROOT).train.head(500).copy()
    transformer = FeatureTransformer()
    features = transformer.fit_transform(frame)
    spec = DEFAULT_SPECS["cb_rpm_structural_honest_geo_d6_mae"]
    selected, _ = select_feature_profile(spec, features, transformer.categorical_columns)
    assert not (set(selected) & QUOTE_COLUMNS)
    assert not (set(selected) & POST_HOC_CYCLE_COLUMNS)
