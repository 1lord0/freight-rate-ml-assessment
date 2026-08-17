from pathlib import Path

import pytest

from freight_rate.data import enrich_december_features, load_data_bundle

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "train-test.csv").is_file(),
    reason="Official assessment data is intentionally not committed.",
)


def test_official_inputs_are_consistent() -> None:
    bundle = load_data_bundle(ROOT)
    assert len(bundle.train) == 48_000
    assert len(bundle.validation) == 12_000
    assert len(bundle.template) == 12_000
    assert len(bundle.december) == 31
    assert set(bundle.validation["load_id"]) == set(bundle.template["load_id"])


def test_december_enrichment_is_complete_and_ordered() -> None:
    bundle = load_data_bundle(ROOT)
    enriched = enrich_december_features(bundle.december, bundle.train, bundle.validation)
    assert len(enriched) == 31
    assert enriched["date"].is_monotonic_increasing
    assert not enriched.isna().any().any()
