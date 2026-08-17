from pathlib import Path

import numpy as np
import pytest

from freight_rate.data import load_data_bundle
from freight_rate.structural_models import structural_table

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "train-test.csv").is_file(),
    reason="Official assessment data is intentionally not committed.",
)


def test_structural_table_is_quote_and_target_independent() -> None:
    frame = load_data_bundle(ROOT).train.head(30).copy()
    original = structural_table(frame)
    changed = structural_table(
        frame.assign(quote_signal=frame["quote_signal"] * -10_000, posted_rate=1.0)
    )
    assert list(original.columns) == list(changed.columns)
    assert np.allclose(
        original.select_dtypes(include=["number"]),
        changed.select_dtypes(include=["number"]),
        equal_nan=True,
    )
    assert original["equipment"].equals(changed["equipment"])
