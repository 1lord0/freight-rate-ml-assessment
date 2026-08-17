from __future__ import annotations

import numpy as np
import pytest

from freight_rate.shift_evaluation import equal_weight_prediction


def test_equal_weight_prediction_averages_aligned_components() -> None:
    prediction = equal_weight_prediction(
        {
            "seed_a": np.array([100.0, 200.0, 300.0]),
            "seed_b": np.array([110.0, 190.0, 310.0]),
            "seed_c": np.array([90.0, 210.0, 290.0]),
        }
    )

    np.testing.assert_allclose(prediction, np.array([100.0, 200.0, 300.0]))


def test_equal_weight_prediction_rejects_invalid_components() -> None:
    with pytest.raises(ValueError, match="at least two"):
        equal_weight_prediction({"seed_a": np.array([100.0])})
    with pytest.raises(ValueError, match="shape-aligned"):
        equal_weight_prediction(
            {"seed_a": np.array([100.0]), "seed_b": np.array([100.0, 200.0])}
        )
    with pytest.raises(ValueError, match="finite"):
        equal_weight_prediction(
            {"seed_a": np.array([100.0]), "seed_b": np.array([np.inf])}
        )
