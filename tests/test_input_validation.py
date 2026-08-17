import numpy as np
import pandas as pd
import pytest

from freight_rate.data import _validate_numeric_input
from freight_rate.final_training import _aligned_submission


def _valid_row() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pickup_lat": [40.0],
            "pickup_lon": [-80.0],
            "delivery_lat": [41.0],
            "delivery_lon": [-81.0],
            "distance": [100.0],
            "quote_signal": [2.0],
            "weight": [30_000.0],
            "market_index": [1.0],
            "equipment": ["Dry Van"],
        }
    )


def test_numeric_contract_rejects_nonpositive_distance_and_infinity() -> None:
    with pytest.raises(ValueError, match="distance must be positive"):
        _validate_numeric_input(_valid_row().assign(distance=0.0), "test", has_target=False)
    with pytest.raises(ValueError, match="infinite"):
        _validate_numeric_input(_valid_row().assign(pickup_lat=np.inf), "test", has_target=False)


def test_submission_contract_rejects_infinite_prediction() -> None:
    validation = pd.DataFrame({"load_id": ["TE-1"]})
    template = pd.DataFrame({"load_id": ["TE-1"], "predicted_rate": [np.nan]})
    with pytest.raises(ValueError, match="finite"):
        _aligned_submission(template, validation, np.array([np.inf]))
