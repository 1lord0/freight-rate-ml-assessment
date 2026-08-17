import numpy as np
import pandas as pd

from freight_rate.final_training import _aligned_submission


def test_submission_predictions_are_joined_by_load_id() -> None:
    validation = pd.DataFrame({"load_id": ["TE-2", "TE-1", "TE-3"]})
    template = pd.DataFrame(
        {"load_id": ["TE-1", "TE-2", "TE-3"], "predicted_rate": [np.nan] * 3}
    )
    result = _aligned_submission(template, validation, np.array([200.0, 100.0, 300.0]))
    assert result.to_dict("records") == [
        {"load_id": "TE-1", "predicted_rate": 100.0},
        {"load_id": "TE-2", "predicted_rate": 200.0},
        {"load_id": "TE-3", "predicted_rate": 300.0},
    ]
