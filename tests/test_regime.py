import pandas as pd

from freight_rate.regime import classify_quote_regime_by_month


def test_quote_regime_classifier_uses_only_unlabeled_columns() -> None:
    rows = []
    for month, multiplier in [(1, -1.0), (2, 1.0), (3, 0.0)]:
        for index in range(60):
            distance = 100.0 + index
            quote = multiplier * distance if multiplier else float((index * 17) % 59)
            rows.append(
                {
                    "date": f"2025-{month:02d}-{index % 28 + 1:02d}",
                    "distance": distance,
                    "quote_signal": quote,
                    "posted_rate": -999_999.0,
                }
            )
    result = classify_quote_regime_by_month(pd.DataFrame(rows), neutral_threshold=0.30)
    assert result["quote_regime"].tolist() == ["normal", "inverted", "neutral"]
