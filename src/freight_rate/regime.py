"""Target-free diagnostics for changes in the supplied quote signal."""

from __future__ import annotations

import pandas as pd


def classify_quote_regime_by_month(
    frame: pd.DataFrame,
    neutral_threshold: float = 0.30,
) -> pd.DataFrame:
    """Classify quote behavior without consulting ``posted_rate``.

    The supplied data has three plainly separated relationships between quote RPM
    and haul distance.  This diagnostic is safe to run on unlabeled inference data:
    a negative correlation is the ordinary quote regime, a positive correlation is
    the inverted regime, and near-zero correlation means the quote is uninformative.
    """
    required = {"date", "distance", "quote_signal"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Quote-regime diagnostic is missing columns: {sorted(missing)}")
    if not 0.0 < neutral_threshold < 1.0:
        raise ValueError("neutral_threshold must be between zero and one.")

    data = frame[list(required)].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["month"] = data["date"].dt.to_period("M").astype(str)
    records: list[dict[str, object]] = []
    for month, group in data.groupby("month", sort=True):
        valid = group[["distance", "quote_signal"]].dropna()
        if len(valid) < 30:
            raise ValueError(f"Month {month} has too few valid rows for a stable diagnostic.")
        correlation = float(valid["quote_signal"].corr(valid["distance"], method="spearman"))
        if abs(correlation) < neutral_threshold:
            regime = "neutral"
        elif correlation < 0.0:
            regime = "normal"
        else:
            regime = "inverted"
        records.append(
            {
                "month": month,
                "rows": len(group),
                "valid_rows": len(valid),
                "quote_distance_spearman": correlation,
                "quote_regime": regime,
            }
        )
    return pd.DataFrame(records)
