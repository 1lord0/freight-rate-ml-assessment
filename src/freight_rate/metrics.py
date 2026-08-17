"""Regression metrics and error-slice helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    absolute_error = np.abs(actual - predicted)
    denominator = np.maximum(np.abs(actual), 1e-6)
    return {
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "mape": float(np.mean(absolute_error / denominator) * 100.0),
        "wape": float(absolute_error.sum() / np.maximum(np.abs(actual).sum(), 1e-6) * 100.0),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(np.mean(predicted - actual)),
        "median_ae": float(np.median(absolute_error)),
        "p90_ae": float(np.quantile(absolute_error, 0.90)),
        "p95_ae": float(np.quantile(absolute_error, 0.95)),
        "within_100": float(np.mean(absolute_error <= 100.0) * 100.0),
        "within_10pct": float(np.mean(absolute_error <= 0.10 * denominator) * 100.0),
    }
