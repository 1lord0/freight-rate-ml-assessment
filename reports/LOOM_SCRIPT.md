# Concise Loom Transcript — About 2 Minutes

## 0:00–0:25 — Problem and validation

**Show:** README and validation timeline.

“Hi, I’m Akif Eren. I trained on 48,000 labeled loads from January through October to predict 12,000 November and December loads.

Because this is forecasting, I validated forward in time. The November and December targets are hidden, so I selected August as the closest labeled holdout. My reported result is a holdout estimate, not a hidden-test score.”

## 0:25–0:50 — Main data finding

**Show:** quote-regime figure.

“The key finding is that the quote signal changes by month: useful, reversed, or neutral. November and December show the same target-free neutral pattern as August. Because quote formulas failed on the August holdout, the final model excludes all quote-related features.”

## 0:50–1:25 — Model and results

**Show:** model-comparison and error-analysis figures.

“The final estimate averages three CatBoost models. They predict rate per mile, then multiply by distance. The features cover distance, weight, equipment, market, calendar, and geography.

Training on January through July and validating on August produced 81.21 dollars MAE. On 4,691 typical rows, MAE was about 31 dollars. Sixty-eight unusual label-tail rows dominated RMSE, and I kept them in the reported results.”

## 1:25–1:50 — Robustness and reproducibility

**Show:** cold-start figure, configuration, and tests.

“About 12 percent of validation loads contain a new city. A combined future-time and unseen-city stress test achieved about 102 dollars MAE.

The repository includes time-safe feature fitting, data and ID checks, automated tests, and complete run instructions.”

## 1:50–2:05 — Deliverables

**Show:** scorer output and December chart.

“Finally, the unchanged official scorer verifies the 12,000 predictions and 31-day December scenario. It checks submission validity, not hidden accuracy. The repository includes the report, predictions, source code, and chart. In production, I would monitor drift and retrain as new labels arrive. Thank you.”
