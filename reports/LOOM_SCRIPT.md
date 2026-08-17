# 2–3 Minute Loom Script

## 0:00–0:25 — Problem and data

**Show:** repository README and the data timeline figure.

“I built a freight-rate forecasting pipeline for 48,000 labeled loads from January through October and generated predictions for 12,000 November–December loads. I treated this as a forward-forecasting problem, not a random train/test problem, so every primary validation split respects time.”

## 0:25–0:50 — Data quality and risk

**Show:** data-quality table.

“The main data-quality findings were negative or missing weights, increased missingness in the inference period, 1.4 percent separated label-tail observations, and a meaningful cold-start shift: about 12 percent of validation loads contain one of eight cities never seen in training. Negative weights are repaired with an absolute-value rule plus explicit flags; missing values are fitted inside each fold. Tail rows remain in every primary metric.”

## 0:50–1:25 — Target-free regime discovery

**Show:** quote-regime chart.

“The most important finding is a quote-signal regime change. Using only unlabeled covariates, I measured monthly correlation between quote signal and distance. Historical months separate into strong negative, strong positive, and near-zero regimes. August is the only labeled neutral month. Both November and December are also decisively neutral. Historical target checks confirm that the quote is informative in the strong regimes and uninformative in August; normal or inverted quote formulas produce more than 300 dollars MAE on August. This is why the final estimator excludes every quote-derived feature.”

## 1:25–1:55 — Model and validation

**Show:** model-comparison and error-segment figures.

“The final model predicts rate per mile with CatBoost, using structural distance, weight, equipment, market, generic calendar, and geographic features. I also removed raw high-cardinality city and lane tokens and excluded post-hoc calendar rules. Three seed replicas are averaged with fixed equal weights. On the matched January-through-July to August holdout, the ensemble reaches about 81 dollars MAE and 613 dollars RMSE. On the 4,691 central rows, MAE is about 31 dollars; the remaining error is dominated by 68 extreme label-tail rows. A combined forward-time plus unseen-city stress test reaches about 102 dollars MAE at the official 12 percent coverage.”

## 1:55–2:25 — Code and reproducibility

**Show:** `src/freight_rate/final_training.py`, `configs/final_ensemble.json`, and tests.

“The code enforces schema, numeric ranges, temporal splits, quote invariance, feature exclusions, and one-to-one load-ID alignment. The final config is versioned, and each run records input hashes, package versions, component predictions, and output hashes. The tests and Ruff checks pass in CI even when proprietary input files are absent.”

## 2:25–2:45 — Deliverables

**Show:** official scorer output and December chart.

“The final command trains on all labeled data, writes the exact 12,000-row submission and 31-day December scenario, then runs the unmodified official scorer. The repository includes complete run instructions, the report, prediction files, and this recording outline.”
