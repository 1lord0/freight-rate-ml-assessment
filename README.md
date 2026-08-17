# Freight Rate Forecasting Assessment

This repository contains a leakage-controlled freight-rate solution for the Spotter assessment. The selected model predicts rate per mile from structural freight features and deliberately excludes `quote_signal`: an unlabeled covariate diagnostic shows that November and December match the observable neutral regime seen in August, where the quote was historically uninformative.

## Result summary

| Evaluation | Rows | MAE | RMSE | Purpose |
|---|---:|---:|---:|---|
| Clean rolling CatBoost baseline | 28,890 | $129.42 | $635.63 | Three expanding two-month folds |
| Target-free observable regime gate | 28,890 | $84.98 | $625.71 | Three expanding two-month folds |
| Selected honest structural seed ensemble | 4,759 | **$81.21** | **$613.31** | Jan–Jul training, quote-neutral August holdout |
| Selected model, central August labels | 4,691 | **$30.97** | **$44.61** | Excludes only the diagnostic tail segment from this secondary metric |

The official 12,000-row validation targets are not supplied, so no hidden-set score is claimed. All rows—including the 1.4% label-anomaly tail—remain in every primary validation metric.

## Why the final model ignores the quote

The regime detector uses only fields available at inference: monthly Spearman correlation between `quote_signal` and `distance`.

| Observed relationship | Training months | Correlation | Historical quote behavior |
|---|---|---:|---|
| Strong negative | Jan–Mar, Jun, Sep | about -0.76 to -0.79 | Normal |
| Strong positive | Apr–May, Jul, Oct | about +0.77 to +0.79 | Inverted |
| Near zero | Aug | +0.018 | Neutral / uninformative |
| Near zero | **Nov–Dec (unlabeled)** | **+0.018 / +0.011** | **Observable neutral regime; target unknown** |

On the historical neutral month, normal and inverted quote formulas produce roughly $316–317 MAE; the selected quote-independent model produces $81.21 MAE. Convex model selection assigns essentially zero weight to both quote formulas. The inference decision therefore uses no hidden target values.

## Selected model

The final prediction is the equal average of three deterministic CatBoost seeds. Each component:

- predicts `posted_rate / distance`, then converts back to dollars;
- uses MAE loss, depth 6, 900 iterations, and a 0.04 learning rate;
- repairs negative weight signs with an explicit flag and retains missing-value flags;
- uses distance, weight, market, equipment, generic calendar, coordinate, cluster, and coarse geographic features;
- excludes `load_id`, target encodings, target histories, every quote-derived feature, raw high-cardinality city/lane tokens, and post-hoc cycle flags.

Equal seed averaging was fixed before the final Jan–Oct refit. It avoids fitting blend weights on the same holdout used to report the score.

## Validation design

The project separates four questions:

1. Three expanding temporal folds test two-month forward forecasting: Jan–Apr → May–Jun, Jan–Jun → Jul–Aug, and Jan–Aug → Sep–Oct.
2. A target-free regime diagnostic determines whether the quote is normal, inverted, or neutral in each month.
3. Jan–Jul → August is the primary final-model selection fold because August is the only labeled month with the same observable quote-neutral regime as November and December.
4. Two exclusive, target-free held-city folds combine the August forward shift with unseen endpoints. The official validation contains 1,447 rows (12.06%) with one new city and no rows with two new cities.

The target has 677 separated RPM-tail rows (1.41%). They account for most squared error and are weakly predictable from the supplied features. They are never removed from reported primary scores.

## Expected input files

Place these assessment-provided files in the repository root:

```text
train-test.csv
validation.csv
validation-predictions-template.csv
december-chart-inputs.csv
freight-rate-ml-assessment.pdf
score.py
```

Raw assessment data is intentionally excluded from Git. Final predictions are versionable submission artifacts.

## Setup

Python 3.11 or 3.12 is supported. The locked environment is the recommended path:

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
```

Pip is also supported:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
```

## Reproduce the model selection

Run the quote-neutral August backtest for all three selected seeds:

```bash
uv run python run_shift_experiments.py \
  --run-name reproduce_neutral_seed_selection \
  --specs cb_rpm_structural_honest_geo_d6_mae,cb_rpm_structural_honest_geo_d6_seed17,cb_rpm_structural_honest_geo_d6_seed73 \
  --equal-ensemble
```

The runner writes model-level predictions, the exact fixed-weight ensemble row, configurations, input SHA-256 hashes, and metrics under `runs/<run-name>/`.

## Train and export the final submission

```bash
uv run python train_final.py
uv run python score.py \
  --predictions validation_predictions.csv \
  --december-predictions december_predictions.csv
```

This creates:

- `validation_predictions.csv` with exactly `load_id,predicted_rate` and all 12,000 IDs joined by key;
- `december_predictions.csv` with the original seven-column, 31-day fixed scenario;
- a timestamped run directory containing model files, component predictions, hashes, versions, and a manifest;
- `scorer_results/candidate_december.png` from the unmodified official scorer.

## Project map

```text
configs/final_ensemble.json       frozen champion weights and selection score
src/freight_rate/data.py         schema, numeric, ID, date, and scenario contracts
src/freight_rate/features.py     fold-fitted target-independent features
src/freight_rate/modeling.py     CatBoost specifications and target transforms
src/freight_rate/regime.py       target-free quote-regime diagnostic
src/freight_rate/validation.py   temporal and entity holdout construction
src/freight_rate/evaluation.py   OOF metrics and cross-fitted blends
src/freight_rate/final_training.py keyed final export and provenance
tests/                            leakage, alignment, schema, and split tests
```

## Reproducibility and safeguards

- Input hashes and package versions are recorded per final run.
- Preprocessing is fitted inside each validation fold.
- Final CSV rows are aligned through a one-to-one `load_id` merge, never by position.
- All prediction arrays are checked for cardinality, finiteness, and positivity.
- The selected feature profile has tests proving invariance to quote changes and exclusion of post-hoc cycle flags.
- GitHub Actions runs Ruff and the synthetic unit tests even when proprietary assessment inputs are absent.

See `reports/Freight_Rate_Assessment_Report.pdf` for the complete analysis, validation evidence, risk discussion, and official December chart. A concise recording outline is provided in `reports/LOOM_SCRIPT.md`.
