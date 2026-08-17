# Submission Checklist

## Files to submit

- `validation_predictions.csv` — exactly 12,000 `load_id,predicted_rate` rows
- `reports/Freight_Rate_Assessment_Report.pdf` — validation approach and official December chart
- An accessible GitHub repository containing this tracked project
- A 2–3 minute Loom recording based on `reports/LOOM_SCRIPT.md`

## Publish the repository

Create an empty GitHub repository, then run from this project directory:

```bash
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```

Confirm that the reviewer can open the repository in a signed-out browser. The proprietary assessment inputs, fitted models, caches, and local run directories are excluded by `.gitignore`; the final prediction files, report, configuration, tests, and reproducible source code are included.

## Record the walkthrough

Use `reports/LOOM_SCRIPT.md` and show, in order:

1. the README and validation timeline;
2. data-quality and quote-regime figures;
3. selected model, metrics, and error-tail analysis;
4. configuration, final-training code, and tests;
5. official scorer output and December chart.

## Final verification

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
uv run python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

The hidden November–December targets are not provided, so do not claim a hidden-set score. Present the January–July to August result as the matched quote-neutral holdout estimate.
