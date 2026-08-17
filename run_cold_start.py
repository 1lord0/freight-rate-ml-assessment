"""CLI for the deterministic unseen-city stress test."""

from __future__ import annotations

import argparse
from pathlib import Path

from freight_rate.cold_start import (
    run_cold_start_experiment,
    run_quote_neutral_cold_start_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run-name", default="cold_start_v1")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--fold-count", type=int, default=3)
    parser.add_argument("--target-fraction", type=float, default=0.12)
    parser.add_argument(
        "--quote-neutral",
        action="store_true",
        help="Run only structural CatBoost and ExtraTrees without quote-derived columns.",
    )
    parser.add_argument("--extra-trees-estimators", type=int, default=300)
    arguments = parser.parse_args()
    if arguments.quote_neutral:
        output = run_quote_neutral_cold_start_experiment(
            arguments.root,
            run_name=arguments.run_name,
            catboost_iterations=arguments.iterations,
            extra_trees_estimators=arguments.extra_trees_estimators,
            fold_count=arguments.fold_count,
            target_fraction=arguments.target_fraction,
        )
    else:
        output = run_cold_start_experiment(
            arguments.root,
            run_name=arguments.run_name,
            iterations=arguments.iterations,
            fold_count=arguments.fold_count,
            target_fraction=arguments.target_fraction,
        )
    print(output)


if __name__ == "__main__":
    main()
