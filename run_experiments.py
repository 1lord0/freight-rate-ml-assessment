"""CLI for leakage-safe rolling OOF model comparisons."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from freight_rate.evaluation import run_oof_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--specs",
        default="quote_cycle_rule,cb_rpm_mae,cb_residual_rpm_mae,cb_quote_ratio_mae",
        help="Comma-separated model spec names.",
    )
    parser.add_argument("--run-name")
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    output = run_oof_experiment(
        ROOT,
        [name.strip() for name in args.specs.split(",") if name.strip()],
        run_name=args.run_name,
        iteration_override=args.iterations,
    )
    print(f"Run artifacts: {output}")
    print((output / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
