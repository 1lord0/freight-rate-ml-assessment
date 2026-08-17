"""CLI for the quote-neutral August model-selection fold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from freight_rate.shift_evaluation import run_neutral_shift_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", required=True, help="Comma-separated structural model specs.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--iterations", type=int)
    parser.add_argument(
        "--equal-ensemble",
        action="store_true",
        help="Also report the fixed equal average of every requested specification.",
    )
    args = parser.parse_args()
    output = run_neutral_shift_experiment(
        ROOT,
        [name.strip() for name in args.specs.split(",") if name.strip()],
        args.run_name,
        args.iterations,
        args.equal_ensemble,
    )
    print((output / "summary.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
