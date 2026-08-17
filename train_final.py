"""CLI entrypoint for training and exporting the selected final ensemble."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from freight_rate.final_training import train_final_ensemble


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/final_ensemble.json")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    output = train_final_ensemble(ROOT, ROOT / args.config, args.run_name)
    print(f"Final artifacts: {output}")
    print(f"Submission: {ROOT / 'validation_predictions.csv'}")
    print(f"December: {ROOT / 'december_predictions.csv'}")


if __name__ == "__main__":
    main()
