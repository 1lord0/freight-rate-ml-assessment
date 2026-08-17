"""CLI for the combined August temporal and unseen-city stress test."""

from __future__ import annotations

import argparse
from pathlib import Path

from freight_rate.joint_stress import run_joint_stress_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run-name", default="joint_stress_august_v1")
    parser.add_argument("--iterations", type=int, default=550)
    parser.add_argument("--fold-count", type=int, default=2)
    parser.add_argument("--target-fraction", type=float, default=0.12)
    arguments = parser.parse_args()
    output = run_joint_stress_experiment(
        arguments.root,
        run_name=arguments.run_name,
        iterations=arguments.iterations,
        fold_count=arguments.fold_count,
        target_fraction=arguments.target_fraction,
    )
    print(output)


if __name__ == "__main__":
    main()
