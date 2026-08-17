"""Build reproducible, presentation-ready figures and tables for the assessment report.

The script performs no model fitting. It only reads assessment inputs and trusted
experiment artifacts, recomputes displayed aggregates, and writes report assets.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import minimize

from freight_rate.regime import classify_quote_regime_by_month

NAVY = "#17365D"
BLUE = "#2F6FA3"
ORANGE = "#F47A38"
TEAL = "#2A8C82"
RED = "#B84A4A"
GOLD = "#D5A021"
INK = "#1F2933"
MID_GRAY = "#7B8794"
LIGHT_GRAY = "#E8EDF2"
PALE_BLUE = "#EAF2F8"
WHITE = "#FFFFFF"

LOW_RPM_CUTOFF = 1.4
HIGH_RPM_CUTOFF = 3.8
EXPECTED_TRAIN_ROWS = 48_000
EXPECTED_VALIDATION_ROWS = 12_000
EXPECTED_AUGUST_ROWS = 4_759


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root containing the assessment inputs and runs directory.",
    )
    return parser.parse_args()


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "axes.edgecolor": "#C7D0D9",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": LIGHT_GRAY,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def _save_figure(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path, dpi=320, bbox_inches="tight", facecolor=WHITE)
    plt.close(figure)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing report source files: {missing}")


def _regression_metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - actual
    absolute_error = np.abs(error)
    return {
        "mae": float(np.mean(absolute_error)),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "bias": float(np.mean(error)),
        "median_ae": float(np.median(absolute_error)),
        "p90_ae": float(np.quantile(absolute_error, 0.90)),
    }


def build_quote_regime_assets(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    figures: Path,
    tables: Path,
) -> pd.DataFrame:
    train_result = classify_quote_regime_by_month(train).assign(dataset_role="Labeled train")
    validation_result = classify_quote_regime_by_month(validation).assign(
        dataset_role="Unlabeled inference"
    )
    result = pd.concat([train_result, validation_result], ignore_index=True)
    retrospective = train[["date", "distance", "quote_signal", "posted_rate"]].copy()
    retrospective["month"] = (
        pd.to_datetime(retrospective["date"], errors="raise").dt.to_period("M").astype(str)
    )
    retrospective["actual_rpm"] = retrospective["posted_rate"] / retrospective["distance"]
    target_alignment = retrospective.groupby("month", sort=True).apply(
        lambda group: group["quote_signal"].corr(group["actual_rpm"], method="spearman"),
        include_groups=False,
    )
    result["quote_actual_rpm_spearman"] = result["month"].map(target_alignment)
    result["gate_uses_target"] = False
    result["target_metric_role"] = np.where(
        result["quote_actual_rpm_spearman"].notna(),
        "retrospective validation only",
        "unavailable (unlabeled)",
    )
    result.to_csv(tables / "quote_regime_by_month.csv", index=False)

    regime_color = {"normal": BLUE, "inverted": ORANGE, "neutral": TEAL}
    x = np.arange(len(result))
    colors = result["quote_regime"].map(regime_color).tolist()
    figure, axis = plt.subplots(figsize=(12.6, 5.6))
    bars = axis.bar(x, result["quote_distance_spearman"], width=0.68, color=colors)
    for index, bar in enumerate(bars):
        if result.loc[index, "dataset_role"] == "Unlabeled inference":
            bar.set_hatch("///")
            bar.set_edgecolor(NAVY)
            bar.set_linewidth(1.2)
        value = float(result.loc[index, "quote_distance_spearman"])
        vertical_alignment = "bottom" if value >= 0 else "top"
        offset = 0.045 if value >= 0 else -0.045
        axis.text(
            index,
            value + offset,
            f"{value:+.2f}",
            ha="center",
            va=vertical_alignment,
            fontsize=8.5,
            fontweight="bold" if result.loc[index, "quote_regime"] == "neutral" else "normal",
        )
    historical = result["quote_actual_rpm_spearman"].notna()
    axis.plot(
        x[historical],
        result.loc[historical, "quote_actual_rpm_spearman"],
        color=INK,
        marker="D",
        markersize=4.8,
        linewidth=1.1,
        linestyle=":",
        zorder=4,
    )
    axis.axhspan(-0.30, 0.30, color=TEAL, alpha=0.08, zorder=0)
    axis.axhline(0.0, color=INK, linewidth=0.9)
    axis.axhline(0.30, color=MID_GRAY, linewidth=0.9, linestyle="--")
    axis.axhline(-0.30, color=MID_GRAY, linewidth=0.9, linestyle="--")
    axis.axvline(9.5, color=NAVY, linewidth=1.1, linestyle=":")
    axis.text(10.5, 0.92, "UNLABELED", ha="center", va="top", color=NAVY, fontsize=9)
    figure.suptitle(
        "An observable-only signal detects the November–December regime shift",
        x=0.05,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    axis.set_title(
        "Bars drive the gate without posted_rate; diamonds retrospectively confirm target behavior on labeled months",
        loc="left",
        color=MID_GRAY,
        fontsize=10,
        fontweight="normal",
        pad=12,
    )
    axis.set_ylabel("Spearman correlation (ρ)")
    axis.set_xlabel("Month in 2025")
    axis.set_xticks(x, [pd.Period(month).strftime("%b") for month in result["month"]])
    axis.set_ylim(-1.03, 1.03)
    axis.set_yticks(np.arange(-1.0, 1.01, 0.25))
    axis.grid(axis="y")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        handles=[
            Patch(facecolor=BLUE, label="Normal (ρ < −0.30)"),
            Patch(facecolor=ORANGE, label="Inverted (ρ > +0.30)"),
            Patch(facecolor=TEAL, label="Neutral (|ρ| < 0.30)"),
            Patch(facecolor=WHITE, edgecolor=NAVY, hatch="///", label="Unlabeled inference"),
            Line2D(
                [0],
                [0],
                color=INK,
                marker="D",
                linestyle=":",
                label="Historical corr(quote, actual RPM)",
            ),
        ],
        loc="lower left",
        ncol=3,
        bbox_to_anchor=(0.0, -0.36),
    )
    figure.subplots_adjust(bottom=0.29, top=0.82)
    _save_figure(figure, figures / "quote_regime_by_month.png")
    return result


def _paired_rank_bootstrap_ci(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    repetitions: int = 1_200,
) -> tuple[float, float]:
    """Approximate a Spearman interval by bootstrapping full-sample ranks in pairs."""
    left_rank = pd.Series(left).rank(method="average").to_numpy(dtype=float)
    right_rank = pd.Series(right).rank(method="average").to_numpy(dtype=float)
    estimates: list[np.ndarray] = []
    batch_size = 80
    for start in range(0, repetitions, batch_size):
        batch = min(batch_size, repetitions - start)
        indices = rng.integers(0, len(left_rank), size=(batch, len(left_rank)))
        sampled_left = left_rank[indices]
        sampled_right = right_rank[indices]
        sampled_left -= sampled_left.mean(axis=1, keepdims=True)
        sampled_right -= sampled_right.mean(axis=1, keepdims=True)
        numerator = np.sum(sampled_left * sampled_right, axis=1)
        denominator = np.sqrt(
            np.sum(np.square(sampled_left), axis=1)
            * np.sum(np.square(sampled_right), axis=1)
        )
        estimates.append(numerator / denominator)
    lower, upper = np.quantile(np.concatenate(estimates), [0.025, 0.975])
    return float(lower), float(upper)


def build_quote_neutrality_assets(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    figures: Path,
    tables: Path,
) -> pd.DataFrame:
    train_dates = pd.to_datetime(train["date"], errors="raise")
    validation_dates = pd.to_datetime(validation["date"], errors="raise")
    months = [
        ("Aug · labeled analogue", train.loc[train_dates.dt.month == 8]),
        ("Nov · unlabeled", validation.loc[validation_dates.dt.month == 11]),
        ("Dec · unlabeled", validation.loc[validation_dates.dt.month == 12]),
    ]
    rng = np.random.default_rng(20260817)
    records: list[dict[str, object]] = []
    for month_label, month_frame in months:
        for equipment, group in month_frame.groupby("equipment", sort=True, observed=True):
            rho = float(group["quote_signal"].corr(group["distance"], method="spearman"))
            bootstrap_low, bootstrap_high = _paired_rank_bootstrap_ci(
                group["quote_signal"].to_numpy(dtype=float),
                group["distance"].to_numpy(dtype=float),
                rng,
            )
            null_half_width = float(np.tanh(1.96 / np.sqrt(len(group) - 3)))
            records.append(
                {
                    "month_scope": month_label,
                    "equipment": equipment,
                    "rows": len(group),
                    "quote_distance_spearman": rho,
                    "bootstrap_95_low": bootstrap_low,
                    "bootstrap_95_high": bootstrap_high,
                    "approx_null_95_low": -null_half_width,
                    "approx_null_95_high": null_half_width,
                    "target_used": False,
                    "bootstrap_repetitions": 1_200,
                }
            )
    result = pd.DataFrame(records)
    result.to_csv(tables / "quote_neutrality_by_equipment.csv", index=False)

    row_labels = [
        f"{row.month_scope} · {row.equipment} (n={row.rows:,})"
        for row in result.itertuples(index=False)
    ]
    y = np.arange(len(result))[::-1]
    figure, axis = plt.subplots(figsize=(11.8, 6.3))
    for position, row in zip(y, result.itertuples(index=False), strict=True):
        axis.plot(
            [row.approx_null_95_low, row.approx_null_95_high],
            [position, position],
            color=LIGHT_GRAY,
            linewidth=7,
            solid_capstyle="butt",
            zorder=1,
        )
        axis.errorbar(
            row.quote_distance_spearman,
            position,
            xerr=[
                [row.quote_distance_spearman - row.bootstrap_95_low],
                [row.bootstrap_95_high - row.quote_distance_spearman],
            ],
            fmt="o",
            color=TEAL,
            ecolor=NAVY,
            elinewidth=1.5,
            capsize=3,
            markersize=5.5,
            zorder=3,
        )
        axis.text(
            0.092,
            position,
            f"ρ={row.quote_distance_spearman:+.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
        )
    axis.axvline(0.0, color=INK, linewidth=1.0)
    axis.axvline(-0.30, color=MID_GRAY, linewidth=0.9, linestyle="--")
    axis.axvline(0.30, color=MID_GRAY, linewidth=0.9, linestyle="--")
    axis.set_yticks(y, row_labels)
    axis.set_xlim(-0.34, 0.34)
    axis.set_xlabel("Spearman corr(quote_signal, distance)")
    figure.suptitle(
        "Every equipment stratum stays inside the neutral gate—not only the aggregate",
        x=0.34,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    axis.set_title(
        "Points show target-free correlations; whiskers are fixed-seed paired-rank bootstrap 95% intervals",
        loc="left",
        color=MID_GRAY,
        fontsize=10,
        fontweight="normal",
        pad=12,
    )
    axis.grid(axis="x")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(
        handles=[
            Line2D([0], [0], color=NAVY, marker="o", label="Observed ρ + bootstrap 95% CI"),
            Line2D([0], [0], color=LIGHT_GRAY, linewidth=7, label="Approximate 95% null range"),
        ],
        loc="lower left",
        ncol=2,
        bbox_to_anchor=(0.0, -0.19),
    )
    figure.subplots_adjust(left=0.34, right=0.94, top=0.81, bottom=0.18)
    _save_figure(figure, figures / "quote_neutrality_by_equipment.png")
    return result


def _period_rows(frame: pd.DataFrame, start: str, end: str) -> int:
    dates = pd.to_datetime(frame["date"], errors="raise")
    return int(dates.between(pd.Timestamp(start), pd.Timestamp(end)).sum())


def build_validation_timeline(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    figures: Path,
    tables: Path,
) -> pd.DataFrame:
    specifications = [
        (
            "Rolling fold 1",
            "2025-01-01",
            "2025-04-30",
            "2025-05-01",
            "2025-06-30",
            "Temporal OOF",
        ),
        (
            "Rolling fold 2",
            "2025-01-01",
            "2025-06-30",
            "2025-07-01",
            "2025-08-31",
            "Temporal OOF",
        ),
        (
            "Rolling fold 3",
            "2025-01-01",
            "2025-08-31",
            "2025-09-01",
            "2025-10-31",
            "Temporal OOF",
        ),
        (
            "Neutral analogue",
            "2025-01-01",
            "2025-07-31",
            "2025-08-01",
            "2025-08-31",
            "Regime-matched selection",
        ),
        (
            "Final fit / blind",
            "2025-01-01",
            "2025-10-31",
            "2025-11-01",
            "2025-12-31",
            "Final inference",
        ),
    ]
    records: list[dict[str, object]] = []
    for name, train_start, train_end, validation_start, validation_end, purpose in specifications:
        evaluation_frame = validation if name == "Final fit / blind" else train
        records.append(
            {
                "split": name,
                "train_start": train_start,
                "train_end": train_end,
                "validation_start": validation_start,
                "validation_end": validation_end,
                "train_rows": _period_rows(train, train_start, train_end),
                "validation_rows": _period_rows(
                    evaluation_frame, validation_start, validation_end
                ),
                "purpose": purpose,
            }
        )
    result = pd.DataFrame(records)
    result.to_csv(tables / "validation_timeline.csv", index=False)

    figure, axis = plt.subplots(figsize=(12.6, 5.4))
    y_positions = np.arange(len(result))[::-1]
    for y, row in zip(y_positions, result.itertuples(index=False), strict=True):
        train_start = mdates.date2num(pd.Timestamp(row.train_start))
        train_end = mdates.date2num(pd.Timestamp(row.train_end) + pd.Timedelta(days=1))
        validation_start = mdates.date2num(pd.Timestamp(row.validation_start))
        validation_end = mdates.date2num(pd.Timestamp(row.validation_end) + pd.Timedelta(days=1))
        axis.broken_barh(
            [(train_start, train_end - train_start)],
            (y - 0.28, 0.56),
            facecolors=NAVY,
        )
        evaluation_color = MID_GRAY if row.split == "Final fit / blind" else ORANGE
        evaluation_hatch = "///" if row.split == "Final fit / blind" else None
        axis.broken_barh(
            [(validation_start, validation_end - validation_start)],
            (y - 0.28, 0.56),
            facecolors=evaluation_color,
            edgecolors=NAVY if evaluation_hatch else evaluation_color,
            hatch=evaluation_hatch,
            linewidth=1.0,
        )
        axis.text(
            (train_start + train_end) / 2,
            y,
            f"Train {row.train_rows:,}",
            ha="center",
            va="center",
            color=WHITE,
            fontsize=8.5,
        )
        validation_label = (
            f"Aug {row.validation_rows:,}"
            if row.split == "Neutral analogue"
            else f"{'Blind' if row.split == 'Final fit / blind' else 'Validate'} "
            f"{row.validation_rows:,}"
        )
        axis.text(
            (validation_start + validation_end) / 2,
            y,
            validation_label,
            ha="center",
            va="center",
            color=WHITE if evaluation_hatch is None else INK,
            fontsize=8.5,
        )
    figure.suptitle(
        "Validation design mirrors deployment while preserving chronology",
        x=0.17,
        y=0.98,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    axis.set_title(
        "Three expanding OOF folds estimate time generalization; August separately matches the neutral quote regime",
        loc="left",
        color=MID_GRAY,
        fontsize=10,
        fontweight="normal",
        pad=12,
    )
    axis.set_yticks(y_positions, result["split"])
    axis.set_xlim(pd.Timestamp("2024-12-20"), pd.Timestamp("2026-01-10"))
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.set_xlabel("2025 calendar month")
    axis.grid(axis="x")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(
        handles=[
            Patch(facecolor=NAVY, label="Training window"),
            Patch(facecolor=ORANGE, label="Labeled validation"),
            Patch(facecolor=MID_GRAY, edgecolor=NAVY, hatch="///", label="Blind inference"),
        ],
        loc="lower left",
        ncol=3,
        bbox_to_anchor=(0.0, -0.29),
    )
    figure.subplots_adjust(left=0.17, bottom=0.24, top=0.80)
    _save_figure(figure, figures / "validation_timeline.png")
    return result


def build_quality_and_cold_start_assets(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    joint_stress_path: Path,
    figures: Path,
    tables: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_cities = set(train["pickup"]) | set(train["delivery"])
    validation_cities = set(validation["pickup"]) | set(validation["delivery"])
    new_city_load = ~validation["pickup"].isin(train_cities) | ~validation["delivery"].isin(
        train_cities
    )
    train_lanes = set(zip(train["pickup"], train["delivery"], strict=True))
    unseen_lane = pd.Series(
        [
            (pickup, delivery) not in train_lanes
            for pickup, delivery in zip(
                validation["pickup"], validation["delivery"], strict=True
            )
        ]
    )

    def record(
        category: str,
        check: str,
        train_count: int | None,
        validation_count: int | None,
        action: str,
    ) -> dict[str, object]:
        return {
            "category": category,
            "check": check,
            "train_count": train_count,
            "train_share_pct": (
                100.0 * train_count / len(train) if train_count is not None else np.nan
            ),
            "validation_count": validation_count,
            "validation_share_pct": (
                100.0 * validation_count / len(validation)
                if validation_count is not None
                else np.nan
            ),
            "assessment_action": action,
        }

    quality = pd.DataFrame(
        [
            record("Contract", "Rows", len(train), len(validation), "Assert exact cardinality"),
            record(
                "Contract",
                "Duplicate load_id",
                int(train["load_id"].duplicated().sum()),
                int(validation["load_id"].duplicated().sum()),
                "One-to-one ID alignment",
            ),
            record(
                "Data quality",
                "Missing weight",
                int(train["weight"].isna().sum()),
                int(validation["weight"].isna().sum()),
                "Fold-fit median + missing flag",
            ),
            record(
                "Data quality",
                "Negative weight",
                int(train["weight"].lt(0).sum()),
                int(validation["weight"].lt(0).sum()),
                "Absolute value + corruption flag",
            ),
            record(
                "Data quality",
                "Missing market_index",
                int(train["market_index"].isna().sum()),
                int(validation["market_index"].isna().sum()),
                "Fold-fit median + missing flag",
            ),
            record(
                "Cold start",
                "Loads with a new endpoint city",
                None,
                int(new_city_load.sum()),
                "Coordinate-first model + held-city stress test",
            ),
            record(
                "Cold start",
                "Unseen directed lane",
                None,
                int(unseen_lane.sum()),
                "Avoid dependence on lane IDs",
            ),
            record(
                "Cold start",
                "Distinct new endpoint cities",
                None,
                len(validation_cities - train_cities),
                "Eight cities covered through coordinates",
            ),
        ]
    )
    quality.loc[
        quality["check"] == "Distinct new endpoint cities", "validation_share_pct"
    ] = np.nan
    quality.to_csv(tables / "data_quality_summary.csv", index=False)

    cold_start = pd.read_csv(joint_stress_path)
    required_columns = {"model", "fold", "risk_scope", "rows", "mae", "rmse", "bias"}
    if not required_columns.issubset(cold_start.columns):
        raise ValueError("Joint-stress summary does not match its expected schema.")
    risk_order = {
        "joint_unseen_city_and_time": 0,
        "one_unseen_endpoint": 1,
        "two_unseen_endpoints": 2,
    }
    cold_start = (
        cold_start.assign(_risk_order=cold_start["risk_scope"].map(risk_order).fillna(99))
        .sort_values(["_risk_order", "mae", "rmse"])
        .drop(columns="_risk_order")
        .reset_index(drop=True)
    )
    cold_start.insert(
        0,
        "benchmark_protocol",
        "2 exclusive August held-city folds; disjoint load_id evaluation",
    )
    cold_start.to_csv(tables / "cold_start_benchmark.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
    figure.suptitle(
        "Data controls address known corruption and the deliberate cold-start shift",
        x=0.04,
        y=0.99,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )

    quality_rows = []
    for row in quality.itertuples(index=False):
        train_value = "—" if pd.isna(row.train_count) else f"{int(row.train_count):,}"
        validation_value = "—" if pd.isna(row.validation_count) else f"{int(row.validation_count):,}"
        if not pd.isna(row.train_share_pct) and row.check != "Rows":
            train_value += f" ({row.train_share_pct:.2f}%)"
        if not pd.isna(row.validation_share_pct) and row.check != "Rows":
            validation_value += f" ({row.validation_share_pct:.2f}%)"
        quality_rows.append([row.check, train_value, validation_value, row.assessment_action])
    axes[0].axis("off")
    axes[0].set_title("Input audit and mitigation", loc="left", pad=10)
    quality_table = axes[0].table(
        cellText=quality_rows,
        colLabels=["Check", "Train", "Validation", "Treatment"],
        colWidths=[0.28, 0.16, 0.18, 0.38],
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=[0.0, 0.02, 1.0, 0.91],
    )
    quality_table.auto_set_font_size(False)
    quality_table.set_fontsize(8.3)

    cold_labels = {
        "joint_unseen_city_and_time": "All joint-stress loads",
        "one_unseen_endpoint": "One unseen endpoint",
        "two_unseen_endpoints": "Two unseen endpoints",
    }
    benchmark_rows = [
        [
            cold_labels.get(row.risk_scope, row.risk_scope),
            f"{int(row.rows):,}",
            f"${float(row.mae):,.2f}",
            f"${float(row.rmse):,.2f}",
        ]
        for row in cold_start.itertuples(index=False)
    ]
    axes[1].axis("off")
    axes[1].set_title("Joint August + held-city stress test", loc="left", pad=10)
    benchmark_table = axes[1].table(
        cellText=benchmark_rows,
        colLabels=["Risk scope", "Rows", "MAE", "RMSE"],
        colWidths=[0.42, 0.18, 0.19, 0.21],
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=[0.0, 0.16, 1.0, 0.77],
    )
    benchmark_table.auto_set_font_size(False)
    benchmark_table.set_fontsize(8.5)

    for table in (quality_table, benchmark_table):
        for (row_index, _), cell in table.get_celld().items():
            cell.set_edgecolor(WHITE)
            cell.set_linewidth(0.0)
            if row_index == 0:
                cell.set_facecolor(NAVY)
                cell.get_text().set_color(WHITE)
                cell.get_text().set_fontweight("bold")
            elif row_index % 2 == 0:
                cell.set_facecolor(PALE_BLUE)
            else:
                cell.set_facecolor(WHITE)
    axes[1].text(
        0.0,
        0.07,
        "Two exclusive folds; city selection is target-free. All label tails remain in scope.",
        transform=axes[1].transAxes,
        color=MID_GRAY,
        fontsize=8.5,
    )
    figure.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.05, wspace=0.08)
    _save_figure(figure, figures / "data_quality_and_cold_start.png")
    return quality, cold_start


def _load_champion_predictions(paths: list[Path], train: pd.DataFrame) -> pd.DataFrame:
    component_frames = [pd.read_csv(path) for path in paths]
    required = {"load_id", "date", "actual", "prediction"}
    if any(not required.issubset(frame.columns) for frame in component_frames):
        raise ValueError("A champion prediction file does not match its expected schema.")
    reference = component_frames[0]
    if len(reference) != EXPECTED_AUGUST_ROWS:
        raise AssertionError("The champion source is not the complete August holdout.")
    for frame in component_frames[1:]:
        if not reference["load_id"].equals(frame["load_id"]):
            raise AssertionError("Champion seed predictions are not load_id aligned.")
        if not np.allclose(reference["actual"], frame["actual"], rtol=0.0, atol=1e-10):
            raise AssertionError("Champion seed predictions disagree on the August target.")
    prediction_matrix = np.column_stack(
        [frame["prediction"].to_numpy(dtype=float) for frame in component_frames]
    )
    result = reference[["load_id", "date", "actual"]].copy()
    result["prediction"] = prediction_matrix.mean(axis=1)
    covariates = train[["load_id", "distance", "quote_signal"]]
    result = result.merge(covariates, on="load_id", how="left", validate="one_to_one")
    if result["distance"].isna().any():
        raise AssertionError("An August prediction is missing its source distance.")
    return result


def build_model_comparison_assets(
    baseline_path: Path,
    gate_path: Path,
    champion: pd.DataFrame,
    figures: Path,
    tables: Path,
) -> pd.DataFrame:
    baseline = pd.read_csv(baseline_path)
    baseline = baseline.loc[
        (baseline["scope"] == "pooled")
        & (baseline["model"] == "blend_equal_direct_rpm")
    ]
    if len(baseline) != 1 or int(baseline.iloc[0]["n"]) != 28_890:
        raise AssertionError("The trusted clean baseline row is missing or ambiguous.")
    gate = pd.read_csv(gate_path)
    gate = gate.loc[(gate["scope"] == "pooled") & (gate["month"] == "ALL")]
    if len(gate) != 1 or int(gate.iloc[0]["n"]) != 28_890:
        raise AssertionError("The trusted pooled observable-gate row is missing or ambiguous.")
    champion_metrics = _regression_metrics(
        champion["actual"].to_numpy(dtype=float), champion["prediction"].to_numpy(dtype=float)
    )
    comparison = pd.DataFrame(
        [
            {
                "model": "Clean CatBoost baseline",
                "design": "50/50 direct-MAE + RPM-RMSE",
                "validation_scope": "3-fold rolling OOF",
                "rows": int(baseline.iloc[0]["n"]),
                "mae": float(baseline.iloc[0]["mae"]),
                "rmse": float(baseline.iloc[0]["rmse"]),
                "source": "reports/source_metrics/clean_baseline_pooled_metrics.csv",
            },
            {
                "model": "Observable regime gate",
                "design": "Target-free correlation gate + fitted expert",
                "validation_scope": "3-fold rolling OOF",
                "rows": int(gate.iloc[0]["n"]),
                "mae": float(gate.iloc[0]["mae"]),
                "rmse": float(gate.iloc[0]["rmse"]),
                "source": "reports/source_metrics/observable_gate_metrics.csv",
            },
            {
                "model": "Quote-neutral champion",
                "design": "Equal-seed structural CatBoost RPM ensemble",
                "validation_scope": "Jan–Jul → August neutral holdout",
                "rows": len(champion),
                "mae": champion_metrics["mae"],
                "rmse": champion_metrics["rmse"],
                "source": "three August seed prediction CSVs",
            },
        ]
    )
    comparison.to_csv(tables / "model_comparison.csv", index=False)

    labels = [
        "Clean CatBoost baseline\n3-fold rolling OOF",
        "Observable regime gate\n3-fold rolling OOF",
        "Quote-neutral champion\nJan–Jul → August holdout",
    ]
    colors = [MID_GRAY, ORANGE, TEAL]
    figure, axes = plt.subplots(1, 2, figsize=(13.6, 5.6))
    for axis, metric, title in zip(
        axes,
        ["mae", "rmse"],
        ["Mean absolute error", "Root mean squared error"],
        strict=True,
    ):
        values = comparison[metric].to_numpy(dtype=float)
        positions = np.arange(len(values))
        bars = axis.barh(positions, values, color=colors, height=0.58)
        for index, (bar, value) in enumerate(zip(bars, values, strict=True)):
            if index == 2:
                bar.set_hatch("///")
                bar.set_edgecolor(NAVY)
                bar.set_linewidth(1.0)
            axis.text(
                value + max(values) * 0.012,
                index,
                f"${value:,.2f}",
                va="center",
                ha="left",
                fontweight="bold",
                fontsize=10,
            )
        axis.set_yticks(positions, labels if metric == "mae" else ["", "", ""])
        axis.invert_yaxis()
        axis.set_title(title, loc="left")
        axis.set_xlabel("Error in US dollars (lower is better)")
        axis.set_xlim(0, max(values) * 1.16)
        axis.grid(axis="x")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    figure.suptitle(
        "Regime-aware selection materially improves the clean baseline",
        x=0.04,
        y=0.99,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    figure.text(
        0.04,
        0.015,
        "Scope note: the first two rows share identical rolling OOF cohorts. The hatched champion uses "
        "a different, regime-matched August holdout and is supporting evidence—not a head-to-head OOF claim.",
        color=MID_GRAY,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.24, right=0.98, top=0.86, bottom=0.20, wspace=0.18)
    _save_figure(figure, figures / "model_comparison.png")
    return comparison


def build_august_quote_sensitivity_assets(
    champion: pd.DataFrame,
    figures: Path,
    tables: Path,
) -> pd.DataFrame:
    actual = champion["actual"].to_numpy(dtype=float)
    distance = champion["distance"].to_numpy(dtype=float)
    quote = champion["quote_signal"].to_numpy(dtype=float)
    predictions = {
        "Quote-neutral champion": champion["prediction"].to_numpy(dtype=float),
        "Normal quote formula": quote * distance,
        "Fixed inverted formula": (4.1 - quote) * distance,
    }
    predictions["Formula midpoint"] = 0.5 * (
        predictions["Normal quote formula"] + predictions["Fixed inverted formula"]
    )

    convex_matrix = np.column_stack(
        [
            predictions["Quote-neutral champion"],
            predictions["Normal quote formula"],
            predictions["Fixed inverted formula"],
        ]
    )

    def convex_mae(weights: np.ndarray) -> float:
        return float(np.mean(np.abs(actual - convex_matrix @ weights)))

    optimization = minimize(
        convex_mae,
        x0=np.array([1.0, 0.0, 0.0]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not optimization.success:
        raise RuntimeError(f"August convex quote-weight optimization failed: {optimization.message}")
    convex_weights = {
        "Quote-neutral champion": float(optimization.x[0]),
        "Normal quote formula": float(optimization.x[1]),
        "Fixed inverted formula": float(optimization.x[2]),
        "Formula midpoint": np.nan,
    }
    definitions = {
        "Quote-neutral champion": "Equal average of structural CatBoost seeds 2026, 17, and 73",
        "Normal quote formula": "quote_signal × distance",
        "Fixed inverted formula": "(4.1 − quote_signal) × distance",
        "Formula midpoint": "50% normal + 50% fixed inverted formula",
    }
    rows = []
    for strategy, prediction in predictions.items():
        metrics = _regression_metrics(actual, prediction)
        rows.append(
            {
                "strategy": strategy,
                "definition": definitions[strategy],
                "quote_dependent": strategy != "Quote-neutral champion",
                "rows": len(actual),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "mae_optimal_convex_weight": convex_weights[strategy],
            }
        )
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(tables / "august_quote_sensitivity.csv", index=False)

    plot_order = [
        "Quote-neutral champion",
        "Formula midpoint",
        "Normal quote formula",
        "Fixed inverted formula",
    ]
    plot_data = sensitivity.set_index("strategy").loc[plot_order].reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    colors = [TEAL, GOLD, BLUE, ORANGE]
    for axis, metric, title in zip(
        axes,
        ["mae", "rmse"],
        ["Mean absolute error", "Root mean squared error"],
        strict=True,
    ):
        values = plot_data[metric].to_numpy(dtype=float)
        bars = axis.barh(np.arange(len(plot_data)), values, color=colors, height=0.58)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                value + max(values) * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"${value:,.2f}",
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
            )
        axis.set_yticks(
            np.arange(len(plot_data)),
            plot_order if metric == "mae" else ["", "", "", ""],
        )
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.17)
        axis.set_xlabel("Error in US dollars (lower is better)")
        axis.set_title(title, loc="left")
        axis.grid(axis="x")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    figure.suptitle(
        "The August neutral regime assigns zero convex weight to direct quote formulas",
        x=0.04,
        y=0.99,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    figure.text(
        0.04,
        0.02,
        "MAE-optimized non-negative weights over champion + normal + fixed inverted: "
        f"{optimization.x[0]:.3f} / {optimization.x[1]:.3f} / {optimization.x[2]:.3f}.",
        color=MID_GRAY,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.22, right=0.98, top=0.84, bottom=0.18, wspace=0.16)
    _save_figure(figure, figures / "august_quote_sensitivity.png")
    return sensitivity


def build_august_segment_assets(
    champion: pd.DataFrame,
    figures: Path,
    tables: Path,
) -> pd.DataFrame:
    working = champion.copy()
    working["actual_rpm"] = working["actual"] / working["distance"]
    working["segment"] = np.select(
        [
            working["actual_rpm"] < LOW_RPM_CUTOFF,
            working["actual_rpm"] > HIGH_RPM_CUTOFF,
        ],
        ["Low RPM tail (<1.4)", "High RPM tail (>3.8)"],
        default="Central RPM (1.4–3.8)",
    )
    working["absolute_error"] = np.abs(working["prediction"] - working["actual"])
    working["squared_error"] = np.square(working["prediction"] - working["actual"])
    order = [
        "All August",
        "Central RPM (1.4–3.8)",
        "Low RPM tail (<1.4)",
        "High RPM tail (>3.8)",
    ]
    groups: list[tuple[str, pd.DataFrame]] = [("All August", working)]
    groups.extend(
        (segment, working.loc[working["segment"] == segment]) for segment in order[1:]
    )
    records: list[dict[str, object]] = []
    for segment, group in groups:
        metrics = _regression_metrics(
            group["actual"].to_numpy(dtype=float), group["prediction"].to_numpy(dtype=float)
        )
        records.append(
            {
                "segment": segment,
                "rows": len(group),
                "row_share_pct": 100.0 * len(group) / len(working),
                **metrics,
                "absolute_error_share_pct": 100.0
                * group["absolute_error"].sum()
                / working["absolute_error"].sum(),
                "squared_error_share_pct": 100.0
                * group["squared_error"].sum()
                / working["squared_error"].sum(),
            }
        )
    segments = pd.DataFrame(records)
    segments.to_csv(tables / "august_champion_segments.csv", index=False)

    detail = segments.loc[segments["segment"] != "All August"].copy()
    labels = ["Central RPM", "Low RPM tail", "High RPM tail"]
    colors = [TEAL, GOLD, RED]
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    for axis, metric, title in zip(
        axes,
        ["row_share_pct", "squared_error_share_pct"],
        ["Share of August loads", "Share of total squared error"],
        strict=True,
    ):
        values = detail[metric].to_numpy(dtype=float)
        bars = axis.barh(np.arange(3), values, color=colors, height=0.58)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                min(value + 1.2, 99.0),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}%",
                va="center",
                ha="left" if value < 85 else "right",
                fontweight="bold",
                color=INK,
                fontsize=9.5,
            )
        axis.set_yticks(np.arange(3), labels if metric == "row_share_pct" else ["", "", ""])
        axis.invert_yaxis()
        axis.set_xlim(0, 102)
        axis.set_xlabel("Percent")
        axis.set_title(title, loc="left")
        axis.grid(axis="x")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    figure.suptitle(
        "Rare RPM tails—not the central market—dominate August RMSE",
        x=0.04,
        y=0.99,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    all_metrics = segments.iloc[0]
    figure.text(
        0.04,
        0.02,
        f"Equal-seed champion: USD {all_metrics['mae']:,.2f} MAE / "
        f"USD {all_metrics['rmse']:,.2f} RMSE. "
        "Segments use observed August RPM only for error analysis; they are not model inputs.",
        color=MID_GRAY,
        fontsize=9,
    )
    figure.subplots_adjust(left=0.18, right=0.98, top=0.84, bottom=0.18, wspace=0.14)
    _save_figure(figure, figures / "august_champion_segments.png")
    return segments


def build_source_manifest(paths: list[Path], root: Path, tables: Path) -> pd.DataFrame:
    records = []
    for path in paths:
        try:
            display_path = path.relative_to(root).as_posix()
        except ValueError:
            display_path = path.name
        records.append(
            {
                "source_file": display_path,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = pd.DataFrame(records)
    manifest.to_csv(tables / "report_source_manifest.csv", index=False)
    return manifest


def main() -> None:
    arguments = parse_arguments()
    root = arguments.root.resolve()
    figures = root / "reports" / "figures"
    tables = root / "reports" / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    _configure_style()

    train_path = root / "train-test.csv"
    validation_path = root / "validation.csv"
    cold_start_path = root / "runs" / "joint_stress_august_d6_550" / "summary.csv"
    baseline_path = root / "reports" / "source_metrics" / "clean_baseline_pooled_metrics.csv"
    gate_path = root / "reports" / "source_metrics" / "observable_gate_metrics.csv"
    champion_paths = [
        root
        / "runs"
        / "neutral_shift_honest_v1"
        / "august_cb_rpm_structural_honest_geo_d6_mae.csv",
        root
        / "runs"
        / "neutral_shift_seeds_v1"
        / "august_cb_rpm_structural_honest_geo_d6_seed17.csv",
        root
        / "runs"
        / "neutral_shift_seeds_v1"
        / "august_cb_rpm_structural_honest_geo_d6_seed73.csv",
    ]
    sources = [
        train_path,
        validation_path,
        cold_start_path,
        baseline_path,
        gate_path,
        *champion_paths,
    ]
    _require_files(sources)
    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    if len(train) != EXPECTED_TRAIN_ROWS or len(validation) != EXPECTED_VALIDATION_ROWS:
        raise AssertionError("Assessment row counts differ from the audited data contract.")

    build_quote_regime_assets(train, validation, figures, tables)
    build_quote_neutrality_assets(train, validation, figures, tables)
    build_validation_timeline(train, validation, figures, tables)
    build_quality_and_cold_start_assets(
        train, validation, cold_start_path, figures, tables
    )
    champion = _load_champion_predictions(champion_paths, train)
    build_model_comparison_assets(baseline_path, gate_path, champion, figures, tables)
    build_august_quote_sensitivity_assets(champion, figures, tables)
    build_august_segment_assets(champion, figures, tables)
    manifest = build_source_manifest(sources, root, tables)
    print(
        f"Built {len(list(figures.glob('*.png')))} figures and "
        f"{len(list(tables.glob('*.csv')))} tables from {len(manifest)} source files."
    )


if __name__ == "__main__":
    main()
