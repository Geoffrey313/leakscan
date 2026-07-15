"""Plot trend-labeled relative-return paths by subcategory.

The occurrence trend label is still defined from the event-window Z-score move:

    trend = label_trend(z_start, z_end, trend_threshold)

For each occurrence, this script then converts the raw price path into a
relative return path:

    relative_return(t) = log(price(t) / price(base_time))

By default, base_time is the earliest available time_to_event for that
occurrence. Use --base-mode window-start to anchor every occurrence at its
subcategory-specific event-window start.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualization.plot_trend_zscore_scatter import (  # noqa: E402
    TREND_COLORS,
    TREND_ORDER,
    classify_occurrences,
    default_input_paths,
    label_panel,
    slugify,
    validate_panel,
)
from src.configs.shared_base_settings import PROJECT_ROOT  # noqa: E402


TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify occurrences by event-window trend and plot left-edge "
            "relative-return paths by subcategory."
        )
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        default=None,
        help=(
            "Path to subcategory_zscore_panel.csv with a price column. Defaults "
            "to <processed_data_output_dir>/subcategory_zscore_panel.csv."
        ),
    )
    parser.add_argument(
        "--event-windows-path",
        type=Path,
        default=None,
        help=(
            "Path to event_windows.csv. Defaults to "
            "<metadata_output_dir>/event_windows.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "analysis" / "trend_relative_return_paths",
        help="Directory for CSV outputs and PNG plots.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Trend threshold for event-window Z-score labels.",
    )
    parser.add_argument(
        "--price-column",
        default="price",
        help="Raw price column used to compute relative returns.",
    )
    parser.add_argument(
        "--base-mode",
        choices=("earliest", "window-start", "exact"),
        default="earliest",
        help=(
            "Base price anchor. Use earliest for each occurrence's first row, "
            "window-start for the occurrence's event-window start, or exact with "
            "--base-time-to-event."
        ),
    )
    parser.add_argument(
        "--base-time-to-event",
        type=int,
        default=None,
        help=(
            "Exact base time_to_event used when --base-mode exact is selected. "
            "For backward compatibility, setting this while base-mode is omitted "
            "also uses exact mode."
        ),
    )
    parser.add_argument(
        "--subcategory",
        action="append",
        default=None,
        help="Optional subcategory to plot. Repeat to plot multiple subcategories.",
    )
    parser.add_argument(
        "--line-alpha",
        type=float,
        default=0.11,
        help="Alpha for individual occurrence paths.",
    )
    parser.add_argument(
        "--line-width",
        type=float,
        default=0.55,
        help="Line width for individual occurrence paths.",
    )
    parser.add_argument(
        "--median-line-width",
        type=float,
        default=2.2,
        help="Line width for trend median paths.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="PNG export DPI.",
    )
    return parser.parse_args()


def add_chart_header(fig: plt.Figure, ax: plt.Axes, title: str, subtitle: str) -> None:
    title = textwrap.fill(title.strip(), width=82, break_long_words=False)
    subtitle = textwrap.fill(subtitle.strip(), width=118, break_long_words=False)
    title_lines = title.count("\n") + 1
    subtitle_lines = subtitle.count("\n") + 1
    fig.subplots_adjust(
        top=max(0.62, 0.86 - 0.045 * (title_lines - 1) - 0.032 * (subtitle_lines - 1))
    )
    left = ax.get_position().x0
    fig.text(
        left,
        0.985,
        title,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="semibold",
        color=TOKENS["ink"],
        linespacing=1.08,
    )
    fig.text(
        left,
        0.93 - 0.045 * (title_lines - 1),
        subtitle,
        ha="left",
        va="top",
        fontsize=9,
        color=TOKENS["muted"],
        linespacing=1.18,
    )


def apply_chart_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": TOKENS["surface"],
            "savefig.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Aptos",
                "Inter",
                "Segoe UI",
                "DejaVu Sans",
                "Arial",
                "sans-serif",
            ],
        }
    )


def validate_price_panel(panel: pd.DataFrame, price_column: str) -> pd.DataFrame:
    output = validate_panel(panel)
    if price_column not in output.columns:
        raise ValueError(f"panel is missing price column: {price_column!r}")

    output[price_column] = pd.to_numeric(output[price_column], errors="coerce")
    output = output.dropna(subset=[price_column]).copy()
    output = output.loc[output[price_column] > 0.0].copy()
    if output.empty:
        raise ValueError("panel does not contain positive prices for relative returns.")
    return output


def build_relative_return_panel(
    panel: pd.DataFrame,
    event_windows: pd.DataFrame,
    threshold: float,
    price_column: str,
    base_mode: str,
    base_time_to_event: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = classify_occurrences(panel, event_windows, threshold)
    labeled = label_panel(panel, labels)

    frames: list[pd.DataFrame] = []
    for _, occurrence_frame in labeled.groupby(
        ["subcategory", "datetime_occurrence"],
        sort=False,
    ):
        ordered = occurrence_frame.sort_values("time_to_event").copy()
        if base_mode == "earliest":
            base_time = int(ordered["time_to_event"].min())
        elif base_mode == "window-start":
            base_time = int(ordered["window_start"].iloc[0])
        elif base_mode == "exact":
            if base_time_to_event is None:
                raise ValueError("--base-time-to-event is required with --base-mode exact.")
            base_time = int(base_time_to_event)
        else:
            raise ValueError(f"Unsupported base mode: {base_mode!r}")

        base_row = ordered.loc[ordered["time_to_event"].eq(base_time)]
        if base_row.empty:
            continue

        base_price = float(base_row.iloc[0][price_column])
        if not np.isfinite(base_price) or base_price <= 0.0:
            continue

        ordered["base_time_to_event"] = base_time
        ordered["base_price"] = base_price
        ordered["relative_return"] = np.log(ordered[price_column].astype(float) / base_price)
        frames.append(ordered)

    if not frames:
        raise ValueError(
            "No relative-return paths could be built. Check the price column and "
            "base-time coverage."
        )

    relative_panel = pd.concat(frames, ignore_index=True)
    return relative_panel, labels


def summarize_relative_returns(relative_panel: pd.DataFrame) -> pd.DataFrame:
    def q25(values: pd.Series) -> float:
        return float(values.quantile(0.25))

    def q75(values: pd.Series) -> float:
        return float(values.quantile(0.75))

    summary = (
        relative_panel.groupby(["subcategory", "trend", "time_to_event"], sort=True)
        .agg(
            observations=("relative_return", "size"),
            mean_relative_return=("relative_return", "mean"),
            median_relative_return=("relative_return", "median"),
            q25_relative_return=("relative_return", q25),
            q75_relative_return=("relative_return", q75),
            std_relative_return=("relative_return", "std"),
            occurrences=("datetime_occurrence", "nunique"),
        )
        .reset_index()
    )
    if summary.empty:
        raise ValueError("No relative-return summary rows could be computed.")
    return summary


def plot_subcategory(
    subcategory: str,
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
    threshold: float,
    price_column: str,
    base_mode: str,
    base_time_to_event: int | None,
    line_alpha: float,
    line_width: float,
    median_line_width: float,
    dpi: int,
    show_legend: bool = False,
    y_limits: tuple[float, float] | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=False)
    fig.patch.set_facecolor(TOKENS["surface"])
    ax.set_facecolor(TOKENS["panel"])

    for trend in TREND_ORDER:
        trend_frame = frame.loc[frame["trend"].eq(trend)]
        if trend_frame.empty:
            continue

        for _, occurrence in trend_frame.groupby("datetime_occurrence", sort=False):
            occurrence = occurrence.sort_values("time_to_event")
            ax.plot(
                occurrence["time_to_event"],
                occurrence["relative_return"],
                color=TREND_COLORS[trend],
                alpha=line_alpha,
                linewidth=line_width,
                solid_capstyle="round",
                zorder=1,
            )

    for trend in TREND_ORDER:
        trend_summary = summary.loc[summary["trend"].eq(trend)].sort_values(
            "time_to_event"
        )
        if trend_summary.empty:
            continue

        x = trend_summary["time_to_event"].to_numpy(dtype=float)
        median = trend_summary["median_relative_return"].to_numpy(dtype=float)
        q25 = trend_summary["q25_relative_return"].to_numpy(dtype=float)
        q75 = trend_summary["q75_relative_return"].to_numpy(dtype=float)
        ax.fill_between(
            x,
            q25,
            q75,
            color=TREND_COLORS[trend],
            alpha=0.12,
            linewidth=0.0,
            zorder=2,
        )
        ax.plot(
            x,
            median,
            color=TREND_COLORS[trend],
            linewidth=median_line_width,
            solid_capstyle="round",
            zorder=3,
        )

    window_start = int(frame["window_start"].iloc[0])
    window_end = int(frame["window_end"].iloc[0])
    ax.axvline(window_start, color=TOKENS["ink"], linewidth=1.0, linestyle="--")
    ax.axvline(window_end, color=TOKENS["ink"], linewidth=1.0, linestyle=":")
    ax.axhline(0.0, color=TOKENS["ink"], linewidth=0.8, alpha=0.65)

    # Bare figure: no in-image title or subtitle; the full description belongs in
    # the LaTeX \caption{}. A compact legend (group medians with counts) is optional
    # (Paper 2 uses it; Paper 1 keeps the fully bare variant).
    if show_legend:
        counts = frame.groupby("trend")["datetime_occurrence"].nunique()
        handles = [
            Line2D(
                [0],
                [0],
                color=TREND_COLORS[trend],
                linewidth=2.2,
                label=f"{trend} median ($n={int(counts.get(trend, 0))}$)",
            )
            for trend in TREND_ORDER
            if int(counts.get(trend, 0)) > 0
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    ax.set_xlabel(r"event time $t$ (15-minute steps)")
    ax.set_ylabel(r"$\log(P_t\,/\,P_{\mathrm{base}})$")
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    ax.grid(True, linewidth=0.5, alpha=0.75)
    ax.tick_params(axis="both", colors=TOKENS["muted"], labelsize=9)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])

    output_path = output_dir / f"{slugify(subcategory)}_trend_relative_return_paths.png"
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    default_panel_path, default_windows_path, default_threshold = default_input_paths()
    panel_path = args.panel_path or default_panel_path
    event_windows_path = args.event_windows_path or default_windows_path
    threshold = default_threshold if args.threshold is None else float(args.threshold)
    base_mode = "exact" if args.base_time_to_event is not None else args.base_mode
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    apply_chart_theme()

    panel = validate_price_panel(pd.read_csv(panel_path), args.price_column)
    event_windows = pd.read_csv(event_windows_path)
    relative_panel, labels = build_relative_return_panel(
        panel=panel,
        event_windows=event_windows,
        threshold=threshold,
        price_column=args.price_column,
        base_mode=base_mode,
        base_time_to_event=args.base_time_to_event,
    )

    if args.subcategory:
        selected = set(args.subcategory)
        relative_panel = relative_panel.loc[relative_panel["subcategory"].isin(selected)]
        labels = labels.loc[labels["subcategory"].isin(selected)]
        if relative_panel.empty:
            raise ValueError(f"No relative-return rows found for {sorted(selected)}")

    summary = summarize_relative_returns(relative_panel)

    labels_output = output_dir / "trend_occurrence_labels.csv"
    panel_output = output_dir / "trend_relative_return_panel.csv"
    summary_output = output_dir / "trend_relative_return_summary.csv"
    labels.to_csv(labels_output, index=False)
    relative_panel.to_csv(panel_output, index=False)
    summary.to_csv(summary_output, index=False)

    plot_paths = []
    for subcategory, frame in relative_panel.groupby("subcategory", sort=True):
        plot_paths.append(
            plot_subcategory(
                subcategory=subcategory,
                frame=frame,
                summary=summary.loc[summary["subcategory"].eq(subcategory)],
                output_dir=output_dir,
                threshold=threshold,
                price_column=args.price_column,
                base_mode=base_mode,
                base_time_to_event=args.base_time_to_event,
                line_alpha=float(args.line_alpha),
                line_width=float(args.line_width),
                median_line_width=float(args.median_line_width),
                dpi=int(args.dpi),
            )
        )

    print(f"Read panel: {panel_path}")
    print(f"Read event windows: {event_windows_path}")
    print(f"Wrote labels: {labels_output}")
    print(f"Wrote relative-return panel: {panel_output}")
    print(f"Wrote summary: {summary_output}")
    print(f"Wrote {len(plot_paths)} plot(s) to {output_dir}")


if __name__ == "__main__":
    main()
