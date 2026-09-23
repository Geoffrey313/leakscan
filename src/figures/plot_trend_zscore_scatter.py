"""Plot trend-labeled Z-score scatter charts by subcategory.

Each occurrence is labeled with the same event-window rule used by the trend
prediction datasets:

    trend = label_trend(z_start, z_end, trend_threshold)

The scatter points are then aligned by time_to_event within each subcategory.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.helpers import (  # noqa: E402
    normalize_event_windows,
    normalize_zscore_column_name,
    resolve_optional_path,
)
from src.common.shared_base_settings import PROJECT_ROOT, get_base_settings  # noqa: E402
from src.engine.datasets import label_trend  # noqa: E402


TREND_COLORS = {
    "uptrend": "#008000",
    "downtrend": "#ff0000",
    "notrend": "#6e6e6e",
}
TREND_ORDER = ("uptrend", "notrend", "downtrend")

# Language of the in-figure text. "en" (default) is unchanged; "fr" renders the
# legend and axis labels in French for the manuscript/fr build. The data-side
# trend keys above are never translated (they index colours and grouping).
LANG = "en"
_TREND_FR = {"uptrend": "hausse", "notrend": "sans tendance", "downtrend": "baisse"}


def _tr(en: str, fr: str) -> str:
    return fr if LANG == "fr" else en


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify each subcategory occurrence by trend_threshold and plot "
            "time_to_event-aligned Z-score scatter charts."
        )
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        default=None,
        help=(
            "Path to subcategory_zscore_panel.csv. Defaults to "
            "<processed_data_output_dir>/subcategory_zscore_panel.csv."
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
        default=PROJECT_ROOT / "analysis" / "trend_zscore_scatter_plots",
        help="Directory for PNG plots and labeled CSV outputs.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Trend threshold. Defaults to settings.trend_threshold.",
    )
    parser.add_argument(
        "--subcategory",
        action="append",
        default=None,
        help="Optional subcategory to plot. Repeat to plot multiple subcategories.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=10.0,
        help="Scatter point size.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.75,
        help="Scatter point alpha.",
    )
    return parser.parse_args()


def default_input_paths() -> tuple[Path, Path, float]:
    settings = get_base_settings()
    processed_dir = resolve_optional_path(settings.processed_data_output_dir, PROJECT_ROOT)
    metadata_dir = resolve_optional_path(settings.metadata_output_dir, PROJECT_ROOT)
    if processed_dir is None or metadata_dir is None:
        raise ValueError("processed_data_output_dir and metadata_output_dir are required.")
    return (
        processed_dir / "subcategory_zscore_panel.csv",
        metadata_dir / "event_windows.csv",
        float(settings.trend_threshold),
    )


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    normalized = normalize_zscore_column_name(panel)
    required = {"subcategory", "datetime_occurrence", "time_to_event", "zscore"}
    missing = required - set(normalized.columns)
    if missing:
        raise ValueError(
            "subcategory_zscore_panel is missing required columns: "
            f"{sorted(missing)}"
        )

    output = normalized.copy()
    output["subcategory"] = output["subcategory"].astype(str)
    output["datetime_occurrence"] = output["datetime_occurrence"].astype(str)
    output["time_to_event"] = pd.to_numeric(
        output["time_to_event"],
        errors="coerce",
    )
    output["zscore"] = pd.to_numeric(output["zscore"], errors="coerce")
    output = output.dropna(
        subset=["subcategory", "datetime_occurrence", "time_to_event", "zscore"]
    ).copy()
    output["time_to_event"] = output["time_to_event"].astype(int)
    if output.empty:
        raise ValueError("subcategory_zscore_panel does not contain valid rows.")
    return output


def classify_occurrences(
    panel: pd.DataFrame,
    event_windows: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    window_by_subcategory = normalize_event_windows(event_windows).set_index(
        "subcategory",
        drop=False,
    )

    rows: list[dict[str, object]] = []
    for (subcategory, occurrence), group in panel.groupby(
        ["subcategory", "datetime_occurrence"],
        sort=False,
    ):
        if subcategory not in window_by_subcategory.index:
            continue

        window = window_by_subcategory.loc[subcategory]
        start = int(window["start"])
        end = int(window["end"])
        start_row = group.loc[group["time_to_event"].eq(start), "zscore"]
        end_row = group.loc[group["time_to_event"].eq(end), "zscore"]
        if start_row.empty or end_row.empty:
            continue

        z_start = float(start_row.iloc[0])
        z_end = float(end_row.iloc[0])
        trend = label_trend(z_start, z_end, threshold)
        rows.append(
            {
                "subcategory": subcategory,
                "datetime_occurrence": occurrence,
                "window_start": start,
                "window_end": end,
                "z_start": z_start,
                "z_end": z_end,
                "z_delta": z_end - z_start,
                "trend": trend,
            }
        )

    labels = pd.DataFrame(
        rows,
        columns=[
            "subcategory",
            "datetime_occurrence",
            "window_start",
            "window_end",
            "z_start",
            "z_end",
            "z_delta",
            "trend",
        ],
    )
    if labels.empty:
        raise ValueError(
            "No occurrences could be labeled. Check event window start/end values "
            "against the panel time_to_event coverage."
        )
    return labels


def label_panel(panel: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    labeled = panel.merge(
        labels,
        on=["subcategory", "datetime_occurrence"],
        how="inner",
        validate="many_to_one",
    )
    if labeled.empty:
        raise ValueError("No panel rows matched the labeled occurrences.")
    return labeled


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("_") or "subcategory"


def plot_subcategory(
    subcategory: str,
    frame: pd.DataFrame,
    output_dir: Path,
    threshold: float,
    point_size: float,
    alpha: float,
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)

    for trend in TREND_ORDER:
        trend_frame = frame.loc[frame["trend"].eq(trend)]
        if trend_frame.empty:
            continue
        occurrences = trend_frame["datetime_occurrence"].nunique()
        ax.scatter(
            trend_frame["time_to_event"],
            trend_frame["zscore"],
            s=point_size,
            alpha=alpha,
            color=TREND_COLORS[trend],
            edgecolors="none",
            rasterized=True,
            label=f"{_TREND_FR[trend] if LANG == 'fr' else trend} ({occurrences} occurrences)",
        )

    window_start = int(frame["window_start"].iloc[0])
    window_end = int(frame["window_end"].iloc[0])
    ax.axvline(window_start, color="#111111", linewidth=1.0, linestyle="--")
    ax.axvline(window_end, color="#111111", linewidth=1.0, linestyle=":")
    ax.axhline(0.0, color="#444444", linewidth=0.8, alpha=0.6)
    # Bare figure (paper requirement): axes + legend only; no in-image title.
    # Full description belongs in the LaTeX caption. Labels use mathtext.
    ax.set_xlabel(_tr(r"event time $t$ (15-minute steps)",
                      r"temps d'événement $t$ (pas de 15 min)"))
    ax.set_ylabel(r"$Z$-score")
    ax.grid(True, linewidth=0.5, alpha=0.25)
    ax.legend(loc="best", frameon=False)

    output_path = output_dir / f"{slugify(subcategory)}_trend_zscore_scatter.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    default_panel_path, default_windows_path, default_threshold = default_input_paths()
    panel_path = args.panel_path or default_panel_path
    event_windows_path = args.event_windows_path or default_windows_path
    threshold = default_threshold if args.threshold is None else float(args.threshold)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = validate_panel(pd.read_csv(panel_path))
    event_windows = pd.read_csv(event_windows_path)
    labels = classify_occurrences(panel, event_windows, threshold)
    labeled_panel = label_panel(panel, labels)

    if args.subcategory:
        selected = set(args.subcategory)
        labeled_panel = labeled_panel.loc[labeled_panel["subcategory"].isin(selected)]
        labels = labels.loc[labels["subcategory"].isin(selected)]
        if labeled_panel.empty:
            raise ValueError(f"No labeled rows found for subcategories: {sorted(selected)}")

    labels_output = output_dir / "trend_occurrence_labels.csv"
    panel_output = output_dir / "trend_labeled_subcategory_zscore_panel.csv"
    summary_output = output_dir / "trend_label_summary.csv"
    labels.to_csv(labels_output, index=False)
    labeled_panel.to_csv(panel_output, index=False)
    summary = (
        labels.groupby(["subcategory", "trend"])
        .size()
        .rename("occurrences")
        .reset_index()
        .sort_values(["subcategory", "trend"])
    )
    summary.to_csv(summary_output, index=False)

    plot_paths = []
    for subcategory, frame in labeled_panel.groupby("subcategory", sort=True):
        plot_paths.append(
            plot_subcategory(
                subcategory=subcategory,
                frame=frame,
                output_dir=output_dir,
                threshold=threshold,
                point_size=float(args.point_size),
                alpha=float(args.alpha),
            )
        )

    print(f"Read panel: {panel_path}")
    print(f"Read event windows: {event_windows_path}")
    print(f"Wrote labels: {labels_output}")
    print(f"Wrote labeled panel: {panel_output}")
    print(f"Wrote summary: {summary_output}")
    print(f"Wrote {len(plot_paths)} plot(s) to {output_dir}")


if __name__ == "__main__":
    main()
