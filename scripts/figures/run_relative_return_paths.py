# scripts/figures/run_relative_return_paths.py
"""
Role: paper 2 (surprise audit) figure -- relative-return paths, on Paper 2's sample.

Paper 2 ("Does the Market Know Before the Announcement?") uses the surprise-eligible
sample: panel occurrences that carry both an Actual and a Forecast (so a standardized
surprise exists), co-releases collapsed -- 1,715 occurrences in 24 subcategories on the
2020-2025 panel. This script reproduces that exact filter (reusing Paper 2's own
``_load_surprise``) and renders the relative-return-path diagnostic restricted to it,
so the figure's sample is provably consistent with the rest of the paper.

Figures are bare (no in-image title/subtitle/legend); description lives in the caption.
Shared with Paper 1's construction, hence the ``p1_`` filename prefix Paper 2 uses for
borrowed figures.

Outputs:
- papers/paper2_leakage_audit/figures/p1_relative_return_paths_<subcat>.png
- papers/paper2_leakage_audit/figures/_p2_panel_span.tex  (\\ptwospan macro, from data)
"""

from pathlib import Path
import argparse
import os
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.helpers import resolve_optional_path
from src.configs.shared_base_settings import PROJECT_ROOT, get_base_settings
from src.visualization.plot_trend_relative_return_paths import (
    apply_chart_theme,
    build_relative_return_panel,
    plot_subcategory,
    summarize_relative_returns,
    validate_price_panel,
)
from scripts.audit.run_threshold_surprise_probe import (
    DEFAULT_MAPPING,
    _load_surprise,
)


# Paper 2's motivating case (crude) plus its two weakly-powered categories.
SUBCATEGORIES = ["crude_oil_inventories", "jobless_claims", "home_sales"]
# Paper 2 shortens crude in filenames (p1_zscore_panel_crude_oil.png); match it.
FILENAME_STEM = {"crude_oil_inventories": "crude_oil"}
DEFAULT_MACRO = PROJECT_ROOT / "assets" / "macro_events" / "macro_event_from_2000.csv"


def _surprise_sample_keys(
    panel: pd.DataFrame,
    macro_path: Path,
    mapping_path: Path,
) -> set[tuple[str, pd.Timestamp]]:
    """Paper 2's 1,715 surprise-eligible occurrence keys (subcategory, date)."""
    if not macro_path.exists():
        raise FileNotFoundError(
            f"Macro event CSV not found: {macro_path}. "
            "Pass --macro /path/to/macro_event_from_2000.csv."
        )
    if not mapping_path.exists():
        raise FileNotFoundError(
            f"Event-name mapping not found: {mapping_path}. "
            "Pass --mapping /path/to/event_name_mapping.yaml."
        )
    surprises = _load_surprise(macro_path, mapping_path)
    occ = panel[["subcategory", "datetime_occurrence"]].drop_duplicates().copy()
    occ["datetime_occurrence"] = pd.to_datetime(occ["datetime_occurrence"])
    occ["date"] = occ["datetime_occurrence"].dt.normalize()
    merged = occ.merge(surprises, on=["date", "subcategory"], how="inner")
    return set(zip(merged["subcategory"], merged["datetime_occurrence"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--macro",
        type=Path,
        default=Path(os.environ.get("PAPER2_MACRO_EVENTS_CSV", DEFAULT_MACRO)),
    )
    parser.add_argument("--mapping", type=Path, default=PROJECT_ROOT / DEFAULT_MAPPING)
    args = parser.parse_args()

    settings = get_base_settings()
    processed_dir = resolve_optional_path(settings.processed_data_output_dir, PROJECT_ROOT)
    metadata_dir = resolve_optional_path(settings.metadata_output_dir, PROJECT_ROOT)
    panel = pd.read_csv(processed_dir / "subcategory_zscore_panel.csv")
    event_windows = pd.read_csv(metadata_dir / "event_windows.csv")
    threshold = float(settings.trend_threshold)

    figures_dir = (
        PROJECT_ROOT / "papers" / "paper2_leakage_audit" / "figures"
    )
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Restrict to Paper 2's surprise-eligible sample BEFORE building paths.
    keys = _surprise_sample_keys(panel, args.macro, args.mapping)
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"])
    mask = [
        (sc, dt) in keys
        for sc, dt in zip(panel["subcategory"], panel["datetime_occurrence"])
    ]
    panel_p2 = panel.loc[mask].copy()
    print(
        f"Paper 2 surprise sample: {panel_p2.drop_duplicates(['subcategory','datetime_occurrence']).shape[0]} "
        f"occurrences in {panel_p2.subcategory.nunique()} subcategories"
    )

    relative_panel, _ = build_relative_return_panel(
        panel=validate_price_panel(panel_p2, "price"),
        event_windows=event_windows,
        threshold=threshold,
        price_column="price",
        base_mode="earliest",
        base_time_to_event=None,
    )
    relative_summary = summarize_relative_returns(relative_panel)
    apply_chart_theme()
    # Manuscript figures use real LaTeX for all text (labels, legends, ticks).
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.usetex": True, "font.family": "serif"})

    available = set(relative_panel["subcategory"].unique())
    for subcategory in SUBCATEGORIES:
        if subcategory not in available:
            print(f"  [skip] {subcategory}")
            continue
        frame = relative_panel.loc[relative_panel["subcategory"].eq(subcategory)]
        summary = relative_summary.loc[relative_summary["subcategory"].eq(subcategory)]
        produced = plot_subcategory(
            subcategory=subcategory,
            frame=frame,
            summary=summary,
            output_dir=figures_dir,
            threshold=threshold,
            price_column="price",
            base_mode="earliest",
            base_time_to_event=None,
            line_alpha=0.11,
            line_width=0.55,
            median_line_width=2.2,
            dpi=180,
            show_legend=True,
            y_limits=(-0.05, 0.05),
        )
        stem = FILENAME_STEM.get(subcategory, subcategory)
        counts = frame.groupby("trend")["datetime_occurrence"].nunique().to_dict()
        Path(produced).replace(figures_dir / f"p1_relative_return_paths_{stem}.png")
        print(f"  {subcategory}: n by trend = {counts}")

    occurrence = pd.to_datetime(panel_p2["datetime_occurrence"])
    start, end = occurrence.min().date().isoformat(), occurrence.max().date().isoformat()
    (figures_dir / "_p2_panel_span.tex").write_text(
        f"\\newcommand{{\\ptwospan}}{{{start} to {end}}}\n", encoding="utf-8"
    )
    print(f"Panel span (Paper 2 sample): {start} to {end}")


if __name__ == "__main__":
    main()
