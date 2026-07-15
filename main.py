#!/usr/bin/env python3
# main.py
"""
Central orchestrator for the reproduction pipeline.

Everything in the paper is reproduced from here:

    python main.py list                     show all stages, figures, and tables
    python main.py run all                  run the full pipeline (paper settings)
    python main.py run audit                run one group (audit | validation | robustness)
    python main.py run power-control        run one stage
    python main.py run all --quick          reduced draws, for a fast end-to-end check
    python main.py figures                  regenerate the audit figures from artifacts/
    python main.py figures --name power-curve
    python main.py tables                   print every paper table from artifacts/
    python main.py tables --name category

Stages invoke the scripts under scripts/ with the exact settings used for the
paper; fresh outputs go to each script's --output directory (default: a new
tree under output/ or papers/, never overwriting the reference artifacts in
artifacts/). Run from the repository root.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Shipped inputs (see data/README.md).
PRICES = "data/concatenated_price_data.csv.gz"
PANEL = "data/subcategory_zscore_panel.csv.gz"
MACRO = "data/macro_event_from_2000.csv"
MAPPING = "assets/reference/event_name_mapping.yaml"
WINDOWS = "data/event_windows.csv"

DATA = ["--price-data", PRICES, "--panel", PANEL]

# ---------------------------------------------------------------------------
# Stage registry: name -> (group, script, arguments, description).
# Arguments are exactly the settings used for the paper's reported numbers.
# ---------------------------------------------------------------------------
STAGES = {
    "surprise-probe": (
        "audit",
        "scripts/audit/run_threshold_surprise_probe.py",
        DATA + ["--macro", MACRO, "--mapping", MAPPING, "--draws", "1000"],
        "Aggregate surprise audit: information curve, max-stat null, onset rule",
    ),
    "category-probe": (
        "audit",
        "scripts/audit/run_surprise_category_probe.py",
        DATA + ["--draws", "1000"],
        "Per-category audit with per-category positive controls and FDR",
    ),
    "power-control": (
        "validation",
        "scripts/validation/run_surprise_power_control.py",
        DATA + ["--base-offset", "-180", "--draws", "1000"],
        "Positive control: injected-leakage detection-floor sweep",
    ),
    "plumbing": (
        "validation",
        "scripts/validation/run_surprise_plumbing_check.py",
        DATA + ["--draws", "500"],
        "Validity: perfect-leakage and shuffled-label plumbing tests",
    ),
    "robustness": (
        "robustness",
        "scripts/robustness/run_surprise_robustness.py",
        DATA + ["--draws", "500", "--seeds", "1", "2", "3", "4", "5"],
        "Multi-seed power curve and Spearman-statistic null",
    ),
    "shape-test": (
        "robustness",
        "scripts/robustness/run_surprise_shape_test.py",
        DATA + ["--draws", "1000", "--ramp-beta", "0.3"],
        "Build-toward-release trend test with ramp positive control",
    ),
    "anchor-sweep": (
        "robustness",
        "scripts/robustness/run_surprise_base_anchor_sweep.py",
        DATA + ["--draws", "1000"],
        "Base-anchor robustness sweep",
    ),
    "timeofday-placebo": (
        "robustness",
        "scripts/robustness/run_threshold_timeofday_placebo.py",
        [
            "--price-data", PRICES, "--price-column", "Close",
            "--panel", PANEL, "--event-windows", WINDOWS,
            "--draws", "1000",
        ],
        "Time-of-day placebo for the magnitude target",
    ),
}

GROUPS = ["audit", "validation", "robustness"]

# ---------------------------------------------------------------------------
# Figures: regenerated from artifacts/ via scripts/figures/run_paper_figures.py.
# The module's paths are rebound to this repository's layout; fresh figures go
# to output/figures so the reference figures in figures/ stay untouched.
# ---------------------------------------------------------------------------
FIGURES = {
    "information-curve": "fig_information_curve",
    "null-distribution": "fig_null_distribution",
    "power-curve": "fig_power_curve",
    "plumbing": "fig_plumbing_validation",
    "subcategory-counts": "fig_subcategory_counts",
    "companion-curves": "threshold_probe_curves",
}

# ---------------------------------------------------------------------------
# Tables: every table in the paper, printed from the reference artifacts.
# ---------------------------------------------------------------------------
TABLES = {
    "aggregate": (
        "artifacts/threshold_surprise_probe/surprise_probe_summary.csv",
        "Aggregate surprise audit (n, max statistic, null p95, min q, onset)",
    ),
    "support": (
        "artifacts/threshold_surprise_probe/subcategory_counts_extended.csv",
        "Event universe and per-category support",
    ),
    "plumbing": (
        "artifacts/threshold_surprise_probe/surprise_plumbing_tests.csv",
        "Validity controls (real data, shuffled labels, perfect leakage)",
    ),
    "power": (
        "artifacts/threshold_surprise_probe/surprise_power_multiseed.csv",
        "Multi-seed detection grid (the certified floor)",
    ),
    "category": (
        "artifacts/threshold_surprise_probe/surprise_category_probe.csv",
        "Per-category surprise audit with FDR",
    ),
    "anchor": (
        "artifacts/threshold_surprise_probe/surprise_base_anchor_sweep.csv",
        "Base-anchor robustness sweep",
    ),
    "shape": (
        "artifacts/threshold_surprise_probe/surprise_shape_test.csv",
        "Build-toward-release trend test and ramp control",
    ),
    "spearman": (
        "artifacts/threshold_surprise_probe/surprise_spearman_null.csv",
        "Rank-statistic confirmation of the aggregate null",
    ),
}


def _run_stage(name: str, draws: str | None, quick: bool) -> int:
    group, script, args, desc = STAGES[name]
    args = list(args)
    if quick:
        draws = draws or "100"
        if "--seeds" in args:
            i = args.index("--seeds")
            args = args[: i + 1] + ["1", "2"] + args[i + 6:]
    if draws and "--draws" in args:
        args[args.index("--draws") + 1] = draws
    print(f"\n=== [{group}] {name}: {desc}")
    print("    " + " ".join([script] + args))
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.call([sys.executable, script] + args, cwd=ROOT, env=env)


def cmd_run(target: str, draws: str | None, quick: bool) -> None:
    if target == "all":
        names = list(STAGES)
    elif target in GROUPS:
        names = [n for n, s in STAGES.items() if s[0] == target]
    elif target in STAGES:
        names = [target]
    else:
        sys.exit(f"unknown stage or group: {target!r} (see: python main.py list)")
    failed = [n for n in names if _run_stage(n, draws, quick) != 0]
    if failed:
        sys.exit(f"\nFAILED: {', '.join(failed)}")
    print(f"\nAll {len(names)} stage(s) completed.")


def cmd_figures(name: str | None, no_tex: bool) -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.figures import run_paper_figures as m

    # Rebind the module's paths to this repository's layout.
    m.SURPRISE = ROOT / "artifacts" / "threshold_surprise_probe"
    m.PROBE = ROOT / "artifacts" / "threshold_probe"
    m.FIGS = ROOT / "output" / "figures"
    m.FIGS.mkdir(parents=True, exist_ok=True)
    m._style()
    if no_tex:
        import matplotlib.pyplot as plt
        plt.rcParams["text.usetex"] = False
    names = [name] if name else list(FIGURES)
    for n in names:
        if n not in FIGURES:
            sys.exit(f"unknown figure: {n!r} (choices: {', '.join(FIGURES)})")
        print(f"figure {n}:")
        getattr(m, FIGURES[n])()
    print(f"\nWrote {len(names)} figure(s) to {m.FIGS} "
          "(reference figures in figures/ are untouched). The p1_* figures come "
          "from the companion study and ship pre-rendered in figures/.")


def cmd_tables(name: str | None) -> None:
    import pandas as pd
    names = [name] if name else list(TABLES)
    for n in names:
        if n not in TABLES:
            sys.exit(f"unknown table: {n!r} (choices: {', '.join(TABLES)})")
        path, desc = TABLES[n]
        print(f"\n=== {n}: {desc}\n    ({path})")
        print(pd.read_csv(ROOT / path).to_string(index=False))


def cmd_list() -> None:
    print("Stages (python main.py run <stage|group|all>):")
    for g in GROUPS:
        print(f"  [{g}]")
        for n, (grp, _, _, desc) in STAGES.items():
            if grp == g:
                print(f"    {n:<20} {desc}")
    print("\nFigures (python main.py figures [--name X]):")
    for n in FIGURES:
        print(f"    {n}")
    print("\nTables (python main.py tables [--name X]):")
    for n, (_, desc) in TABLES.items():
        print(f"    {n:<12} {desc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show all stages, figures, and tables")
    p_run = sub.add_parser("run", help="run a stage, a group, or the full pipeline")
    p_run.add_argument("target", help="stage name, group name, or 'all'")
    p_run.add_argument("--draws", help="override the permutation draw count")
    p_run.add_argument("--quick", action="store_true",
                       help="fast end-to-end check (reduced draws and seeds)")
    p_fig = sub.add_parser("figures", help="regenerate audit figures from artifacts/")
    p_fig.add_argument("--name", help="regenerate a single figure")
    p_fig.add_argument("--no-tex", action="store_true",
                       help="render without LaTeX text (no TeX installation needed)")
    p_tab = sub.add_parser("tables", help="print the paper's tables from artifacts/")
    p_tab.add_argument("--name", help="print a single table")
    a = parser.parse_args()
    if a.command == "list":
        cmd_list()
    elif a.command == "run":
        cmd_run(a.target, a.draws, a.quick)
    elif a.command == "figures":
        cmd_figures(a.name, a.no_tex)
    elif a.command == "tables":
        cmd_tables(a.name)


if __name__ == "__main__":
    main()
