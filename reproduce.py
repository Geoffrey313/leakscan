#!/usr/bin/env python3
# reproduce.py
"""
Central orchestrator for the reproduction pipeline.

Everything in the paper is reproduced from here:

    python reproduce.py list                     show all stages, figures, and tables
    python reproduce.py run all                  run the full pipeline (paper settings)
    python reproduce.py run audit                run one group (audit | validation | robustness)
    python reproduce.py run power-control        run one stage
    python reproduce.py run descriptive-stats --compare-reference
    python reproduce.py run all --quick          reduced draws, for a fast end-to-end check
    python reproduce.py figures                  regenerate the audit figures from artifacts/
    python reproduce.py figures --name power-curve
    python reproduce.py tables                   print every paper table from artifacts/
    python reproduce.py tables --name category
    python reproduce.py verify                   check reference artifacts against the SHA-256 manifest

Stages invoke the stages under src/analysis/ with the exact settings used for the
paper; fresh outputs go to each script's --output directory under
output/reproduce/, never overwriting the reference artifacts in artifacts/. Run
from the repository root.

Determinism is enforced by a committed SHA-256 manifest of the reference
artifacts (artifacts/SHA256SUMS.txt): every number in the paper hashes to a
fixed digest, and `verify` fails if any reference artifact has drifted. After a
fresh `run`, use `--compare-reference` on mapped stages to compare the new
outputs under output/reproduce/ against artifacts/ and confirm the pipeline still
reproduces them.
"""

import argparse
import hashlib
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
        "src/analysis/audit/run_threshold_surprise_probe.py",
        DATA + ["--macro", MACRO, "--mapping", MAPPING, "--draws", "50000"],
        "Aggregate surprise audit: information curve, max-stat null, onset rule",
    ),
    "category-probe": (
        "audit",
        "src/analysis/audit/run_surprise_category_probe.py",
        DATA + ["--draws", "1000"],
        "Per-category audit with per-category positive controls and FDR",
    ),
    "descriptive-stats": (
        "audit",
        "src/analysis/audit/run_descriptive_stats.py",
        DATA + ["--output-dir", "output/reproduce/threshold_surprise_probe"],
        "Descriptive statistics of the surprise, signal, and reaction variables",
    ),
    "power-control": (
        "validation",
        "src/analysis/validation/run_surprise_power_control.py",
        DATA + ["--base-offset", "-180", "--draws", "1000",
                "--betas", "0.0", "0.05", "0.075", "0.1", "0.15", "0.2"],
        "Positive control: injected-leakage detection-floor sweep",
    ),
    "onset-grid": (
        "validation",
        "src/analysis/validation/run_onset_certification_grid.py",
        DATA + ["--base-offset", "-180", "--draws", "1000",
                "--seeds", *[str(s) for s in range(1, 101)],
                "--onsets", "-120", "-60", "-30", "-15",
                "--betas", "0.0", "0.075", "0.10", "0.125", "0.15", "0.20",
                "--forms", "level"],
        "Positive control: detection floor by injected strength and planted onset",
    ),
    "onset-grid-ramp": (
        "validation",
        "src/analysis/validation/run_onset_certification_grid.py",
        DATA + ["--base-offset", "-180", "--draws", "1000",
                "--seeds", *[str(s) for s in range(1, 101)],
                "--onsets", "-120", "-60", "-30", "-15",
                "--betas", "0.0", "0.075", "0.10", "0.125", "0.15", "0.20",
                "--forms", "ramp", "--output-prefix", "surprise_power_onset_grid_ramp"],
        "Positive control: the same grid for a leak that builds toward the release",
    ),
    "plumbing": (
        "validation",
        "src/analysis/validation/run_surprise_plumbing_check.py",
        DATA + ["--draws", "500"],
        "Validity: perfect-leakage and shuffled-label plumbing tests",
    ),
    "robustness": (
        "robustness",
        "src/analysis/robustness/run_surprise_robustness.py",
        DATA + ["--draws", "1000", "--seeds", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64", "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95", "96", "97", "98", "99", "100"],
        "Multi-seed power curve and Spearman-statistic null",
    ),
    "shape-test": (
        "robustness",
        "src/analysis/robustness/run_surprise_shape_test.py",
        DATA + ["--draws", "1000", "--ramp-beta", "0.3"],
        "Build-toward-release trend test with ramp positive control",
    ),
    "anchor-sweep": (
        "robustness",
        "src/analysis/robustness/run_surprise_base_anchor_sweep.py",
        DATA + ["--draws", "1000"],
        "Base-anchor robustness sweep",
    ),
    "timeofday-placebo": (
        "robustness",
        "src/analysis/robustness/run_threshold_timeofday_placebo.py",
        [
            "--price-data", PRICES, "--price-column", "Close",
            "--panel", PANEL, "--event-windows", WINDOWS,
            "--draws", "1000",
        ],
        "Time-of-day placebo for the magnitude target",
    ),
    "sign-aligned": (
        "audit",
        "src/analysis/audit/run_sign_aligned_aggregate.py",
        DATA + ["--draws", "50000"],
        "Cross-fitted sign-aligned aggregate test (disjoint train/test signs)",
    ),
    "sign-aligned-power": (
        "validation",
        "src/analysis/validation/run_sign_aligned_power.py",
        DATA + ["--draws", "1000", "--seeds", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64", "65", "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80", "81", "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95", "96", "97", "98", "99", "100"],
        "Power certification of the sign-aligned aggregate test",
    ),
    "kappa-bound": (
        "robustness",
        "src/analysis/robustness/run_kappa_bound.py",
        DATA,
        "Surprise-reliability kappa lower bound and information-floor multiplier",
    ),
    "subperiod": (
        "robustness",
        "src/analysis/robustness/run_surprise_subperiod.py",
        DATA + [
            "--draws", "1000",
            "--periods", "full:*:*", "ex2020:2021-01-01:*", "y2020:*:2021-01-01",
        ],
        "Subperiod rerun (full / ex-2020 / 2020-only) with per-subperiod floor check",
    ),
    "subperiod-spearman": (
        "robustness",
        "src/analysis/robustness/run_surprise_subperiod.py",
        DATA + [
            "--draws", "1000", "--statistic", "spearman",
            "--periods", "full:*:*", "ex2020:2021-01-01:*",
        ],
        "Battery: rank-statistic rerun of the ex-2020 candidate",
    ),
    "subperiod-signaligned": (
        "robustness",
        "src/analysis/robustness/run_surprise_subperiod.py",
        DATA + [
            "--draws", "1000", "--sign-align",
            "--periods", "full:*:*", "ex2020:2021-01-01:*",
        ],
        "Battery: same-sample sign-aligned rerun of the ex-2020 candidate",
    ),
    "subperiod-split": (
        "robustness",
        "src/analysis/robustness/run_surprise_subperiod.py",
        DATA + [
            "--draws", "1000",
            "--periods", "y2122:2021-01-01:2023-01-01", "y2325:2023-01-01:*",
            "--tag", "_split",
        ],
        "Battery: 2021-22 vs 2023-25 split of the ex-2020 candidate",
    ),
    "subperiod-disjoint-fwd": (
        "robustness",
        "src/analysis/robustness/run_surprise_subperiod.py",
        DATA + [
            "--draws", "1000", "--sign-align",
            "--sign-period", "2021-01-01:2023-01-01",
            "--periods", "y2325:2023-01-01:*",
            "--tag", "_signdisjoint_fwd",
        ],
        "Battery: 2021-22 signs applied out-of-period to 2023-25",
    ),
    "subperiod-disjoint-rev": (
        "robustness",
        "src/analysis/robustness/run_surprise_subperiod.py",
        DATA + [
            "--draws", "1000", "--sign-align",
            "--sign-period", "2023-01-01:*",
            "--periods", "y2122:2021-01-01:2023-01-01",
            "--tag", "_signdisjoint_rev",
        ],
        "Battery: 2023-25 signs applied out-of-period to 2021-22",
    ),
    "strata-year": (
        "robustness",
        "src/analysis/audit/run_threshold_surprise_probe.py",
        DATA + [
            "--macro", MACRO, "--mapping", MAPPING, "--draws", "50000",
            "--strata", "category-year",
            "--output-dir",
            "output/reproduce/threshold_surprise_probe/strata_year",
        ],
        "Stratified null: aggregate omnibus/cluster under category-by-year permutations",
    ),
    "strata-era": (
        "robustness",
        "src/analysis/audit/run_threshold_surprise_probe.py",
        DATA + [
            "--macro", MACRO, "--mapping", MAPPING, "--draws", "50000",
            "--strata", "category-era",
            "--output-dir",
            "output/reproduce/threshold_surprise_probe/strata_era",
        ],
        "Stratified null: aggregate omnibus/cluster under category-by-era permutations",
    ),
    "ex2020-category": (
        "robustness",
        "src/analysis/audit/run_surprise_category_probe.py",
        DATA + [
            "--draws", "1000", "--start", "2021-01-01",
            "--output-dir",
            "output/reproduce/threshold_surprise_probe/ex2020_category",
        ],
        "Battery: per-category probe ex-2020 with FDR",
    ),
    "ex2020-anchor": (
        "robustness",
        "src/analysis/robustness/run_surprise_base_anchor_sweep.py",
        DATA + [
            "--draws", "1000", "--start", "2021-01-01",
            "--output-dir",
            "output/reproduce/threshold_surprise_probe/ex2020_anchor",
        ],
        "Battery: base-anchor sweep ex-2020",
    ),
    "orderflow": (
        "extensions",
        "src/analysis/extensions/run_ofi_audit.py",
        ["--draws", "1000", "--power-draws", "400",
         "--seeds", *[str(s) for s in range(1, 21)]],
        "Order-flow channel: the audit on signed-volume imbalance instead of price",
    ),
    "liquidity": (
        "extensions",
        "src/analysis/extensions/run_liquidity_audit.py",
        ["--draws", "1000", "--power-draws", "400",
         "--seeds", *[str(s) for s in range(1, 21)]],
        "Liquidity battery: volume and price-impact activity against the surprise",
    ),
    "michigan": (
        "extensions",
        "src/analysis/extensions/run_michigan_2013.py",
        [],
        "2013 Michigan early-access benchmark on IVE, run with the paper's detector",
    ),
    "price-oos": (
        "extensions",
        "src/analysis/extensions/run_price_oos.py",
        [],
        "Price channel on the extended 2020-2026 sample (the order-flow comparison)",
    ),
}

GROUPS = ["audit", "validation", "robustness", "extensions"]

# ---------------------------------------------------------------------------
# Figures: regenerated from artifacts/ via src/figures/run_paper_figures.py.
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

# Extension figures, regenerated from artifacts/ via
# src/analysis/extensions/run_extension_figures.py (needs the orderflow, price-oos,
# and michigan stages to have produced their artifacts).
EXT_FIGURES = {
    "channels": "fig_channels",
    "michigan-2013": "fig_michigan_2013",
}

# ---------------------------------------------------------------------------
# Tables: every table in the paper, printed from the reference artifacts.
# ---------------------------------------------------------------------------
TABLES = {
    "aggregate": (
        "artifacts/threshold_surprise_probe/surprise_probe_summary.csv",
        "Aggregate surprise audit (n, max statistic, null p95, min q, onset)",
    ),
    "strata-year": (
        "artifacts/threshold_surprise_probe/strata_year/surprise_probe_summary.csv",
        "Aggregate audit under category-by-year permutation strata",
    ),
    "strata-era": (
        "artifacts/threshold_surprise_probe/strata_era/surprise_probe_summary.csv",
        "Aggregate audit under category-by-era permutation strata",
    ),
    "support": (
        "artifacts/threshold_surprise_probe/subcategory_counts_extended.csv",
        "Event universe and per-category support",
    ),
    "descriptive-stats": (
        "artifacts/threshold_surprise_probe/descriptive_stats.csv",
        "Descriptive statistics (N, mean, sd, min, P25, median, P75, max)",
    ),
    "plumbing": (
        "artifacts/threshold_surprise_probe/surprise_plumbing_tests.csv",
        "Validity controls (real data, shuffled labels, perfect leakage)",
    ),
    "power": (
        "artifacts/threshold_surprise_probe/surprise_power_multiseed.csv",
        "Multi-seed detection grid (the certified floor)",
    ),
    "power-onset": (
        "artifacts/threshold_surprise_probe/surprise_power_onset_grid.csv",
        "Detection grid by injected strength and planted onset (the floor's scope)",
    ),
    "power-onset-ramp": (
        "artifacts/threshold_surprise_probe/surprise_power_onset_grid_ramp.csv",
        "The same grid for a build-toward-release footprint",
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
    "sign-aligned": (
        "artifacts/threshold_surprise_probe/sign_aligned_aggregate.csv",
        "Cross-fitted sign-aligned aggregate test (both directions)",
    ),
    "sign-aligned-power": (
        "artifacts/threshold_surprise_probe/sign_aligned_power.csv",
        "Certified detection floor of the sign-aligned test",
    ),
    "kappa-bound": (
        "artifacts/threshold_surprise_probe/kappa_bound.csv",
        "Surprise-reliability kappa lower bound and floor multiplier",
    ),
    "subperiod": (
        "artifacts/threshold_surprise_probe/surprise_subperiod.csv",
        "Subperiod rerun: full null, ex-2020 candidate, 2020-only underpowered",
    ),
    "subperiod-spearman": (
        "artifacts/threshold_surprise_probe/surprise_subperiod_spearman.csv",
        "Battery check: rank statistic on the ex-2020 candidate (no cluster)",
    ),
    "subperiod-signaligned": (
        "artifacts/threshold_surprise_probe/surprise_subperiod_signaligned.csv",
        "Battery check: same-sample sign alignment (max falls 0.089 to 0.045)",
    ),
    "subperiod-split": (
        "artifacts/threshold_surprise_probe/surprise_subperiod_split.csv",
        "Battery check: 2021-22 vs 2023-25 split (signal only in 2021-22)",
    ),
    "subperiod-disjoint-fwd": (
        "artifacts/threshold_surprise_probe/surprise_subperiod_signdisjoint_fwd.csv",
        "Battery check: 2021-22 signs applied out-of-period to 2023-25 (null)",
    ),
    "subperiod-disjoint-rev": (
        "artifacts/threshold_surprise_probe/surprise_subperiod_signdisjoint_rev.csv",
        "Battery check: 2023-25 signs applied out-of-period to 2021-22 (null)",
    ),
    "ex2020-category": (
        "artifacts/threshold_surprise_probe/ex2020_category/surprise_category_probe.csv",
        "Battery check: per-category probe ex-2020 with FDR (no survivor)",
    ),
    "ex2020-anchor": (
        "artifacts/threshold_surprise_probe/ex2020_anchor/surprise_base_anchor_sweep.csv",
        "Battery check: base-anchor sweep ex-2020 (detection only at -180)",
    ),
    "orderflow": (
        "artifacts/channels/ofi_curve.csv",
        "Order-flow channel information curves (full and through 2025-06)",
    ),
    "price-oos": (
        "artifacts/channels/price_curve.csv",
        "Price channel information curves (full, through 2025-06, and hold-out)",
    ),
    "liquidity": (
        "artifacts/channels/liquidity_curves.csv",
        "Liquidity battery curves (log-volume, dollar volume, price-impact)",
    ),
    "orderflow-power": (
        "artifacts/channels/ofi_power_multiseed.csv",
        "Order-flow multi-seed power grid",
    ),
    "liquidity-power": (
        "artifacts/channels/liquidity_power_multiseed.csv",
        "Liquidity multi-seed power grid",
    ),
    "michigan": (
        "artifacts/benchmark/michigan_2013_curve.csv",
        "2013 Michigan benchmark information curve, before vs after the shutdown",
    ),
}

STAGE_REFERENCE_DIRS = {
    "descriptive-stats": (
        "artifacts/threshold_surprise_probe/descriptive_stats.csv",
        "output/reproduce/threshold_surprise_probe/descriptive_stats.csv",
    ),
    "strata-year": (
        "artifacts/threshold_surprise_probe/strata_year",
        "output/reproduce/threshold_surprise_probe/strata_year",
    ),
    "strata-era": (
        "artifacts/threshold_surprise_probe/strata_era",
        "output/reproduce/threshold_surprise_probe/strata_era",
    ),
    "ex2020-category": (
        "artifacts/threshold_surprise_probe/ex2020_category",
        "output/reproduce/threshold_surprise_probe/ex2020_category",
    ),
    "ex2020-anchor": (
        "artifacts/threshold_surprise_probe/ex2020_anchor",
        "output/reproduce/threshold_surprise_probe/ex2020_anchor",
    ),
}


def _run_stage(name: str, draws: str | None, quick: bool) -> int:
    group, script, args, desc = STAGES[name]
    args = list(args)
    if quick:
        draws = draws or "100"
        if "--seeds" in args:
            i = args.index("--seeds")
            j = i + 1
            while j < len(args) and not args[j].startswith("--"):
                j += 1
            args = args[: i + 1] + ["1", "2"] + args[j:]
    if draws and "--draws" in args:
        args[args.index("--draws") + 1] = draws
    print(f"\n=== [{group}] {name}: {desc}")
    print("    " + " ".join([script] + args))
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.call([sys.executable, script] + args, cwd=ROOT, env=env)


def _read_manifest() -> dict[str, str]:
    manifest_path = ROOT / MANIFEST
    if not manifest_path.exists():
        sys.exit(f"no manifest at {MANIFEST}; create it with: "
                 f"python reproduce.py verify --update")
    expected: dict[str, str] = {}
    for line in manifest_path.read_text().splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            expected[rel.strip()] = digest
    return expected


def _compare_stage_outputs(name: str, expected: dict[str, str]) -> None:
    if name not in STAGE_REFERENCE_DIRS:
        print(f"compare-reference: no reference-output mapping for {name}; skipped")
        return
    ref_dir, scratch_dir = STAGE_REFERENCE_DIRS[name]
    prefix = ref_dir.rstrip("/") + "/"
    refs = sorted(rel for rel in expected if rel.startswith(prefix))
    if ref_dir in expected:
        refs.append(ref_dir)
    if not refs:
        sys.exit(f"compare-reference: no manifest entries under {ref_dir}")

    mismatched: list[str] = []
    missing: list[str] = []
    for rel in refs:
        scratch_rel = scratch_dir.rstrip("/") + rel[len(ref_dir):]
        scratch_path = ROOT / scratch_rel
        if not scratch_path.exists():
            missing.append(scratch_rel)
        elif _sha256(scratch_path) != expected[rel]:
            mismatched.append(scratch_rel)

    if missing or mismatched:
        for rel in missing:
            print(f"COMPARE MISSING  {rel}")
        for rel in mismatched:
            print(f"COMPARE MISMATCH {rel}")
        sys.exit(f"compare-reference FAILED for {name}")
    print(f"compare-reference: {name} matched {len(refs)} reference artifact(s)")


def cmd_run(target: str, draws: str | None, quick: bool, compare_reference: bool) -> None:
    if target == "all":
        names = list(STAGES)
    elif target in GROUPS:
        names = [n for n, s in STAGES.items() if s[0] == target]
    elif target in STAGES:
        names = [target]
    else:
        sys.exit(f"unknown stage or group: {target!r} (see: python reproduce.py list)")
    failed = [n for n in names if _run_stage(n, draws, quick) != 0]
    if failed:
        sys.exit(f"\nFAILED: {', '.join(failed)}")
    if compare_reference:
        expected = _read_manifest()
        for n in names:
            _compare_stage_outputs(n, expected)
    print(f"\nAll {len(names)} stage(s) completed.")


def cmd_figures(name: str | None, no_tex: bool) -> None:
    sys.path.insert(0, str(ROOT))
    from src.figures import run_paper_figures as m

    # Rebind the module's paths to this repository's layout.
    m.SURPRISE = ROOT / "artifacts" / "threshold_surprise_probe"
    m.PROBE = ROOT / "artifacts" / "threshold_probe"
    m.FIGS = ROOT / "output" / "figures"
    m.FIGS.mkdir(parents=True, exist_ok=True)
    m._style()
    if no_tex:
        import matplotlib.pyplot as plt
        plt.rcParams["text.usetex"] = False
    all_figs = {**FIGURES, **EXT_FIGURES}
    names = [name] if name else list(all_figs)
    ext = None
    for n in names:
        if n in FIGURES:
            print(f"figure {n}:")
            getattr(m, FIGURES[n])()
        elif n in EXT_FIGURES:
            if ext is None:
                from src.analysis.extensions import run_extension_figures as ext
                ext.figstyle.apply()
                if no_tex:
                    import matplotlib.pyplot as plt
                    plt.rcParams["text.usetex"] = False
            print(f"figure {n}:")
            getattr(ext, EXT_FIGURES[n])()
        else:
            sys.exit(f"unknown figure: {n!r} (choices: {', '.join(all_figs)})")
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


MANIFEST = "artifacts/SHA256SUMS.txt"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _reference_artifacts() -> list[Path]:
    """Reference CSV and JSON artifacts under artifacts/, the outputs the paper cites."""
    return sorted(
        p
        for p in (ROOT / "artifacts").rglob("*")
        if p.is_file() and p.suffix in {".csv", ".json"}
    )


def cmd_verify(update: bool) -> None:
    files = _reference_artifacts()
    if update:
        manifest_path = ROOT / MANIFEST
        lines = [f"{_sha256(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
        manifest_path.write_text("\n".join(lines) + "\n")
        print(f"Wrote {len(lines)} checksums to {MANIFEST}")
        return
    expected = _read_manifest()
    present = {p.relative_to(ROOT).as_posix() for p in files}
    ok = mismatched = missing = 0
    for rel, digest in sorted(expected.items()):
        path = ROOT / rel
        if not path.exists():
            print(f"MISSING  {rel}")
            missing += 1
        elif _sha256(path) == digest:
            ok += 1
        else:
            print(f"MISMATCH {rel}")
            mismatched += 1
    unlisted = sorted(present - set(expected))
    for rel in unlisted:
        print(f"UNLISTED {rel}")
    print(f"\n{ok} ok, {mismatched} mismatched, {missing} missing, "
          f"{len(unlisted)} unlisted (of {len(expected)} in manifest)")
    if mismatched or missing:
        sys.exit("verification FAILED: reference artifacts have drifted from the manifest")
    if unlisted:
        sys.exit("verification INCOMPLETE: new artifacts are not in the manifest "
                 "(refresh it with: python reproduce.py verify --update)")
    print("All reference artifacts match the manifest.")


def cmd_list() -> None:
    print("Stages (python reproduce.py run <stage|group|all>):")
    for g in GROUPS:
        print(f"  [{g}]")
        for n, (grp, _, _, desc) in STAGES.items():
            if grp == g:
                print(f"    {n:<20} {desc}")
    print("\nFigures (python reproduce.py figures [--name X]):")
    for n in {**FIGURES, **EXT_FIGURES}:
        print(f"    {n}")
    print("\nTables (python reproduce.py tables [--name X]):")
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
    p_run.add_argument("--compare-reference", action="store_true",
                       help="after the run, compare mapped scratch outputs against artifacts/")
    p_fig = sub.add_parser("figures", help="regenerate audit figures from artifacts/")
    p_fig.add_argument("--name", help="regenerate a single figure")
    p_fig.add_argument("--no-tex", action="store_true",
                       help="render without LaTeX text (no TeX installation needed)")
    p_tab = sub.add_parser("tables", help="print the paper's tables from artifacts/")
    p_tab.add_argument("--name", help="print a single table")
    p_ver = sub.add_parser("verify", help="check reference artifacts against the SHA-256 manifest")
    p_ver.add_argument("--update", action="store_true",
                       help="rewrite the manifest from the current artifacts/")
    a = parser.parse_args()
    if a.command == "list":
        cmd_list()
    elif a.command == "run":
        cmd_run(a.target, a.draws, a.quick, a.compare_reference)
    elif a.command == "figures":
        cmd_figures(a.name, a.no_tex)
    elif a.command == "tables":
        cmd_tables(a.name)
    elif a.command == "verify":
        cmd_verify(a.update)


if __name__ == "__main__":
    main()
