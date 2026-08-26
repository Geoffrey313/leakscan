"""Strength-by-onset certification grid for the aggregate leakage probe.

The published detection grid varies only the strength of the planted leak, at a
single onset of minus sixty minutes. Detection under the two-offset cluster rule
also depends on how many offsets the leak occupies, so a leak that starts late
faces a mechanically harder test. This stage adds that second dimension: it
plants the same graded strengths at several onsets and reports, for each
combination, the share of seeds in which the test fires and the onset it
recovers. The certified floor can then be quoted with the range of footprints it
covers.

Inputs: the shipped price series and subcategory panel, read through the
threshold surprise probe's sample builder.
Outputs: a strength-by-onset detection grid and its per-seed detail, written to
the artifacts directory. The published single-onset artifacts are never touched.

Serves the certification-scope statement in the statistical power section.
"""

from __future__ import annotations

import argparse
import os
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.audit.run_threshold_surprise_probe import (
    DEFAULT_MACRO,
    DEFAULT_MAPPING,
    _build_samples,
    _load_prices,
    _load_surprise,
)
from src.analysis.validation.injection_certification import (
    FOOTPRINT_SHAPES,
    absolute_correlation_curve,
    certify_cell,
    inject_leakage,
)

OFFSETS = list(range(-175, 0, 5))
RECOVERY_TOLERANCE_MINUTES = 10

_sample: dict[str, object] = {}


def _certify(task: tuple[str, int, float, int]) -> dict[str, object]:
    """Worker entry point: certify one (footprint, onset, strength, seed) cell."""
    form, onset, strength, seed = task
    result = certify_cell(
        _sample["signed_moves"],
        _sample["target"],
        _sample["offset_scale"],
        _sample["groups"],
        OFFSETS,
        _sample["footprints"][(form, onset)],
        strength,
        seed,
        _sample["draws"],
        min_cluster=_sample["min_cluster"],
        alpha=_sample["alpha"],
        observed=_sample["observed"][(form, onset, strength)],
    )
    tau = result["tau_hat"]
    return {
        "form": form,
        "inject_onset": onset,
        "beta": strength,
        "seed": seed,
        "detected": result["detected"],
        "tau_hat": tau,
        "onset_recovered": tau != "none" and tau <= onset + RECOVERY_TOLERANCE_MINUTES,
        "min_q_value": result["min_q_value"],
        "observed_max_stat": result["observed_max_stat"],
        "null_max_stat_p95": result["null_max_stat_p95"],
    }


def _summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-seed detail to one row per (footprint, onset, strength)."""
    rows = []
    for (form, onset, beta), cell in detail.groupby(
        ["form", "inject_onset", "beta"], sort=True
    ):
        fired = cell[cell["detected"]]
        recovered_taus = sorted(fired["tau_hat"].tolist())
        rows.append(
            {
                "form": form,
                "inject_onset": onset,
                "beta": beta,
                "detection_rate": len(fired) / len(cell),
                "n_seeds": len(cell),
                "n_detected": len(fired),
                "modal_tau_hat": (
                    "none" if not recovered_taus else min(set(recovered_taus), key=lambda t: (-recovered_taus.count(t), t))
                ),
                "tau_hat_min": "none" if not recovered_taus else recovered_taus[0],
                "tau_hat_max": "none" if not recovered_taus else recovered_taus[-1],
                "onset_recovered_rate": (
                    float("nan") if fired.empty else fired["onset_recovered"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-data", type=Path, required=True)
    parser.add_argument("--price-column", default="Close")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--base-offset", type=int, default=-180)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 101)))
    parser.add_argument("--onsets", type=int, nargs="+", default=[-120, -60, -30, -15])
    parser.add_argument(
        "--betas", type=float, nargs="+", default=[0.0, 0.075, 0.10, 0.125, 0.15, 0.20]
    )
    parser.add_argument("--forms", nargs="+", default=["level"], choices=list(FOOTPRINT_SHAPES))
    parser.add_argument("--min-cluster", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--output-prefix", default="surprise_power_onset_grid")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/threshold_surprise_probe"),
    )
    args = parser.parse_args()

    surprises = _load_surprise(DEFAULT_MACRO, DEFAULT_MAPPING)
    prices = _load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(
        panel["datetime_occurrence"], errors="coerce"
    )
    occurrences = panel.dropna().drop_duplicates()
    samples = _build_samples(
        surprises, occurrences, prices, OFFSETS, args.base_offset
    )

    target = samples["surprise_z"].to_numpy(float)
    signed_moves = np.column_stack(
        [samples[f"S_{o}"].to_numpy(float) for o in OFFSETS]
    )
    offset_scale = np.nanstd(signed_moves, axis=0)
    subcategories = samples["subcategory"].to_numpy()
    groups = [
        np.where(subcategories == c)[0] for c in samples["subcategory"].unique()
    ]

    footprints = {
        (form, onset): FOOTPRINT_SHAPES[form](OFFSETS, onset)
        for form, onset in product(args.forms, args.onsets)
    }
    observed = {
        (form, onset, beta): absolute_correlation_curve(
            inject_leakage(
                signed_moves, target, offset_scale, footprints[(form, onset)], beta
            ),
            target,
        )
        for (form, onset), beta in product(footprints, args.betas)
    }

    _sample.update(
        signed_moves=signed_moves,
        target=target,
        offset_scale=offset_scale,
        groups=groups,
        footprints=footprints,
        observed=observed,
        draws=args.draws,
        min_cluster=args.min_cluster,
        alpha=args.alpha,
    )

    tasks = [
        (form, onset, beta, seed)
        for form, onset, beta, seed in product(
            args.forms, args.onsets, args.betas, args.seeds
        )
    ]
    print(
        f"n_events={len(target)}  forms={args.forms}  onsets={args.onsets}  "
        f"betas={args.betas}  seeds={len(args.seeds)}  draws={args.draws}  "
        f"cells={len(tasks)}  workers={args.workers}"
    )
    if args.workers > 1:
        with Pool(args.workers) as pool:
            rows = pool.map(_certify, tasks, chunksize=1)
    else:
        rows = [_certify(task) for task in tasks]

    detail = pd.DataFrame(rows).sort_values(
        ["form", "inject_onset", "beta", "seed"], kind="stable"
    )
    grid = _summarise(detail)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = args.output_dir / f"{args.output_prefix}.csv"
    detail_path = args.output_dir / f"{args.output_prefix}_detail.csv"
    grid.to_csv(grid_path, index=False)
    detail.to_csv(detail_path, index=False)

    print("\nStrength-by-onset detection grid:")
    print(grid.to_string(index=False))
    print(f"\nsaved -> {grid_path}")
    print(f"saved -> {detail_path}")


if __name__ == "__main__":
    main()
