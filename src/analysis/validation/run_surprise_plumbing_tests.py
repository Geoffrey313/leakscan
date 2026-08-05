"""End-to-end plumbing tests for the Y_surprise leakage detector.

These are not additional empirical claims; they validate that the detector is
capable of firing when leakage is present and stays silent when labels are
randomized.

Tests:

- real_data: observed pre-event prices versus official surprise.
- shuffled_labels: surprise labels are permuted within subcategory.
- perfect_leakage: the surprise itself is planted into the pre-event feature
  curve from a known onset.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_PROBE = Path("src/analysis/audit/run_threshold_surprise_probe.py")


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _abscorr_curve(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.full(S.shape[1], np.nan)
    for j in range(S.shape[1]):
        col = S[:, j]
        mask = np.isfinite(col) & np.isfinite(y)
        if mask.sum() < 3:
            continue
        x, yy = col[mask], y[mask]
        if np.std(x) <= 0 or np.std(yy) <= 0:
            continue
        out[j] = abs(np.corrcoef(x, yy)[0, 1])
    return out


def _within_perm(y: np.ndarray, groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    out = y.copy()
    for idx in groups:
        out[idx] = rng.permutation(y[idx])
    return out


def _tau_hat(sig: np.ndarray, offsets: list[int], min_cluster: int) -> int | None:
    for i in range(len(offsets)):
        if i + min_cluster <= len(offsets) and np.all(sig[i : i + min_cluster]):
            return offsets[i]
    return None


def _run_curve(
    S: np.ndarray,
    y: np.ndarray,
    groups: list[np.ndarray],
    offsets: list[int],
    draws: int,
    seed: int,
    min_cluster: int,
) -> dict[str, object]:
    observed = _abscorr_curve(S, y)
    rng = np.random.default_rng(seed)
    null_max = np.array(
        [
            np.nanmax(_abscorr_curve(S, _within_perm(y, groups, rng)))
            for _ in range(draws)
        ]
    )
    q = np.array([(1.0 + np.sum(null_max >= stat)) / (draws + 1.0) for stat in observed])
    sig = q <= 0.05
    tau = _tau_hat(sig, offsets, min_cluster)
    max_idx = int(np.nanargmax(observed))
    return {
        "tau_hat": "none" if tau is None else tau,
        "min_q_value": float(np.nanmin(q)),
        "observed_max_stat": float(np.nanmax(observed)),
        "offset_at_observed_max": offsets[max_idx],
        "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
        "n_significant_offsets": int(np.nansum(sig)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--price-data",
        type=Path,
        default=Path(
            "results/NASDAQ-F15-L180-2020/processed_data/intermediate/concatenated_price_data.csv"
        ),
    )
    parser.add_argument("--price-column", default="Close")
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path("results/NASDAQ-F15-L180-2020/processed_data/subcategory_zscore_panel.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"))
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--perfect-onset", type=int, default=-30)
    parser.add_argument("--min-cluster", type=int, default=2)
    args = parser.parse_args()

    probe = _load_probe()
    offsets = list(range(-175, 0, 5))
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    price_map = probe._load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occurrences = panel.dropna().drop_duplicates()
    samples = probe._build_samples(surprises, occurrences, price_map, offsets, -180)

    y = samples["surprise_z"].to_numpy(dtype=float)
    S = np.column_stack([samples[f"S_{offset}"].to_numpy(dtype=float) for offset in offsets])
    groups = [
        np.where(samples["subcategory"].to_numpy() == subcategory)[0]
        for subcategory in samples["subcategory"].unique()
    ]

    rng = np.random.default_rng(args.seed)
    y_shuffled = _within_perm(y, groups, rng)

    S_perfect = S.copy()
    inject_mask = np.array([offset >= args.perfect_onset for offset in offsets], dtype=bool)
    S_perfect[:, inject_mask] = y[:, None]

    tests = [
        (
            "real_data",
            "Observed pre-event price moves versus official surprise",
            "tau_hat=none; isolated hits allowed by scan noise",
            S,
            y,
        ),
        (
            "shuffled_labels",
            "Surprise labels permuted within subcategory",
            "tau_hat=none",
            S,
            y_shuffled,
        ),
        (
            "perfect_leakage",
            f"Official surprise planted into S(t) from {args.perfect_onset} minutes",
            f"tau_hat={args.perfect_onset}",
            S_perfect,
            y,
        ),
    ]

    rows: list[dict[str, object]] = []
    for idx, (name, description, expected, test_S, test_y) in enumerate(tests):
        result = _run_curve(
            test_S,
            test_y,
            groups,
            offsets,
            args.draws,
            args.seed + idx + 1,
            args.min_cluster,
        )
        rows.append(
            {
                "test": name,
                "description": description,
                "expected": expected,
                "n_events": len(y),
                **result,
            }
        )

    out = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "surprise_plumbing_tests.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
