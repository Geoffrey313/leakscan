"""Positive control (power test) for the Y_surprise leakage probe.

Injects synthetic surprise-leakage of controlled strength into the pre-event
price path, starting at a known onset, then runs the SAME information-curve test.
This shows (a) that beta=0 reproduces the null and (b) the smallest leakage the
method can detect, and whether it recovers the injection onset. Without this, a
null Y_surprise result cannot be distinguished from an underpowered method.

Injection model: for offsets t >= inject_onset, add beta * z_i * sigma_S(t) to
S_i(t) (the signed pre-event move). Once the surprise leaks into the price at the
onset it persists in the level thereafter, mimicking real information incorporation.
The null permutes the surprise labels exactly as in the real probe.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_PROBE_PATH = Path("src/analysis/audit/run_threshold_surprise_probe.py")


def _load_probe_module():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _abscorr_curve(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    # S: (n, n_offsets) with NaNs allowed; y: (n,)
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


def _tau_hat(sig: np.ndarray, offsets: list[int], min_cluster: int) -> int | None:
    for i in range(len(offsets)):
        if i + min_cluster <= len(offsets) and np.all(sig[i : i + min_cluster]):
            return offsets[i]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-data", type=Path, required=True)
    parser.add_argument("--price-column", default="Close")
    parser.add_argument("--panel", type=Path, default=None)
    parser.add_argument("--base-offset", type=int, default=-180)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--inject-onset", type=int, default=-60)
    parser.add_argument("--min-cluster", type=int, default=2)
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"),
    )
    args = parser.parse_args()

    probe = _load_probe_module()
    offsets = list(range(-175, 0, 5))

    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    price_map = probe._load_prices(args.price_data, args.price_column)
    panel_path = args.panel if args.panel is not None else probe.DEFAULT_PANEL
    panel = pd.read_csv(panel_path, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()
    samples = probe._build_samples(surprises, occ, price_map, offsets, args.base_offset)

    y = samples["surprise_z"].to_numpy(dtype=float)
    S = np.column_stack([samples[f"S_{o}"].to_numpy(dtype=float) for o in offsets])
    sigma_S = np.nanstd(S, axis=0)  # per-offset scale for a ~constant induced SNR
    inject_mask = np.array([o >= args.inject_onset for o in offsets], dtype=bool)
    n = len(y)

    # within-subcategory permutation groups (preserve category composition)
    group_index = [
        np.where(samples["subcategory"].to_numpy() == c)[0]
        for c in samples["subcategory"].unique()
    ]
    rng = np.random.default_rng(args.seed)
    perms = []
    for _ in range(args.draws):
        perm = y.copy()
        for idx in group_index:
            perm[idx] = rng.permutation(y[idx])
        perms.append(perm)

    rows: list[dict[str, object]] = []
    for beta in args.betas:
        add = np.zeros_like(S)
        # inject beta * z_i * sigma_S(t) for offsets at/after the onset
        add[:, inject_mask] = beta * y[:, None] * sigma_S[None, inject_mask]
        S_contaminated = S + add
        observed = _abscorr_curve(S_contaminated, y)
        null_max = np.array(
            [np.nanmax(_abscorr_curve(S_contaminated, perm)) for perm in perms]
        )
        q = np.array([(1.0 + np.sum(null_max >= s)) / (args.draws + 1.0) for s in observed])
        sig = q <= 0.05
        tau = _tau_hat(sig, offsets, args.min_cluster)
        rows.append(
            {
                "beta": beta,
                "detected": tau is not None,
                "tau_hat": "none" if tau is None else tau,
                "inject_onset": args.inject_onset,
                "onset_recovered": (tau is not None and tau <= args.inject_onset + 10),
                "n_significant_offsets": int(np.nansum(sig)),
                "min_q_value": float(np.nanmin(q)),
                "observed_max_stat": float(np.nanmax(observed)),
                "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
            }
        )

    result = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "surprise_power_control.csv"
    result.to_csv(out, index=False)
    print(f"n_events={n}  inject_onset={args.inject_onset}  draws={args.draws}\n")
    print(result.to_string(index=False))
    detected = result[result["detected"]]
    if not detected.empty:
        smallest = detected["beta"].min()
        print(f"\nSmallest detected leakage: beta={smallest}")
    else:
        print("\nNo injected leakage was detected at any tested beta (method underpowered).")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
