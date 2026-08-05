"""Per-category Y_surprise leakage probe + power control.

The aggregate Y_surprise test can dilute leakage concentrated in one event type.
This runs the same information-curve test *within* each high-support category,
with a within-category permutation null, FDR correction across categories, and a
per-category positive control so each category's null is powered, not just assumed.

Base anchor is -120 (recovers 08:30 releases such as jobless_claims that lose the
-180 anchor before the session). Grid is -115..-5.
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


def _bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        k = n - rank + 1
        prev = min(prev, p[idx] * n / k)
        adj[idx] = prev
    return adj.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None, help="subperiod start (inclusive)")
    parser.add_argument("--end", default=None, help="subperiod end (exclusive)")
    parser.add_argument("--price-data", type=Path, required=True)
    parser.add_argument("--price-column", default="Close")
    parser.add_argument("--panel", type=Path, default=None)
    parser.add_argument("--base-offset", type=int, default=-120)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--inject-onset", type=int, default=-60)
    parser.add_argument("--min-cluster", type=int, default=2)
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["crude_oil_inventories", "jobless_claims", "home_sales",
                 "fomc", "cpi", "nonfarm_payrolls", "ppi"],
    )
    parser.add_argument("--betas", type=float, nargs="+",
                        default=[0.0, 0.10, 0.15, 0.20, 0.30, 0.50])
    parser.add_argument("--output-dir", type=Path,
                        default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"))
    args = parser.parse_args()

    probe = _load_probe_module()
    offsets = list(range(args.base_offset + 5, 0, 5))
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    price_map = probe._load_prices(args.price_data, args.price_column)
    panel_path = args.panel if args.panel is not None else probe.DEFAULT_PANEL
    panel = pd.read_csv(panel_path, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()
    if args.start is not None:
        occ = occ[occ["datetime_occurrence"] >= pd.Timestamp(args.start)]
    if args.end is not None:
        occ = occ[occ["datetime_occurrence"] < pd.Timestamp(args.end)]

    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, object]] = []
    power_rows: list[dict[str, object]] = []

    for cat in args.categories:
        occ_c = occ[occ["subcategory"] == cat]
        sup_c = surprises[surprises["subcategory"] == cat]
        samples = probe._build_samples(sup_c, occ_c, price_map, offsets, args.base_offset)
        n = len(samples)
        y = samples["surprise_z"].to_numpy(dtype=float) if n else np.array([])
        if n < 20:
            rows.append({"subcategory": cat, "n_events": n, "tau_hat": "insufficient",
                         "min_q_value": np.nan, "smallest_detectable_beta": np.nan})
            continue
        S = np.column_stack([samples[f"S_{o}"].to_numpy(dtype=float) for o in offsets])
        sigma_S = np.nanstd(S, axis=0)
        perms = [rng.permutation(y) for _ in range(args.draws)]

        # observed (real) test
        observed = _abscorr_curve(S, y)
        null_max = np.array([np.nanmax(_abscorr_curve(S, p)) for p in perms])
        q = np.array([(1.0 + np.sum(null_max >= s)) / (args.draws + 1.0) for s in observed])
        tau = _tau_hat(q <= 0.05, offsets, args.min_cluster)
        rows.append({
            "subcategory": cat, "n_events": n,
            "tau_hat": "none" if tau is None else tau,
            "min_q_value": float(np.nanmin(q)),
            "observed_max_stat": float(np.nanmax(observed)),
            "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
        })

        # per-category power control
        inject_mask = np.array([o >= args.inject_onset for o in offsets])
        smallest = None
        for beta in args.betas:
            add = np.zeros_like(S)
            add[:, inject_mask] = beta * y[:, None] * sigma_S[None, inject_mask]
            Sc = S + add
            obs_c = _abscorr_curve(Sc, y)
            nmax = np.array([np.nanmax(_abscorr_curve(Sc, p)) for p in perms])
            qc = np.array([(1.0 + np.sum(nmax >= s)) / (args.draws + 1.0) for s in obs_c])
            det = _tau_hat(qc <= 0.05, offsets, args.min_cluster) is not None
            power_rows.append({"subcategory": cat, "beta": beta, "detected": det,
                               "min_q_value": float(np.nanmin(qc))})
            if det and smallest is None and beta > 0:
                smallest = beta
        rows[-1]["smallest_detectable_beta"] = smallest

    result = pd.DataFrame(rows)
    # FDR across categories that were actually tested
    tested = result["min_q_value"].notna()
    if tested.any():
        result.loc[tested, "fdr_q_across_categories"] = _bh_fdr(
            result.loc[tested, "min_q_value"].tolist()
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "surprise_category_probe.csv", index=False)
    pd.DataFrame(power_rows).to_csv(
        args.output_dir / "surprise_category_power.csv", index=False)
    print("=== Per-category Y_surprise (base anchor %d, grid %d..-5, %d draws) ===\n"
          % (args.base_offset, offsets[0], args.draws))
    print(result.to_string(index=False))
    print("\n=== Per-category power control (smallest detectable beta) ===")
    print(pd.DataFrame(power_rows).pivot_table(
        index="subcategory", columns="beta", values="detected", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
