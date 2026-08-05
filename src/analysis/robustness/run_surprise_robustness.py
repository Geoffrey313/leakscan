"""Robustness layer for the Y_surprise aggregate null.

(1) Multi-seed power curve: confirm the detectable-effect floor is stable across
    random seeds, not a single-seed artifact.
(2) Alternative statistic: rerun the aggregate null with Spearman rank correlation
    (robust to monotone nonlinearity / outliers) to confirm the null is not a
    Pearson-specific artifact.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

_PROBE = Path("src/analysis/audit/run_threshold_surprise_probe.py")


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _abscorr_curve(S, y):
    out = np.full(S.shape[1], np.nan)
    for j in range(S.shape[1]):
        c = S[:, j]
        m = np.isfinite(c) & np.isfinite(y)
        if m.sum() < 3:
            continue
        x, yy = c[m], y[m]
        if np.std(x) <= 0 or np.std(yy) <= 0:
            continue
        out[j] = abs(np.corrcoef(x, yy)[0, 1])
    return out


def _within_perm(y, groups, rng):
    p = y.copy()
    for idx in groups:
        p[idx] = rng.permutation(y[idx])
    return p


def _tau(sig, offsets, k=2):
    for i in range(len(offsets)):
        if i + k <= len(offsets) and np.all(sig[i : i + k]):
            return offsets[i]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--inject-onset", type=int, default=-60)
    ap.add_argument("--betas", type=float, nargs="+",
                    default=[0.0, 0.075, 0.10, 0.125, 0.15, 0.20])
    ap.add_argument("--output-dir", type=Path,
                    default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"))
    args = ap.parse_args()

    probe = _load_probe()
    offsets = list(range(-175, 0, 5))
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    pm = probe._load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()
    samples = probe._build_samples(surprises, occ, pm, offsets, -180)

    y = samples["surprise_z"].to_numpy(float)
    S = np.column_stack([samples[f"S_{o}"].to_numpy(float) for o in offsets])
    sigma_S = np.nanstd(S, axis=0)
    groups = [np.where(samples["subcategory"].to_numpy() == c)[0]
              for c in samples["subcategory"].unique()]
    inj = np.array([o >= args.inject_onset for o in offsets])
    n = len(y)

    # (1) multi-seed power curve, with a per-seed detail archive so the
    # "onset recovered in every detection" claim is reproducible from artifacts.
    power_rows = []
    detail_rows = []
    for beta in args.betas:
        add = np.zeros_like(S)
        add[:, inj] = beta * y[:, None] * sigma_S[None, inj]
        Sc = S + add
        detections = 0
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            obs = _abscorr_curve(Sc, y)
            nmax = np.array([np.nanmax(_abscorr_curve(Sc, _within_perm(y, groups, rng)))
                             for _ in range(args.draws)])
            q = np.array([(1.0 + np.sum(nmax >= s)) / (args.draws + 1.0) for s in obs])
            tau = _tau(q <= 0.05, offsets)
            if tau is not None:
                detections += 1
            detail_rows.append({
                "beta": beta,
                "seed": seed,
                "detected": tau is not None,
                "tau_hat": "none" if tau is None else tau,
                "min_q_value": float(np.nanmin(q)),
                "observed_max_stat": float(np.nanmax(obs)),
                "null_max_stat_p95": float(np.nanquantile(nmax, 0.95)),
            })
        power_rows.append({"beta": beta, "detection_rate": detections / len(args.seeds),
                           "n_seeds": len(args.seeds)})
    power = pd.DataFrame(power_rows)
    detail = pd.DataFrame(detail_rows)

    # (2) alternative statistic: Spearman (rank) correlation, aggregate null
    Sr = np.copy(S)
    for j in range(S.shape[1]):
        col = Sr[:, j]
        m = np.isfinite(col)
        col[m] = rankdata(col[m])
        Sr[:, j] = col
    yr = rankdata(y).astype(float)
    rng = np.random.default_rng(args.seeds[0])
    obs_sp = _abscorr_curve(Sr, yr)
    nmax_sp = np.array([np.nanmax(_abscorr_curve(Sr, _within_perm(yr, groups, rng)))
                        for _ in range(args.draws)])
    q_sp = np.array([(1.0 + np.sum(nmax_sp >= s)) / (args.draws + 1.0) for s in obs_sp])
    spear = {
        "statistic": "spearman_abs",
        "tau_hat": "none" if _tau(q_sp <= 0.05, offsets) is None else _tau(q_sp <= 0.05, offsets),
        "min_q_value": float(np.nanmin(q_sp)),
        "observed_max_stat": float(np.nanmax(obs_sp)),
        "null_max_stat_p95": float(np.nanquantile(nmax_sp, 0.95)),
        "n_events": n,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    power.to_csv(args.output_dir / "surprise_power_multiseed.csv", index=False)
    detail.to_csv(args.output_dir / "surprise_power_multiseed_detail.csv", index=False)
    pd.DataFrame([spear]).to_csv(args.output_dir / "surprise_spearman_null.csv", index=False)
    print(f"n_events={n}  seeds={args.seeds}  draws={args.draws}\n")
    print("(1) Multi-seed power curve (detection rate vs injected leakage):")
    print(power.to_string(index=False))
    print("\n(2) Alternative statistic, Spearman rank correlation, aggregate null:")
    print(pd.DataFrame([spear]).to_string(index=False))


if __name__ == "__main__":
    main()
