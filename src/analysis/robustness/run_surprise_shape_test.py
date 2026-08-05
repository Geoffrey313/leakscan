"""Test the game-theoretic shape prediction for pre-release leakage.

Kyle-style informed trading predicts more than "a footprint exists somewhere": as
strategic positions accumulate, the information a leak leaves in prices should
*strengthen toward the announcement*. That is a testable statement about the shape
of the information curve I(t), not just its level.

We define a build-toward-event trend statistic
    T = corr( offset_t , I(t) ),   offset increasing toward 0,
so T > 0 means I(t) rises as the release approaches. The null permutes the surprise
within subcategory and recomputes T over the whole curve. We report:

  (1) observed T and its permutation p-value on the real data, and
  (2) the same test on a RAMP injection (leakage that grows linearly from an onset
      toward t=0), which is the shape the theory actually predicts, to confirm the
      trend test fires when a building footprint is present.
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
        x, v = c[m], y[m]
        if np.std(x) <= 0 or np.std(v) <= 0:
            continue
        out[j] = abs(np.corrcoef(x, v)[0, 1])
    return out


def _trend_stat(curve, offsets):
    """Spearman correlation between offset (toward 0) and I(t); >0 = builds to event."""
    m = np.isfinite(curve)
    if m.sum() < 4:
        return np.nan
    off = rankdata(np.asarray(offsets)[m])
    val = rankdata(curve[m])
    if np.std(off) <= 0 or np.std(val) <= 0:
        return np.nan
    return float(np.corrcoef(off, val)[0, 1])


def _within_perm(y, groups, rng):
    p = y.copy()
    for idx in groups:
        p[idx] = rng.permutation(y[idx])
    return p


def _trend_pvalue(S, y, offsets, groups, draws, rng):
    obs_curve = _abscorr_curve(S, y)
    obs_T = _trend_stat(obs_curve, offsets)
    null_T = np.array([
        _trend_stat(_abscorr_curve(S, _within_perm(y, groups, rng)), offsets)
        for _ in range(draws)
    ])
    # one-sided: builds toward the event (T large positive)
    p = (1.0 + np.sum(null_T >= obs_T)) / (draws + 1.0)
    return obs_T, float(p), obs_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ramp-onset", type=int, default=-120)
    ap.add_argument("--ramp-beta", type=float, default=0.15)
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
    n = len(y)

    rng = np.random.default_rng(args.seed)
    obs_T, obs_p, _ = _trend_pvalue(S, y, offsets, groups, args.draws, rng)

    # Ramp injection: weight grows linearly from 0 at the onset to 1 at t=0.
    ramp = np.array([
        max(0.0, (o - args.ramp_onset) / (0.0 - args.ramp_onset)) if o >= args.ramp_onset else 0.0
        for o in offsets
    ])
    Sr = S + args.ramp_beta * y[:, None] * (sigma_S * ramp)[None, :]
    ramp_T, ramp_p, _ = _trend_pvalue(Sr, y, offsets, groups, args.draws, rng)

    rows = [
        {"case": "observed_real_data", "trend_stat": obs_T, "p_value": obs_p,
         "interpretation": "builds toward event?" },
        {"case": f"ramp_injection_beta{args.ramp_beta}_onset{args.ramp_onset}",
         "trend_stat": ramp_T, "p_value": ramp_p,
         "interpretation": "validation: ramp should build toward event"},
    ]
    result = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "surprise_shape_test.csv", index=False)
    print(f"n_events={n}  draws={args.draws}\n")
    print("Build-toward-event trend test  T = corr(offset->0, I(t)):\n")
    print(result.to_string(index=False))
    print(f"\nReal data: T={obs_T:+.3f}, p={obs_p:.3f} "
          f"-> {'builds toward event (leakage-like)' if obs_p<=0.05 else 'no build toward event (consistent with no leakage)'}")
    print(f"Ramp control: T={ramp_T:+.3f}, p={ramp_p:.3f} "
          f"-> {'trend test fires (valid)' if ramp_p<=0.05 else 'trend test did NOT fire'}")


if __name__ == "__main__":
    main()
