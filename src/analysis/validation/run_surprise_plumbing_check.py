"""Method-validity (plumbing) check for the Y_surprise leakage probe.

Answers the question: is the null trustworthy, or is the detector simply blind?
Runs three end-to-end controls on the real joined data:

  A. Real data          -> the actual result (reference).
  B. Perfect leakage    -> a feature that literally IS the surprise, planted at a
                           known offset; the method MUST detect it there.
  C. Shuffled labels    -> surprise randomly permuted; the method MUST stay null.

If B detects at the planted offset and C stays null, the full pipeline
(join -> feature build -> statistic -> within-category null -> onset detection)
is sound, so a real-data null reflects the market, not a broken method.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_PROBE = Path("src/analysis/audit/run_threshold_surprise_probe.py")


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _curve(M, y):
    out = np.full(M.shape[1], np.nan)
    for j in range(M.shape[1]):
        col = M[:, j]
        mask = np.isfinite(col) & np.isfinite(y)
        if mask.sum() < 3:
            continue
        x, v = col[mask], y[mask]
        if np.std(x) <= 0 or np.std(v) <= 0:
            continue
        out[j] = abs(np.corrcoef(x, v)[0, 1])
    return out


def _within_perm(y, groups, rng):
    p = y.copy()
    for idx in groups:
        p[idx] = rng.permutation(y[idx])
    return p


def _q_values(M, y, groups, draws, rng):
    obs = _curve(M, y)
    null_max = np.array([np.nanmax(_curve(M, _within_perm(y, groups, rng))) for _ in range(draws)])
    q = np.array([(1.0 + np.sum(null_max >= s)) / (draws + 1.0) for s in obs])
    return obs, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plant-offset", type=int, default=-30)
    ap.add_argument("--plant-noise", type=float, default=0.3)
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
    groups = [np.where(samples["subcategory"].to_numpy() == c)[0]
              for c in samples["subcategory"].unique()]
    n = len(y)

    rng = np.random.default_rng(args.seed)
    rows = []

    # A. real data
    _, qa = _q_values(S, y, groups, args.draws, rng)
    rows.append({"test": "A_real_data", "min_q": float(np.nanmin(qa)),
                 "n_significant": int(np.nansum(qa <= 0.05)),
                 "expectation": "reference", "pass": None})

    # B. perfect leakage planted at plant-offset
    Sp = S.copy()
    j = offsets.index(args.plant_offset)
    Sp[:, j] = y + np.random.default_rng(args.seed + 1).normal(0, args.plant_noise, n)
    obsb, qb = _q_values(Sp, y, groups, args.draws, rng)
    sig_b = [offsets[i] for i in range(len(offsets)) if qb[i] <= 0.05]
    rows.append({"test": "B_perfect_leakage", "min_q": float(np.nanmin(qb)),
                 "n_significant": len(sig_b),
                 "expectation": f"detect at {args.plant_offset}",
                 "pass": bool(args.plant_offset in sig_b),
                 "stat_at_plant": float(obsb[j])})

    # C. shuffled labels
    ysh = np.random.default_rng(args.seed + 7).permutation(y)
    _, qc = _q_values(S, ysh, groups, args.draws, rng)
    rows.append({"test": "C_shuffled_labels", "min_q": float(np.nanmin(qc)),
                 "n_significant": int(np.nansum(qc <= 0.05)),
                 "expectation": "null (no false positive)",
                 "pass": bool(np.nanmin(qc) > 0.05)})

    result = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "surprise_plumbing_check.csv", index=False)
    print(f"n_events={n}  draws={args.draws}  plant_offset={args.plant_offset}\n")
    print(result.to_string(index=False))
    verdict = (bool(rows[1]["pass"]) and bool(rows[2]["pass"]))
    print("\nMETHOD VALID:", "YES -- detects planted leakage, null on shuffled" if verdict
          else "NO -- see failing control")


if __name__ == "__main__":
    main()
