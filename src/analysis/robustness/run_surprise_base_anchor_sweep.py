"""Base-anchor robustness for the Y_surprise audit.

Addresses the concern that anchoring the pre-release signal at a far base
($t_{base}=-180$) dilutes a real footprint with pre-onset random-walk noise. We
sweep the base anchor closer to the release and ask whether any signal emerges.

For each base $b$ the grid is truncated to offsets strictly after the base,
$t\in\{b+5,\dots,-5\}$, so that $S_i(t)=\log(P_i(t)/P_i(b))$ never uses a price
later than $t$; this avoids the look-ahead a naive fixed grid would introduce.
Anchoring at $t_{base}=0$ is deliberately excluded, since putting the release
price into the feature would mechanically manufacture correlation with the
surprise.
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

_PROBE = PROJECT_ROOT / "src/analysis/audit/run_threshold_surprise_probe.py"


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _abscorr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) <= 0 or np.std(y[m]) <= 0:
        return np.nan
    return abs(np.corrcoef(x[m], y[m])[0, 1])


def _within_perm(y, groups, rng):
    p = y.copy()
    for idx in groups:
        p[idx] = rng.permutation(y[idx])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None, help="subperiod start (inclusive)")
    ap.add_argument("--end", default=None, help="subperiod end (exclusive)")
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--bases", type=int, nargs="+", default=[-180, -120, -60, -30])
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=Path,
                    default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"))
    args = ap.parse_args()

    probe = _load_probe()
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    pm = probe._load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()
    if args.start is not None:
        occ = occ[occ["datetime_occurrence"] >= pd.Timestamp(args.start)]
    if args.end is not None:
        occ = occ[occ["datetime_occurrence"] < pd.Timestamp(args.end)]

    rows = []
    for base in args.bases:
        offsets = list(range(base + 5, 0, 5))  # strictly after the base: no look-ahead
        s = probe._build_samples(surprises, occ, pm, offsets, base)
        y = s["surprise_z"].to_numpy(float)
        S = np.column_stack([s[f"S_{o}"].to_numpy(float) for o in offsets])
        groups = [np.where(s["subcategory"].to_numpy() == c)[0]
                  for c in s["subcategory"].unique()]
        observed = np.asarray([_abscorr(S[:, j], y) for j in range(S.shape[1])], dtype=float)
        obs = np.nanmax(observed)
        rng = np.random.default_rng(args.seed)
        null_stats = []
        for _ in range(args.draws):
            perm = _within_perm(y, groups, rng)
            null_stats.append(np.nanmax([_abscorr(S[:, j], perm) for j in range(S.shape[1])]))
        null_max = np.asarray(null_stats, dtype=float)
        q_values = np.asarray(
            [(1.0 + np.sum(null_max >= stat)) / (args.draws + 1.0) for stat in observed],
            dtype=float,
        )
        significant = q_values <= 0.05
        tau_hat = None
        for i in range(len(offsets) - 1):
            if significant[i] and significant[i + 1]:
                tau_hat = offsets[i]
                break
        min_q = float(np.nanmin(q_values))
        peak_offset = int(offsets[int(np.nanargmax(observed))])
        rows.append({
            "base_offset": base,
            "grid_first": offsets[0],
            "grid_last": offsets[-1],
            "n_offsets": len(offsets),
            "n_events": len(s),
            "observed_max_abscorr": float(obs),
            "peak_offset": peak_offset,
            "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
            "min_q_value": min_q,
            "n_significant_offsets": int(np.sum(significant)),
            "tau_hat": "none" if tau_hat is None else int(tau_hat),
            "has_threshold": tau_hat is not None,
        })

    result = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "surprise_base_anchor_sweep.csv"
    result.to_csv(out, index=False)
    print(result.to_string(index=False))
    print(f"\nsaved -> {out}")
    print("Interpretation: no base anchor produces a contiguous threshold; "
          "the far-anchor choice is not hiding a diluted footprint."
          if not result["has_threshold"].any() else
          "At least one base anchor produces a contiguous threshold; investigate.")


if __name__ == "__main__":
    main()
