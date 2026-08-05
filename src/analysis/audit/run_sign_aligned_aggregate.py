# src/analysis/audit/run_sign_aligned_aggregate.py
"""
Role: paper 2 -- cross-fitted sign-aligned aggregate test.

The pooled aggregate correlates the pre-release signal with the surprise under a
common-sign assumption, so leakage whose direction flips across categories can
partially cancel. This script runs the sign-corrected aggregate under a
pre-specified disjoint design that never estimates signs and tests on the same
data:

1. Split occurrences chronologically into two halves (A = early, B = late).
2. On the training half, estimate each category's response sign
   s_c = sign( corr(Y_i, J_i) ), where J_i = log(P(+15)/P(-1)) is the immediate
   post-release reaction. Post-release data are used only on the training half.
3. On the held-out half, form the aligned target s_{c(i)} * Y_i for categories
   with at least --min-train observations, and run the IDENTICAL aggregate
   machinery: absolute pooled Pearson curve over the pre-release grid, maximum
   statistic over the whole curve, within-category permutation null (B draws),
   Monte Carlo q-values, two-offset cluster rule for the onset.
4. Repeat in both directions (train A -> test B, train B -> test A).

Validity: on the test half the per-category signs are fixed constants, so
permuting the target within category commutes with the alignment, and the
finite-sample familywise guarantee of the main test carries over unchanged.

Outputs -> papers/paper2_leakage_audit/artifacts/threshold_surprise_probe/
  sign_aligned_aggregate.csv        (one row per direction: verdict summary)
  sign_aligned_signs.csv            (per category x direction: train sign, corr, n)
  sign_aligned_curves.csv           (per direction: offset, I(t), q)
"""

from pathlib import Path
import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_PROBE = REPO_ROOT / "src/analysis/audit/run_threshold_surprise_probe.py"


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _abscorr_curve(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.full(S.shape[1], np.nan)
    for j in range(S.shape[1]):
        x = S[:, j]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3:
            continue
        xx, yy = x[m], y[m]
        if np.std(xx) <= 0 or np.std(yy) <= 0:
            continue
        out[j] = abs(np.corrcoef(xx, yy)[0, 1])
    return out


def _tau(sig: np.ndarray, offsets: list, k: int = 2):
    for i in range(len(offsets)):
        if i + k <= len(offsets) and np.all(sig[i : i + k]):
            return offsets[i]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260706)
    ap.add_argument("--base-offset", type=int, default=-180)
    ap.add_argument("--min-cluster", type=int, default=2)
    ap.add_argument("--min-train", type=int, default=15)
    ap.add_argument("--reaction-pre", type=int, default=-1)
    ap.add_argument("--reaction-post", type=int, default=15)
    ap.add_argument(
        "--output-dir", type=Path,
        default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"),
    )
    args = ap.parse_args()

    probe = _load_probe()
    offsets = list(range(-175, 0, 5))
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    pm = probe._load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()

    samples = probe._build_samples(surprises, occ, pm, offsets, args.base_offset)
    # attach timestamps and the post-release reaction to each sample row
    occ2 = occ.copy()
    occ2["date"] = occ2["datetime_occurrence"].dt.normalize()
    merged = occ2.merge(surprises, on=["date", "subcategory"], how="inner")
    grp = merged.groupby("subcategory")["surprise"]
    merged["surprise_z"] = (merged["surprise"] - grp.transform("mean")) / grp.transform("std")
    merged = merged.dropna(subset=["surprise_z"]).reset_index(drop=True)
    assert len(merged) == len(samples), (len(merged), len(samples))
    samples = samples.reset_index(drop=True)
    samples["datetime_occurrence"] = merged["datetime_occurrence"].to_numpy()

    def reaction(row) -> float:
        dt = pd.Timestamp(row)
        p0 = pm.get(dt + pd.Timedelta(minutes=args.reaction_pre))
        p1 = pm.get(dt + pd.Timedelta(minutes=args.reaction_post))
        return float(np.log(p1 / p0)) if (p0 and p1) else np.nan

    samples["reaction"] = [reaction(d) for d in samples["datetime_occurrence"]]
    cutoff = samples["datetime_occurrence"].median()
    samples["half"] = np.where(samples["datetime_occurrence"] <= cutoff, "A", "B")
    print(f"n={len(samples)}  split at {cutoff}  "
          f"A={int((samples['half']=='A').sum())}  B={int((samples['half']=='B').sum())}")

    S_cols = [f"S_{o}" for o in offsets]
    rng = np.random.default_rng(args.seed)
    rows, sign_rows, curve_rows = [], [], []

    for train_half, test_half in (("A", "B"), ("B", "A")):
        train = samples[samples["half"] == train_half]
        test = samples[samples["half"] == test_half]

        # per-category response signs from the training half only
        signs = {}
        for cat, sub in train.groupby("subcategory"):
            m = np.isfinite(sub["surprise_z"]) & np.isfinite(sub["reaction"])
            n_tr = int(m.sum())
            if n_tr < args.min_train:
                continue
            r = np.corrcoef(sub.loc[m, "surprise_z"], sub.loc[m, "reaction"])[0, 1]
            if not np.isfinite(r) or r == 0:
                continue
            signs[cat] = np.sign(r)
            sign_rows.append({
                "direction": f"{train_half}->{test_half}", "subcategory": cat,
                "n_train": n_tr, "train_reaction_corr": float(r),
                "sign": int(np.sign(r)),
            })

        te = test[test["subcategory"].isin(signs)].copy()
        te["y_aligned"] = te.apply(
            lambda r: signs[r["subcategory"]] * r["surprise_z"], axis=1
        )
        y = te["y_aligned"].to_numpy(float)
        S = te[S_cols].to_numpy(float)
        groups = [np.where(te["subcategory"].to_numpy() == c)[0]
                  for c in te["subcategory"].unique()]

        observed = _abscorr_curve(S, y)
        null_max = np.empty(args.draws)
        for b in range(args.draws):
            perm = y.copy()
            for idx in groups:
                perm[idx] = rng.permutation(y[idx])
            null_max[b] = np.nanmax(_abscorr_curve(S, perm))
        q = np.array([(1.0 + np.sum(null_max >= s)) / (args.draws + 1.0) for s in observed])
        tau = _tau(q <= 0.05, offsets, args.min_cluster)

        rows.append({
            "direction": f"{train_half}->{test_half}",
            "n_test": len(te), "n_categories": len(signs),
            "n_neg_signs": int(sum(1 for v in signs.values() if v < 0)),
            "observed_max_stat": float(np.nanmax(observed)),
            "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
            "min_q_value": float(np.nanmin(q)),
            "tau_hat": "none" if tau is None else tau,
            "n_significant_offsets": int(np.nansum(q <= 0.05)),
            "n_draws": args.draws,
        })
        for o, stat, qq in zip(offsets, observed, q):
            curve_rows.append({
                "direction": f"{train_half}->{test_half}",
                "offset_minutes": o, "information_stat": float(stat),
                "q_value": float(qq),
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "sign_aligned_aggregate.csv", index=False)
    pd.DataFrame(sign_rows).to_csv(args.output_dir / "sign_aligned_signs.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(args.output_dir / "sign_aligned_curves.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nsaved -> {args.output_dir}/sign_aligned_*.csv")


if __name__ == "__main__":
    main()
