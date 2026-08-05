# src/analysis/validation/run_sign_aligned_power.py
"""
Role: paper 2. Power certification of the sign-aligned aggregate test.

The sign-aligned test of run_sign_aligned_aggregate.py reports a null in both
of its held-out directions. Because each direction tests only half the sample,
its detection floor is wider than the floor of the full-sample test and cannot
be inferred from it by a scaling approximation. This script measures the
per-direction floor directly, using the same planted-leakage design that
certifies the main test.

Procedure, per direction (train half -> test half):

1. Estimate the per-category response signs on the training half, exactly as in
   the aligned test itself: the sign of the correlation between the surprise
   and the fifteen-minute post-release return, using categories with at least
   --min-train training observations.
2. Form the aligned target on the held-out half.
3. For each strength beta on the grid, contaminate the held-out signal with
   beta times the aligned target times the per-offset dispersion, from the
   planted onset onward. Planting the leak in the aligned frame is the point:
   in the raw frame this is exactly the kind of leakage whose direction differs
   across categories, which is the pattern the aligned test is built to catch.
4. Run the identical maximum-statistic permutation test on the contaminated
   held-out half, once per seed, and record whether an onset is declared and
   where.

By Lemma 1 of the manuscript, a strength beta induces a correlation of
beta / sqrt(1 + beta^2), so the grid reads directly on the correlation scale.

Outputs -> papers/paper2_leakage_audit/artifacts/threshold_surprise_probe/
  sign_aligned_power.csv         one row per direction and strength
  sign_aligned_power_detail.csv  one row per direction, strength, and seed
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--base-offset", type=int, default=-180)
    ap.add_argument("--inject-onset", type=int, default=-60)
    ap.add_argument("--min-cluster", type=int, default=2)
    ap.add_argument("--min-train", type=int, default=15)
    ap.add_argument("--reaction-pre", type=int, default=-1)
    ap.add_argument("--reaction-post", type=int, default=15)
    ap.add_argument("--betas", type=float, nargs="+",
                    default=[0.0, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20])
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
    occ2 = occ.copy()
    occ2["date"] = occ2["datetime_occurrence"].dt.normalize()
    merged = occ2.merge(surprises, on=["date", "subcategory"], how="inner")
    grp = merged.groupby("subcategory")["surprise"]
    merged["surprise_z"] = (merged["surprise"] - grp.transform("mean")) / grp.transform("std")
    merged = merged.dropna(subset=["surprise_z"]).reset_index(drop=True)
    assert len(merged) == len(samples), (len(merged), len(samples))
    samples = samples.reset_index(drop=True)
    samples["datetime_occurrence"] = merged["datetime_occurrence"].to_numpy()

    def reaction(ts) -> float:
        dt = pd.Timestamp(ts)
        p0 = pm.get(dt + pd.Timedelta(minutes=args.reaction_pre))
        p1 = pm.get(dt + pd.Timedelta(minutes=args.reaction_post))
        return float(np.log(p1 / p0)) if (p0 and p1) else np.nan

    samples["reaction"] = [reaction(d) for d in samples["datetime_occurrence"]]
    cutoff = samples["datetime_occurrence"].median()
    samples["half"] = np.where(samples["datetime_occurrence"] <= cutoff, "A", "B")
    S_cols = [f"S_{o}" for o in offsets]
    inject_mask = np.array([o >= args.inject_onset for o in offsets], dtype=bool)

    summary_rows, detail_rows = [], []
    for train_half, test_half in (("A", "B"), ("B", "A")):
        train = samples[samples["half"] == train_half]
        test = samples[samples["half"] == test_half]

        signs = {}
        for cat, sub in train.groupby("subcategory"):
            m = np.isfinite(sub["surprise_z"]) & np.isfinite(sub["reaction"])
            if int(m.sum()) < args.min_train:
                continue
            r = np.corrcoef(sub.loc[m, "surprise_z"], sub.loc[m, "reaction"])[0, 1]
            if not np.isfinite(r) or r == 0:
                continue
            signs[cat] = np.sign(r)

        te = test[test["subcategory"].isin(signs)].copy()
        te["y_aligned"] = te.apply(
            lambda r: signs[r["subcategory"]] * r["surprise_z"], axis=1
        )
        y = te["y_aligned"].to_numpy(float)
        S = te[S_cols].to_numpy(float)
        sigma_S = np.nanstd(S, axis=0)
        groups = [np.where(te["subcategory"].to_numpy() == c)[0]
                  for c in te["subcategory"].unique()]
        direction = f"{train_half}->{test_half}"
        print(f"direction {direction}: n_test={len(te)}  categories={len(signs)}")

        for beta in args.betas:
            add = np.zeros_like(S)
            add[:, inject_mask] = beta * y[:, None] * sigma_S[None, inject_mask]
            Sc = S + add
            detections = 0
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                observed = _abscorr_curve(Sc, y)
                null_max = np.empty(args.draws)
                for b in range(args.draws):
                    perm = y.copy()
                    for idx in groups:
                        perm[idx] = rng.permutation(y[idx])
                    null_max[b] = np.nanmax(_abscorr_curve(Sc, perm))
                q = np.array(
                    [(1.0 + np.sum(null_max >= s)) / (args.draws + 1.0) for s in observed]
                )
                tau = _tau(q <= 0.05, offsets, args.min_cluster)
                if tau is not None:
                    detections += 1
                detail_rows.append({
                    "direction": direction, "beta": beta, "seed": seed,
                    "detected": tau is not None,
                    "tau_hat": "none" if tau is None else tau,
                    "min_q_value": float(np.nanmin(q)),
                    "observed_max_stat": float(np.nanmax(observed)),
                    "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
                })
            summary_rows.append({
                "direction": direction, "beta": beta,
                "induced_correlation": beta / np.sqrt(1.0 + beta ** 2),
                "detection_rate": detections / len(args.seeds),
                "n_seeds": len(args.seeds), "n_test": len(te),
            })
            print(f"  beta={beta:.3f}  detected {detections}/{len(args.seeds)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "sign_aligned_power.csv", index=False)
    pd.DataFrame(detail_rows).to_csv(
        args.output_dir / "sign_aligned_power_detail.csv", index=False
    )
    print(f"\nsaved -> {args.output_dir}/sign_aligned_power*.csv")


if __name__ == "__main__":
    main()
