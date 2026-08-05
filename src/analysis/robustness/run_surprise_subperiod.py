# src/analysis/robustness/run_surprise_subperiod.py
"""Subperiod robustness for the aggregate Y_surprise audit.

Addresses the subperiod-stability question "is the null a 2020/COVID regime
artifact?": reruns the aggregate information-curve test on date-restricted
subsamples (by default the full sample and the sample excluding 2020) and
re-certifies the detection floor on each subsample with the same injection
model as the power control.

Beyond the summary verdict, the script archives the evidence a claim would
rest on: the per-offset signed correlation, |I(t)|, q-value, and significance
flag for every subperiod (beta = 0), and the per-category signed correlations
at every offset.

Modes:
  --statistic pearson|spearman   rank-based variant of the whole test
  --sign-align                   align the target by each category's
                                 post-release response sign, estimated from
                                 log(P(+15)/P(-5)) versus the surprise; this
                                 uses post-release data only for the sign, so
                                 the pre-release test remains leak-free, and
                                 the permutation null stays exact (a fixed
                                 per-category sign commutes with within-
                                 category permutation).

Injection model (identical to run_surprise_power_control): for offsets
t >= inject_onset, add beta * z_i * sigma_S(t) to S_i(t); beta = 0 must
reproduce the plain audit. Onset recovery is only defined for beta > 0.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

_PROBE_PATH = Path("src/analysis/audit/run_threshold_surprise_probe.py")


def _load_probe_module():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _signed_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    xs, ys = x[mask], y[mask]
    if np.std(xs) <= 0 or np.std(ys) <= 0:
        return np.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def _signed_curve(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray([_signed_corr(S[:, j], y) for j in range(S.shape[1])], dtype=float)


def _tau_hat(sig: np.ndarray, offsets: list[int], min_cluster: int):
    for i in range(len(offsets) - min_cluster + 1):
        if np.all(sig[i : i + min_cluster]):
            return offsets[i]
    return None


def _rank_columns(S: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [rankdata(S[:, j], nan_policy="omit") for j in range(S.shape[1])]
    ).astype(float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-data", type=Path, required=True)
    parser.add_argument("--price-column", default="Close")
    parser.add_argument("--panel", type=Path, default=None)
    parser.add_argument("--base-offset", type=int, default=-180)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--inject-onset", type=int, default=-60)
    parser.add_argument("--min-cluster", type=int, default=2)
    parser.add_argument("--statistic", choices=["pearson", "spearman"], default="pearson")
    parser.add_argument(
        "--sign-align",
        action="store_true",
        help="align the target by post-release response sign per category",
    )
    parser.add_argument(
        "--sign-period",
        default=None,
        help=(
            "estimate the response signs on a DISJOINT period 'start:end' "
            "('*' = unbounded) instead of the tested subperiod itself; "
            "required for the formal disjoint sign-aligned test"
        ),
    )
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=[0.0, 0.10, 0.125, 0.15],
        help="injection strengths for the per-subperiod floor check",
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        default=["full:*:*", "ex2020:2021-01-01:*"],
        help="subperiods as name:start:end ('*' = unbounded); dates on datetime_occurrence",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="suffix for output filenames (default: derived from statistic/sign-align)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"),
    )
    args = parser.parse_args()

    tag = args.tag
    if tag is None:
        tag = ""
        if args.statistic == "spearman":
            tag += "_spearman"
        if args.sign_align:
            tag += "_signaligned"

    probe = _load_probe_module()
    offsets = list(range(-175, 0, 5))

    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    price_map = probe._load_prices(args.price_data, args.price_column)
    panel_path = args.panel if args.panel is not None else probe.DEFAULT_PANEL
    panel = pd.read_csv(panel_path, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ_all = panel.dropna().drop_duplicates()

    summary_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    category_rows: list[dict[str, object]] = []
    sign_rows: list[dict[str, object]] = []

    for spec in args.periods:
        name, start, end = spec.split(":")
        occ = occ_all
        if start != "*":
            occ = occ[occ["datetime_occurrence"] >= pd.Timestamp(start)]
        if end != "*":
            occ = occ[occ["datetime_occurrence"] < pd.Timestamp(end)]

        # standardization and permutation groups are recomputed on the subsample,
        # so each subperiod is a fully self-contained rerun of the audit.
        # keep the occurrence timestamps so the post-release response sign can be
        # estimated per event when --sign-align is set.
        samples = probe._build_samples(surprises, occ, price_map, offsets, args.base_offset)
        n = len(samples)
        if n < 50:
            print(f"[{name}] skipped: only {n} joined samples")
            continue
        y_raw = samples["surprise_z"].to_numpy(dtype=float)
        cats = samples["subcategory"].to_numpy()

        # --- optional sign alignment from the post-release response ------------
        if args.sign_align:
            # choose the sample the signs are estimated on: the tested subperiod
            # (same-sample alignment, diagnostic only) or a disjoint period
            # (formal test; signs then carry no information from the tested data)
            if args.sign_period is not None:
                s_start, s_end = args.sign_period.split(":")
                occ_sign = occ_all
                if s_start != "*":
                    occ_sign = occ_sign[occ_sign["datetime_occurrence"] >= pd.Timestamp(s_start)]
                if s_end != "*":
                    occ_sign = occ_sign[occ_sign["datetime_occurrence"] < pd.Timestamp(s_end)]
            else:
                occ_sign = occ
            # rebuild the merge to recover per-event timestamps (probe drops them)
            occ2 = occ_sign.copy()
            occ2["date"] = occ2["datetime_occurrence"].dt.normalize()
            merged = occ2.merge(surprises, on=["date", "subcategory"], how="inner")
            grp = merged.groupby("subcategory")["surprise"]
            merged["surprise_z"] = (merged["surprise"] - grp.transform("mean")) / grp.transform("std")
            merged = merged.dropna(subset=["surprise_z"])
            post = []
            for rec in merged.itertuples(index=False):
                dt = pd.Timestamp(rec.datetime_occurrence)
                p0 = price_map.get(dt + pd.Timedelta(minutes=-5))
                p1 = price_map.get(dt + pd.Timedelta(minutes=15))
                post.append(np.log(p1 / p0) if (p0 and p1) else np.nan)
            merged["post_move"] = post
            signs: dict[str, float] = {}
            for c, sub in merged.groupby("subcategory"):
                r = _signed_corr(sub["post_move"].to_numpy(float), sub["surprise_z"].to_numpy(float))
                signs[c] = 1.0 if (not np.isfinite(r) or r >= 0) else -1.0
                sign_rows.append(
                    {"period": name, "sign_source": args.sign_period or "same-sample",
                     "subcategory": c, "post_response_corr": r,
                     "sign": signs[c], "n": len(sub)}
                )
            y = y_raw * np.array([signs.get(c, 1.0) for c in cats])
        else:
            y = y_raw

        S = np.column_stack([samples[f"S_{o}"].to_numpy(dtype=float) for o in offsets])
        if args.statistic == "spearman":
            S_stat = _rank_columns(S)
            y_stat = rankdata(y, nan_policy="omit").astype(float)
        else:
            S_stat, y_stat = S, y
        sigma_S = np.nanstd(S_stat, axis=0)
        inject_mask = np.array([o >= args.inject_onset for o in offsets], dtype=bool)

        group_index = [np.where(cats == c)[0] for c in pd.unique(cats)]
        rng = np.random.default_rng(args.seed)
        perms = []
        for _ in range(args.draws):
            perm = y_stat.copy()
            for idx in group_index:
                perm[idx] = rng.permutation(y_stat[idx])
            perms.append(perm)

        for beta in args.betas:
            add = np.zeros_like(S_stat)
            add[:, inject_mask] = beta * y_stat[:, None] * sigma_S[None, inject_mask]
            S_c = S_stat + add
            signed = _signed_curve(S_c, y_stat)
            observed = np.abs(signed)
            null_max = np.array(
                [np.nanmax(np.abs(_signed_curve(S_c, perm))) for perm in perms]
            )
            q = np.array(
                [(1.0 + np.sum(null_max >= s)) / (args.draws + 1.0) for s in observed]
            )
            sig = q <= 0.05
            tau = _tau_hat(sig, offsets, args.min_cluster)
            summary_rows.append(
                {
                    "period": name,
                    "start": start,
                    "end": end,
                    "n_events": n,
                    "n_subcategories": int(pd.unique(cats).size),
                    "statistic": args.statistic,
                    "sign_aligned": args.sign_align,
                    "sign_source": (
                        "" if not args.sign_align
                        else (args.sign_period or "same-sample")
                    ),
                    "beta": beta,
                    "detected": tau is not None,
                    "tau_hat": "none" if tau is None else tau,
                    # onset recovery is only meaningful for a planted onset
                    "onset_recovered": (
                        "" if beta == 0.0
                        else (tau is not None and tau <= args.inject_onset + 10)
                    ),
                    "n_significant_offsets": int(np.nansum(sig)),
                    "min_q_value": float(np.nanmin(q)),
                    "observed_max_stat": float(np.nanmax(observed)),
                    "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
                }
            )
            if beta == 0.0:
                for j, o in enumerate(offsets):
                    curve_rows.append(
                        {
                            "period": name,
                            "offset_minutes": o,
                            "signed_corr": signed[j],
                            "information_stat": observed[j],
                            "q_value": q[j],
                            "is_significant": bool(sig[j]),
                        }
                    )

        # per-category signed correlations at every offset (raw target, beta=0)
        for c in pd.unique(cats):
            sub = samples[samples["subcategory"] == c]
            yy = sub["surprise_z"].to_numpy(float)
            for o in offsets:
                category_rows.append(
                    {
                        "period": name,
                        "subcategory": c,
                        "n": len(sub),
                        "offset_minutes": o,
                        "signed_corr": _signed_corr(sub[f"S_{o}"].to_numpy(float), yy),
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / f"surprise_subperiod{tag}.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(
        args.output_dir / f"surprise_subperiod{tag}_curves.csv", index=False
    )
    pd.DataFrame(category_rows).to_csv(
        args.output_dir / f"surprise_subperiod{tag}_categories.csv", index=False
    )
    if sign_rows:
        pd.DataFrame(sign_rows).to_csv(
            args.output_dir / f"surprise_subperiod{tag}_signs.csv", index=False
        )
    print(f"wrote surprise_subperiod{tag}[.csv,_curves.csv,_categories.csv]\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()


__all__ = ["main"]
