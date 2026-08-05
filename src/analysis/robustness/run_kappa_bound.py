# src/analysis/robustness/run_kappa_bound.py
"""
Role: paper 2 -- empirical lower bound on the surprise-reliability kappa.

Errors-in-variables logic: write the observed consensus surprise as
Y_obs = sqrt(kappa) * Y_true + e with e independent of prices. The immediate
post-release return J reacts to the true content with some correlation
rho_J <= 1, so |corr(Y_obs, J)| = sqrt(kappa) * rho_J <= sqrt(kappa), i.e.

    kappa >= corr(Y_obs, J)^2 .

The post-release reaction correlation therefore gives a data-identified LOWER
bound on kappa, and hence an UPPER bound 0.12/sqrt(kappa_LB) on the latent
information floor implied by the certified observable floor of 0.12.

Outputs: papers/paper2_leakage_audit/artifacts/threshold_surprise_probe/kappa_bound.csv
"""

from pathlib import Path
import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_PROBE = REPO_ROOT / "src/analysis/audit/run_threshold_surprise_probe.py"


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--pre-minute", type=int, default=-1)
    ap.add_argument("--post-minutes", type=int, nargs="+", default=[5, 15, 30])
    ap.add_argument(
        "--categories", nargs="+",
        default=["crude_oil_inventories", "jobless_claims", "home_sales",
                 "cpi", "nonfarm_payrolls"],
    )
    ap.add_argument(
        "--output-dir", type=Path,
        default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"),
    )
    args = ap.parse_args()

    probe = _load_probe()
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    pm = probe._load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()
    occ["date"] = occ["datetime_occurrence"].dt.normalize()
    merged = occ.merge(surprises, on=["date", "subcategory"], how="inner")
    grp = merged.groupby("subcategory")["surprise"]
    merged["surprise_z"] = (merged["surprise"] - grp.transform("mean")) / grp.transform("std")
    merged = merged.dropna(subset=["surprise_z"])

    rows = []
    for cat in args.categories:
        sub = merged[merged["subcategory"] == cat]
        for post in args.post_minutes:
            ys, js = [], []
            for r in sub.itertuples(index=False):
                dt = pd.Timestamp(r.datetime_occurrence)
                p0 = pm.get(dt + pd.Timedelta(minutes=args.pre_minute))
                p1 = pm.get(dt + pd.Timedelta(minutes=post))
                if p0 and p1:
                    ys.append(float(r.surprise_z))
                    js.append(float(np.log(p1 / p0)))
            ys, js = np.asarray(ys), np.asarray(js)
            if len(ys) < 20:
                continue
            rho = float(abs(np.corrcoef(ys, js)[0, 1]))
            rho_s = float(abs(np.corrcoef(rankdata(ys), rankdata(js))[0, 1]))
            kappa_lb = rho ** 2
            rows.append({
                "subcategory": cat,
                "post_minutes": post,
                "n": len(ys),
                "rho_post_pearson": rho,
                "rho_post_spearman": rho_s,
                "kappa_lower_bound": kappa_lb,
                "latent_floor_upper_bound": 0.12 / np.sqrt(kappa_lb) if kappa_lb > 0 else np.nan,
            })

    out = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "kappa_bound.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nsaved -> {args.output_dir / 'kappa_bound.csv'}")


if __name__ == "__main__":
    main()
