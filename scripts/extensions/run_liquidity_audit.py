# liquidity_audit/code/run_liquidity_audit.py
"""
First-pass liquidity/activity leakage test on the macro releases (Close/Volume).

Signals (per-minute, z-scored on a shifted 250-bar baseline so they are leak-free
'how elevated vs normal' levels):
  - logvol_z  : log(Volume)
  - amihud_z  : log( |ret| / dollar-volume )      (illiquidity; price impact/unit)
  - lambda_z  : |rolling OLS slope of dP on signed_vol|  (BVC price-impact proxy)

Tests, per signal:
  T1  excess vs placebo : is the pre-release level elevated beyond matched
      weekday+clock-minute non-event windows? (statistic = max_t mean_i L_i(t))
  T2  |surprise| corr    : does the pre-release level correlate with |Y_i|,
      Y standardized within subcategory on the joined sample? (max-stat null)
  T3  power control      : plant an additive z-bump after an onset; must detect.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ofi_audit import (DEFAULT_MACRO, DEFAULT_MAPPING, OOS_CUT,
                           load_events)  # reuse macro-event loader

OFP = Path(__file__).resolve().parents[2] / "data" / "mnq_orderflow_2020_2026.parquet"
ART = Path(__file__).resolve().parents[2] / "papers" / "paper2_leakage_audit" / "artifacts" / "channels"
ART.mkdir(parents=True, exist_ok=True)

SEED, DRAWS = 20260717, 1000
OFFSETS = list(range(-175, 0, 5))
BASE_BARS, LAM_BARS = 250, 100


def _zshift(x: pd.Series, n: int = BASE_BARS) -> pd.Series:
    mu = x.shift(1).rolling(n, min_periods=50).mean()
    sd = x.shift(1).rolling(n, min_periods=50).std()
    return (x - mu) / sd


def build_signals(of: pd.DataFrame) -> pd.DataFrame:
    df = of.copy()
    df["logvol_z"] = _zshift(np.log(df["Volume"].clip(lower=1)))
    dollar = (df["Close"] * df["Volume"]).clip(lower=1)
    amihud = np.log((df["logret"].abs() / dollar).clip(lower=1e-15))
    df["amihud_z"] = _zshift(amihud)
    dP = df["Close"].diff()
    sv = df["signed_vol"]
    cov = dP.rolling(LAM_BARS, min_periods=30).cov(sv)
    var = sv.rolling(LAM_BARS, min_periods=30).var()
    df["lambda_z"] = _zshift((cov / var).abs())
    return df[["logvol_z", "amihud_z", "lambda_z"]]


def event_matrix(sig: pd.Series, dt: pd.Series) -> np.ndarray:
    return np.column_stack([sig.reindex(dt + pd.to_timedelta(o, "min")).to_numpy()
                            for o in OFFSETS])


def t1_placebo(sig: pd.Series, dt: pd.Series, draws: int, seed: int):
    """max_t mean_i L at event times vs weekday+clock-matched non-event weeks."""
    obs = np.nanmax(np.nanmean(event_matrix(sig, dt), axis=0))
    rng = np.random.default_rng(seed)
    weeks = np.array([w for w in range(-8, 9) if abs(w) >= 1])
    nmax = np.empty(draws)
    for d in range(draws):
        shift = pd.to_timedelta(rng.choice(weeks, size=len(dt)) * 7, "D")
        nmax[d] = np.nanmax(np.nanmean(event_matrix(sig, dt + shift), axis=0))
    valid = np.isfinite(nmax)
    p = (1 + np.sum(nmax[valid] >= obs)) / (valid.sum() + 1)
    p95 = np.quantile(nmax[valid], 0.95) if valid.any() else np.nan
    return {"obs_max": float(obs), "placebo_p95": float(p95),
            "placebo_p": float(p), "curve": np.nanmean(event_matrix(sig, dt), axis=0).tolist()}


def _abscorr(L, y):
    out = np.full(L.shape[1], np.nan)
    for j in range(L.shape[1]):
        x = L[:, j]; m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
            continue
        out[j] = abs(np.corrcoef(x[m], y[m])[0, 1])
    return out


def t2_absY(L, absY, cats, draws, seed):
    obs = _abscorr(L, absY)
    groups = [np.where(cats == c)[0] for c in pd.unique(cats)]
    rng = np.random.default_rng(seed)
    nmax = np.empty(draws)
    for d in range(draws):
        yp = absY.copy()
        for idx in groups:
            yp[idx] = rng.permutation(absY[idx])
        nmax[d] = np.nanmax(_abscorr(L, yp))
    q = np.array([(1 + np.sum(nmax >= a)) / (draws + 1) for a in obs])
    tau = next((OFFSETS[i] for i in range(len(OFFSETS) - 1) if q[i] <= .05 and q[i+1] <= .05), None)
    return {"obs_max": float(np.nanmax(obs)), "null_p95": float(np.nanquantile(nmax, .95)),
            "min_q": float(np.nanmin(q)), "tau_hat": tau, "detected": tau is not None,
            "curve": obs.tolist()}


def power_floor(L, absY, cats, seed):
    """Power control on T2: inject additive z-bump after onset -30."""
    mask = np.array([o >= -30 for o in OFFSETS])
    for b in [0.0, 0.10, 0.20, 0.30, 0.50]:
        Li = L.copy()
        Li[:, mask] = L[:, mask] + b * absY[:, None]
        if t2_absY(Li, absY, cats, 400, seed)["detected"]:
            return b
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    p.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    of = pd.read_parquet(OFP).set_index("Datetime").sort_index()
    sigs = build_signals(of)
    events = load_events(args.macro, args.mapping)
    dt = events["dt"]

    # joined sample + within-subcategory standardized |Y|
    base_ok = sigs["logvol_z"].reindex(dt - pd.Timedelta(minutes=180)).notna().to_numpy()
    ev = events[base_ok].copy()
    g = ev.groupby("subcategory")["surprise"]
    ev["y"] = (ev["surprise"] - g.transform("mean")) / g.transform("std")
    ev = ev[ev["y"].notna()].reset_index(drop=True)
    absY = ev["y"].abs().to_numpy(float)
    cats = ev["subcategory"].to_numpy()
    print(f"events joined: {len(ev)}")

    slice_masks = {
        "full_2020_2026": np.ones(len(ev), dtype=bool),
        "through_2025_06": (ev["dt"] <= OOS_CUT).to_numpy(),
        "oos_2025_06_plus": (ev["dt"] > OOS_CUT).to_numpy(),
    }

    results = {}
    for name in ["logvol_z", "amihud_z", "lambda_z"]:
        s = sigs[name]
        L = event_matrix(s, ev["dt"])
        results[name] = {}
        for slice_name, m in slice_masks.items():
            if m.sum() < 50:
                continue
            t1 = t1_placebo(s, ev.loc[m, "dt"], DRAWS, SEED)
            t2 = t2_absY(L[m], absY[m], cats[m], DRAWS, SEED)
            floor = power_floor(L[m], absY[m], cats[m], SEED)
            results[name][slice_name] = {
                "n": int(m.sum()),
                "T1_excess_vs_placebo": t1,
                "T2_absY_corr": t2,
                "T3_power_floor_beta": floor,
            }
            print(f"  {name:9} {slice_name:17} n={m.sum():4} "
                  f"T1 obs_max={t1['obs_max']:+.3f} placebo_p={t1['placebo_p']:.3f} | "
                  f"T2 max={t2['obs_max']:.3f} minq={t2['min_q']:.2f} "
                  f"detected={t2['detected']} | T3 floor={floor}")

    json.dump({"n_events": len(ev), "results": results}, open(ART / "liquidity_summary.json", "w"), indent=2)
    curves = {"offset": OFFSETS}
    for signal, signal_results in results.items():
        for slice_name, slice_result in signal_results.items():
            curves[f"{signal}_{slice_name}_T1"] = slice_result["T1_excess_vs_placebo"]["curve"]
            curves[f"{signal}_{slice_name}_T2"] = slice_result["T2_absY_corr"]["curve"]
    pd.DataFrame(curves).to_csv(ART / "liquidity_curves.csv", index=False)


if __name__ == "__main__":
    main()
