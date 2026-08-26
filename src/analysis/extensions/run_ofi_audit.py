# src/analysis/extensions/run_ofi_audit.py
"""
Paper 2 macro-surprise audit, run on ORDER FLOW instead of price.

Signal per event i at pre-release offset t (minutes, t<0):
   S_i(t) = [ sum_{base..t} signed_vol ] / [ sum_{base..t} volume ]   in [-1,1]
i.e. the net order-flow imbalance accumulated from the base anchor to t. This is
the order-flow analogue of Paper 2's log(P(t)/P(base)). Everything else is the
same audit: I(t)=|corr(S_i(t), Y_i)| over an offset grid, within-subcategory
permutation null with a whole-curve maximum statistic, two-offset onset rule,
and an injected-leakage power control. Also runs the full-sample and the extended
(through 2026-07) sample, and a directional companion.

Events are built directly from the macro calendar (date + ET Time), which matches
the Paper 2 panel, so the sample extends past the old 2025-06 price cutoff.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ART = PROJECT_ROOT / "artifacts" / "channels"
ART.mkdir(parents=True, exist_ok=True)
OFP = PROJECT_ROOT / "data" / "mnq_orderflow_2020_2026.parquet"
DEFAULT_MACRO = PROJECT_ROOT / "data" / "macro_event_from_2000.csv"
DEFAULT_MAPPING = PROJECT_ROOT / "assets" / "reference" / "event_name_mapping.yaml"

SEED, DRAWS = 20260717, 1000
BASE = -180
OFFSETS = list(range(-175, 0, 5))
OOS_CUT = pd.Timestamp("2025-06-05")
_SUF = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def _val(x):
    s = str(x).strip().replace(",", "").replace("%", "")
    if s in ("", "nan", "NaN"):
        return np.nan
    mult = _SUF.get(s[-1:].upper(), 1.0)
    if mult != 1.0:
        s = s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return np.nan


def load_events(macro: Path = DEFAULT_MACRO, mapping: Path = DEFAULT_MAPPING) -> pd.DataFrame:
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.data.data_cleaner import load_mapping
    _, _, sec, _ = load_mapping(str(mapping))
    raw = pd.read_csv(macro, encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]

    def base_name(e):
        return re.sub(r"\s*\([A-Za-z]{3}\)\s*$", "", str(e)).strip()

    cur, rows = None, []
    for r in raw.itertuples(index=False):
        t = str(getattr(r, "Time", "")).strip()
        ev = getattr(r, "Event", np.nan)
        if not (isinstance(ev, str) and ev.strip()):
            d = pd.to_datetime(t, errors="coerce")
            if pd.notna(d):
                cur = d.normalize()
            continue
        if cur is None or not re.match(r"^\d{1,2}:\d{2}$", t):
            continue
        sub = sec.get(str(ev).strip()) or sec.get(base_name(str(ev)))
        if sub is None:
            continue
        a, f = _val(getattr(r, "Actual", np.nan)), _val(getattr(r, "Forecast", np.nan))
        if not (np.isfinite(a) and np.isfinite(f)):
            continue
        hh, mm = map(int, t.split(":"))
        rows.append({"dt": cur + pd.Timedelta(hours=hh, minutes=mm),
                     "subcategory": sub, "surprise": a - f})
    ev = pd.DataFrame(rows)
    return ev.groupby(["dt", "subcategory"], as_index=False)["surprise"].mean()


def build_signal(events: pd.DataFrame, cum_sv: pd.Series, cum_v: pd.Series,
                 offsets, base) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Return S matrix (n x len(offsets)), y (standardized surprise), and kept events."""
    dt = events["dt"]
    sv_base = cum_sv.reindex(dt + pd.to_timedelta(base, "min")).to_numpy()
    v_base = cum_v.reindex(dt + pd.to_timedelta(base, "min")).to_numpy()
    cols = []
    for o in offsets:
        sv = cum_sv.reindex(dt + pd.to_timedelta(o, "min")).to_numpy()
        v = cum_v.reindex(dt + pd.to_timedelta(o, "min")).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            cols.append((sv - sv_base) / (v - v_base))
    S = np.column_stack(cols)
    keep = np.isfinite(v_base) & (np.isfinite(S).sum(1) >= len(offsets) // 2)
    ev = events[keep].copy()
    S = S[keep]
    g = ev.groupby("subcategory")["surprise"]
    ev["y"] = ((ev["surprise"] - g.transform("mean")) / g.transform("std"))
    ok = ev["y"].notna().to_numpy()
    return S[ok], ev[ok]["y"].to_numpy(float), ev[ok].reset_index(drop=True)


def curve(S, y):
    out = np.full(S.shape[1], np.nan)
    for j in range(S.shape[1]):
        x = S[:, j]; m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
            continue
        out[j] = abs(np.corrcoef(x[m], y[m])[0, 1])
    return out


def audit(S, y, cats, offsets, draws, seed, label):
    obs = curve(S, y)
    groups = [np.where(cats == c)[0] for c in pd.unique(cats)]
    rng = np.random.default_rng(seed)
    nmax = np.empty(draws)
    for d in range(draws):
        yp = y.copy()
        for idx in groups:
            yp[idx] = rng.permutation(y[idx])
        nmax[d] = np.nanmax(curve(S, yp))
    q = np.array([(1 + np.sum(nmax >= a)) / (draws + 1) for a in obs])
    sig = q <= 0.05
    tau = None
    for i in range(len(offsets) - 1):
        if sig[i] and sig[i + 1]:
            tau = offsets[i]; break
    return {"label": label, "n": int(len(y)), "n_cats": int(pd.unique(cats).size),
            "obs_max": float(np.nanmax(obs)), "null_p95": float(np.nanquantile(nmax, 0.95)),
            "min_q": float(np.nanmin(q)), "tau_hat": tau, "detected": tau is not None,
            "curve": obs.tolist(), "q": q.tolist()}


def _abscorr_batch(S: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Absolute correlations for one target or a batch of permuted targets."""
    one_dim = targets.ndim == 1
    Y = targets[None, :] if one_dim else targets
    out = np.full((Y.shape[0], S.shape[1]), np.nan)
    for j in range(S.shape[1]):
        x = S[:, j]
        usable = np.isfinite(x)
        if usable.sum() < 5:
            continue
        xc = x[usable] - np.nanmean(x[usable])
        xnorm = np.sqrt(np.dot(xc, xc))
        if xnorm == 0:
            continue
        ysub = Y[:, usable]
        yc = ysub - ysub.mean(axis=1, keepdims=True)
        ynorm = np.sqrt((yc * yc).sum(axis=1))
        valid = ynorm > 0
        out[valid, j] = np.abs((yc[valid] @ xc) / (xnorm * ynorm[valid]))
    return out[0] if one_dim else out


def fast_audit(S, y, cats, offsets, draws, seed, label):
    """Same audit as `audit`, vectorized for repeated power-grid cells."""
    obs = _abscorr_batch(S, y)
    groups = [np.where(cats == c)[0] for c in pd.unique(cats)]
    rng = np.random.default_rng(seed)
    perms = np.empty((draws, len(y)), dtype=float)
    for d in range(draws):
        yp = y.copy()
        for idx in groups:
            yp[idx] = rng.permutation(y[idx])
        perms[d] = yp
    null_curves = _abscorr_batch(S, perms)
    nmax = np.nanmax(null_curves, axis=1)
    q = np.array([(1 + np.sum(nmax >= a)) / (draws + 1) for a in obs])
    sig = q <= 0.05
    tau = None
    for i in range(len(offsets) - 1):
        if sig[i] and sig[i + 1]:
            tau = offsets[i]
            break
    return {"label": label, "n": int(len(y)), "n_cats": int(pd.unique(cats).size),
            "obs_max": float(np.nanmax(obs)), "null_p95": float(np.nanquantile(nmax, 0.95)),
            "min_q": float(np.nanmin(q)), "tau_hat": tau, "detected": tau is not None,
            "curve": obs.tolist(), "q": q.tolist()}


_POWER_SAMPLE: dict[str, object] = {}


def _power_worker(task: tuple[str, float, int]) -> dict[str, object]:
    sample_name, beta, seed = task
    sample = _POWER_SAMPLE["samples"][sample_name]
    S = sample["S"]
    y = sample["y"]
    cats = sample["cats"]
    sig = np.nanstd(S, axis=0)
    mask = np.array([o >= _POWER_SAMPLE["inject_onset"] for o in OFFSETS])
    Si = S.copy()
    Si[:, mask] = S[:, mask] + beta * y[:, None] * sig[None, mask]
    r = fast_audit(Si, y, cats, OFFSETS, _POWER_SAMPLE["draws"], seed, f"{sample_name} b={beta}")
    return {
        "sample": sample_name,
        "beta": beta,
        "seed": seed,
        "detected": r["detected"],
        "tau_hat": "none" if r["tau_hat"] is None else r["tau_hat"],
        "min_q": r["min_q"],
        "obs_max": r["obs_max"],
        "null_p95": r["null_p95"],
        "n": r["n"],
    }


def multi_seed_power(
    samples: dict[str, dict[str, object]],
    betas: list[float],
    seeds: list[int],
    draws: int,
    workers: int,
    inject_onset: int = -60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Certify order-flow floors across seeds for each published sample."""
    _POWER_SAMPLE.clear()
    _POWER_SAMPLE.update(samples=samples, draws=draws, inject_onset=inject_onset)
    tasks = [
        (sample_name, beta, seed)
        for sample_name, beta, seed in product(samples, betas, seeds)
    ]
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(_power_worker, tasks, chunksize=1)
    else:
        rows = [_power_worker(task) for task in tasks]
    detail = pd.DataFrame(rows).sort_values(["sample", "beta", "seed"], kind="stable")
    summary_rows = []
    for (sample_name, beta), cell in detail.groupby(["sample", "beta"], sort=True):
        detected = cell["detected"].sum()
        taus = sorted(cell.loc[cell["detected"], "tau_hat"].tolist())
        summary_rows.append(
            {
                "sample": sample_name,
                "beta": beta,
                "induced_correlation": beta / np.sqrt(1.0 + beta ** 2),
                "detection_rate": detected / len(cell),
                "n_detected": int(detected),
                "n_seeds": int(len(cell)),
                "n": int(cell["n"].iloc[0]),
                "modal_tau_hat": (
                    "none" if not taus else min(set(taus), key=lambda t: (-taus.count(t), t))
                ),
                "min_q_median": float(cell["min_q"].median()),
                "min_q_min": float(cell["min_q"].min()),
                "min_q_max": float(cell["min_q"].max()),
            }
        )
    return pd.DataFrame(summary_rows), detail


def save_audit_curves(results: dict, path: Path) -> None:
    data = {"offset": OFFSETS}
    for key in ["full_2020_2026", "through_2025_06", "oos_2025_06_plus"]:
        if key not in results:
            continue
        data[f"I_{key}"] = results[key]["curve"]
        data[f"q_{key}"] = results[key]["q"]
    pd.DataFrame(data).to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    p.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--power-draws", type=int, default=400)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 21)))
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.30])
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    of = pd.read_parquet(OFP).set_index("Datetime").sort_index()
    cum_sv = of["signed_vol"].fillna(0).cumsum()
    cum_v = of["Volume"].fillna(0).cumsum()
    events = load_events(args.macro, args.mapping)
    print(f"events with surprise (2020-2026): {len(events)}  "
          f"{events['dt'].min()} .. {events['dt'].max()}")

    S, y, ev = build_signal(events, cum_sv, cum_v, OFFSETS, BASE)
    cats = ev["subcategory"].to_numpy()
    print(f"joined order-flow samples: {len(y)}")

    results = {}
    results["full_2020_2026"] = audit(S, y, cats, OFFSETS, args.draws, SEED, "full 2020-2026")
    # match the price-audit window (through 2025-06) for a like-for-like comparison
    m_old = ev["dt"] <= OOS_CUT
    results["through_2025_06"] = audit(S[m_old.to_numpy()], y[m_old.to_numpy()],
                                       cats[m_old.to_numpy()], OFFSETS, args.draws, SEED, "through 2025-06")
    # new out-of-sample slice
    m_new = ev["dt"] > OOS_CUT
    if m_new.sum() > 50:
        results["oos_2025_06_plus"] = audit(S[m_new.to_numpy()], y[m_new.to_numpy()],
                                            cats[m_new.to_numpy()], OFFSETS, args.draws, SEED, "OOS 2025-06+")

    # injected-leakage power control (certify the floor for the order-flow signal)
    sig = np.nanstd(S, axis=0)
    mask = np.array([o >= -60 for o in OFFSETS])
    power = []
    for b in args.betas:
        Si = S.copy(); Si[:, mask] = S[:, mask] + b * y[:, None] * sig[None, mask]
        r = audit(Si, y, cats, OFFSETS, args.draws, SEED, f"inject b={b}")
        power.append({"beta": b, "detected": r["detected"], "min_q": r["min_q"]})
    results["power"] = power

    sample_mats = {
        "full_2020_2026": {"S": S, "y": y, "cats": cats},
        "through_2025_06": {
            "S": S[m_old.to_numpy()],
            "y": y[m_old.to_numpy()],
            "cats": cats[m_old.to_numpy()],
        },
    }
    if m_new.sum() > 50:
        sample_mats["oos_2025_06_plus"] = {
            "S": S[m_new.to_numpy()],
            "y": y[m_new.to_numpy()],
            "cats": cats[m_new.to_numpy()],
        }
    power_summary, power_detail = multi_seed_power(
        sample_mats, args.betas, args.seeds, args.power_draws, args.workers
    )
    power_summary.to_csv(ART / "ofi_power_multiseed.csv", index=False)
    power_detail.to_csv(ART / "ofi_power_multiseed_detail.csv", index=False)

    save_audit_curves(results, ART / "ofi_curve.csv")
    json.dump(results, open(ART / "ofi_audit_summary.json", "w"), indent=2)
    for k in ["full_2020_2026", "through_2025_06", "oos_2025_06_plus"]:
        if k in results:
            r = results[k]
            print(f"  {r['label']:18} n={r['n']:5} max={r['obs_max']:.3f} p95={r['null_p95']:.3f} "
                  f"minq={r['min_q']:.3f} tau={r['tau_hat']} detected={r['detected']}")
    print("  power floor beta:", next((p["beta"] for p in power if p["detected"]), None))
    print("\n  multi-seed order-flow power:")
    print(power_summary.to_string(index=False))


if __name__ == "__main__":
    main()
