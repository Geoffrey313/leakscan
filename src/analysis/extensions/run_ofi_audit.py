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
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ART = PROJECT_ROOT / "papers" / "paper2_leakage_audit" / "artifacts" / "channels"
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
    results["full_2020_2026"] = audit(S, y, cats, OFFSETS, DRAWS, SEED, "full 2020-2026")
    # match the price-audit window (through 2025-06) for a like-for-like comparison
    m_old = ev["dt"] <= OOS_CUT
    results["through_2025_06"] = audit(S[m_old.to_numpy()], y[m_old.to_numpy()],
                                       cats[m_old.to_numpy()], OFFSETS, DRAWS, SEED, "through 2025-06")
    # new out-of-sample slice
    m_new = ev["dt"] > OOS_CUT
    if m_new.sum() > 50:
        results["oos_2025_06_plus"] = audit(S[m_new.to_numpy()], y[m_new.to_numpy()],
                                            cats[m_new.to_numpy()], OFFSETS, DRAWS, SEED, "OOS 2025-06+")

    # injected-leakage power control (certify the floor for the order-flow signal)
    sig = np.nanstd(S, axis=0)
    mask = np.array([o >= -60 for o in OFFSETS])
    power = []
    for b in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        Si = S.copy(); Si[:, mask] = S[:, mask] + b * y[:, None] * sig[None, mask]
        r = audit(Si, y, cats, OFFSETS, DRAWS, SEED, f"inject b={b}")
        power.append({"beta": b, "detected": r["detected"], "min_q": r["min_q"]})
    results["power"] = power

    save_audit_curves(results, ART / "ofi_curve.csv")
    json.dump(results, open(ART / "ofi_audit_summary.json", "w"), indent=2)
    for k in ["full_2020_2026", "through_2025_06", "oos_2025_06_plus"]:
        if k in results:
            r = results[k]
            print(f"  {r['label']:18} n={r['n']:5} max={r['obs_max']:.3f} p95={r['null_p95']:.3f} "
                  f"minq={r['min_q']:.3f} tau={r['tau_hat']} detected={r['detected']}")
    print("  power floor beta:", next((p["beta"] for p in power if p["detected"]), None))


if __name__ == "__main__":
    main()
