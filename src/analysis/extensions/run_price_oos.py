# src/analysis/extensions/run_price_oos.py
"""
Paper 2 macro-surprise audit on the PRICE channel, extended + out-of-sample.

This is the original Paper 2 signal -- S_i(t) = log(P(t)/P(base)) -- re-run on the
extended 2020-2026 sample so the price channel gets the same in-sample / hold-out
split that the order-flow and liquidity channels already have. It reuses the
order-flow audit's calendar loader and permutation machinery verbatim (same
events, same offsets, same within-subcategory whole-curve max-stat null, same
injected-leakage power control) and only swaps the signal from net signed-volume
imbalance to log price change. Close prices come from the same reconciled
mnq_orderflow parquet, so the two channels are on identical events.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ofi_audit import (ART, OFP, OFFSETS, BASE, SEED, DRAWS,
                           DEFAULT_MACRO, DEFAULT_MAPPING, OOS_CUT,
                           load_events, audit, save_audit_curves)


def build_price_signal(events: pd.DataFrame, close: pd.Series, offsets, base):
    """S_i(t) = log(P(t)/P(base)); returns (S, y, kept events) like build_signal."""
    dt = events["dt"]
    logc = np.log(close)
    base_lc = logc.reindex(dt + pd.to_timedelta(base, "min")).to_numpy()
    cols = []
    for o in offsets:
        lc = logc.reindex(dt + pd.to_timedelta(o, "min")).to_numpy()
        cols.append(lc - base_lc)
    S = np.column_stack(cols)
    keep = np.isfinite(base_lc) & (np.isfinite(S).sum(1) >= len(offsets) // 2)
    ev = events[keep].copy()
    S = S[keep]
    g = ev.groupby("subcategory")["surprise"]
    ev["y"] = ((ev["surprise"] - g.transform("mean")) / g.transform("std"))
    ok = ev["y"].notna().to_numpy()
    return S[ok], ev[ok]["y"].to_numpy(float), ev[ok].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    args = parser.parse_args()

    of = pd.read_parquet(OFP).set_index("Datetime").sort_index()
    close = of["Close"].astype(float)
    events = load_events(args.macro, args.mapping)
    print(f"events with surprise (2020-2026): {len(events)}  "
          f"{events['dt'].min()} .. {events['dt'].max()}")

    S, y, ev = build_price_signal(events, close, OFFSETS, BASE)
    cats = ev["subcategory"].to_numpy()
    print(f"joined price samples: {len(y)}")

    results = {}
    results["full_2020_2026"] = audit(S, y, cats, OFFSETS, DRAWS, SEED, "full 2020-2026")
    m_old = (ev["dt"] <= OOS_CUT).to_numpy()
    results["through_2025_06"] = audit(S[m_old], y[m_old], cats[m_old],
                                       OFFSETS, DRAWS, SEED, "through 2025-06")
    m_new = (ev["dt"] > OOS_CUT).to_numpy()
    if m_new.sum() > 50:
        results["oos_2025_06_plus"] = audit(S[m_new], y[m_new], cats[m_new],
                                            OFFSETS, DRAWS, SEED, "OOS 2025-06+")

    # injected-leakage power control (certify the floor for the price signal)
    sig = np.nanstd(S, axis=0)
    mask = np.array([o >= -60 for o in OFFSETS])
    power = []
    for b in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        Si = S.copy(); Si[:, mask] = S[:, mask] + b * y[:, None] * sig[None, mask]
        r = audit(Si, y, cats, OFFSETS, DRAWS, SEED, f"inject b={b}")
        power.append({"beta": b, "detected": r["detected"], "min_q": r["min_q"]})
    results["power"] = power

    save_audit_curves(results, ART / "price_curve.csv")
    json.dump(results, open(ART / "price_audit_summary.json", "w"), indent=2)
    for k in ["full_2020_2026", "through_2025_06", "oos_2025_06_plus"]:
        if k in results:
            r = results[k]
            print(f"  {r['label']:18} n={r['n']:5} max={r['obs_max']:.3f} p95={r['null_p95']:.3f} "
                  f"minq={r['min_q']:.3f} tau={r['tau_hat']} detected={r['detected']}")
    print("  power floor beta:", next((p["beta"] for p in power if p["detected"]), None))


if __name__ == "__main__":
    main()
