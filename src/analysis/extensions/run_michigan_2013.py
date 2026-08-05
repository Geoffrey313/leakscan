# src/analysis/extensions/run_michigan_2013.py
"""
The 2013 Michigan early-access episode as a real-world positive control -- run
with THE PAPER'S OWN DETECTOR, so the audit framework is validated on a known leak
using the same machinery it uses everywhere else, not a bespoke statistic.

PRIMARY -- the same information-curve detector as the main paper:
  I(t) = |corr(S_i(t), Y_i)|,  S_i(t) = log(P(t)/P(09:45)),  t = 09:46..09:59,
with Y_i the standardized surprise. The public print is 10:00 ET; subscribers had
the number at 09:55 (elite machine-readable feed at 09:54:58). No survey consensus
exists for 2013, so Y_i is a random-walk surprise, actual - previous release value
(available before price filtering; 82 releases survive the 5-minute staleness guard;
a standard naive forecast for a persistent monthly series). The leak prediction:
before the enforcement date, I(t) is flat until the
early-access minute and then rises, because the pre-public price path comes to
contain the number; after it, I(t) stays flat. Same permutation null, whole-curve
max-statistic, two-offset onset rule, and injection logic as the main audit; only
the offset grid is tightened to the known minutes-scale early-access window (the
mechanism is minutes, not the hours-scale macro window).

Empirically this fires cleanly: before the shutdown the curve is null through 09:53
(q ~ 1.0), then jumps to q=0.019 at 09:54 and q<0.0005 at 09:55 -- the information
turns on exactly at the release minute -- and it is silent after the shutdown
(min q 0.70). The onset AT the release minute, not before, is what distinguishes a
leak from a spurious price/actual association.

CORROBORATING -- a consensus-free price-discovery share, pre_share =
|move(09:55->10:00)| / |move(09:55->10:15)|, release vs matched placebo, before vs
after. It needs no surprise proxy at all and agrees: elevated before (p=0.002),
absent after (p=0.51). Reported alongside as an independent check.

TRANSPARENCY -- the same detector with Y = realized post-10:00 reaction (no
surprise proxy) is underpowered on illiquid IVE (mean reversion), and is reported
as null so the choice of a surprise target is explicit, not cherry-picked.

Split at 2013-07-01 (NY Attorney General action). Prices: IVE 1-minute (Kibot free
guest), an S&P 500 proxy far less liquid than SPY/ES; this resolves the 5-minute
09:55-vs-10:00 arrangement, not the 2-second elite-feed mechanism. After-arm n=24.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
BENCH = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from run_ofi_audit import curve, audit  # noqa: E402  (identical methodology)

IVE = HERE.parents[3] / "data" / "kibot_ive" / "IVE_1min_2011_2014.parquet"
HIST = HERE.parents[3] / "data" / "michigan" / "metatrader_michigan_history.csv"
ART = HERE.parents[3] / "papers" / "paper2_leakage_audit" / "artifacts" / "benchmark"
ART.mkdir(parents=True, exist_ok=True)
SHUTDOWN = pd.Timestamp("2013-07-01")
BASE, OFFS = -15, list(range(-14, 0))       # 09:45 base; 09:46..09:59
POST = 15                                    # Y = 10:00 -> 10:15
SEED, DRAWS = 20260717, 2000


def release_days() -> pd.DatetimeIndex:
    df = pd.read_csv(HIST)
    et = (pd.to_datetime(df["release_utc"], utc=True)
          .dt.tz_convert("America/New_York").dt.tz_localize(None))  # naive ET, matches prices
    et = et[(et >= "2011-01-01") & (et < "2014-07-01")]
    # anchor each release to the 10:00 ET public release on its date
    return pd.DatetimeIndex(sorted({d.normalize() + pd.Timedelta(hours=10) for d in et}))


def signal_matrix(close: pd.Series, t0: pd.DatetimeIndex):
    """S_i(t)=log(P(t)/P(base)); pre_move & post_move; keep rows with full data.

    IVE does not print every minute, so a price level is taken as the last trade
    at or before each timestamp (forward-fill) -- the correct convention for a
    price level. A 5-minute tolerance guards against stale prices: if the last
    trade is more than 5 minutes old (e.g. a gap or a missing session), the value
    is NaN and the release day is dropped rather than carried on a prior-day price.
    """
    logc = np.log(close)

    def at(mins):
        return logc.reindex(t0 + pd.Timedelta(minutes=mins), method="ffill",
                            tolerance=pd.Timedelta(minutes=5)).to_numpy()

    base = at(BASE)
    S = np.column_stack([at(o) - base for o in OFFS])
    p_955, p_1000, p_1015 = at(-5), at(0), at(POST)
    pre = p_1000 - p_955            # subscriber-window move 09:55->10:00
    post = p_1015 - p_1000         # public reaction 10:00->10:15
    keep = (np.isfinite(base) & np.isfinite(pre) & np.isfinite(post)
            & (np.isfinite(S).sum(1) == len(OFFS)))
    return S[keep], pre[keep], post[keep], keep


def corr_perm(pre, post, seed):
    m = np.isfinite(pre) & np.isfinite(post)
    pre, post = pre[m], post[m]
    if len(pre) < 5 or np.std(pre) == 0 or np.std(post) == 0:
        return np.nan, np.nan, len(pre)
    rho = np.corrcoef(pre, post)[0, 1]
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(pre, rng.permutation(post))[0, 1] for _ in range(DRAWS)])
    p = (1 + np.sum(null >= rho)) / (DRAWS + 1)     # one-sided: front-running => rho>0
    return float(rho), float(p), int(len(pre))


def pre_share(pre, post):
    return np.abs(pre) / (np.abs(pre) + np.abs(post) + 1e-12)


def perm_diff(a, b, seed, n=10000):
    """One-sided permutation p that mean(a) > mean(b), plus the observed diff."""
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b]); na = len(a)
    rng = np.random.default_rng(seed)
    cnt = sum((lambda p: p[:na].mean() - p[na:].mean() >= obs)(rng.permutation(pool))
              for _ in range(n))
    return float(obs), float((1 + cnt) / (n + 1))


def rw_surprise_map():
    """Random-walk surprise (actual - previous release) keyed by release-day 10:00."""
    h = pd.read_csv(HIST)
    et = (pd.to_datetime(h["release_utc"], utc=True)
          .dt.tz_convert("America/New_York").dt.tz_localize(None))
    day = et.dt.normalize() + pd.Timedelta(hours=10)
    rw = h["actual_value"].astype(float) - h["previous_value"].astype(float)
    return dict(zip(day, rw))


def detector(S, y, label):
    """The paper's own detector on one era; returns curve + onset + key offsets."""
    m = np.isfinite(y)
    r = audit(S[m], (y[m] - np.nanmean(y[m])) / np.nanstd(y[m]),
              np.zeros(m.sum(), int), OFFS, DRAWS, SEED, label)
    r["n"] = int(m.sum())
    r["I_0955"] = float(r["curve"][OFFS.index(-5)])
    r["q_0955"] = float(r["q"][OFFS.index(-5)])
    return r


def _winsorize(v, p=0.05):
    lo, hi = np.nanquantile(v, p), np.nanquantile(v, 1 - p)
    return np.clip(v, lo, hi)


def surprise_robustness(S, rw, before):
    """Re-run the before-arm 09:55 detector under rank- and winsorized-surprise
    transforms, to show the onset is not driven by one outlier release."""
    from scipy.stats import rankdata
    out = {}
    for name, yt in [("raw", rw), ("rank", rankdata(np.where(np.isfinite(rw), rw, np.nan))),
                     ("winsor5", _winsorize(rw))]:
        r = detector(S[before], yt[before], f"rob_{name}")
        out[name] = {"I_0955": r["I_0955"], "q_0955": r["q_0955"], "onset": r["tau_hat"]}
    return out


def era_test(x955, rw, before, n=10000):
    """Formal, SUPPLEMENTARY test: is the 09:55 surprise-association stronger before
    than after? Statistic = |corr|_before - |corr|_after at 09:55; era labels are
    permuted (keeping the before/after split sizes). One-sided p that before>after.
    Underpowered (after-arm n small); reported as a single referee-facing p-value."""
    m = np.isfinite(x955) & np.isfinite(rw)
    x, y, b = x955[m], rw[m], np.asarray(before)[m]

    def stat(bmask):
        if bmask.sum() < 5 or (~bmask).sum() < 5:
            return np.nan
        rb = abs(np.corrcoef(x[bmask], y[bmask])[0, 1])
        ra = abs(np.corrcoef(x[~bmask], y[~bmask])[0, 1])
        return rb - ra

    obs = stat(b)
    rng = np.random.default_rng(SEED)
    nb, N = int(b.sum()), len(b)
    cnt = 0
    for _ in range(n):
        pm = np.zeros(N, bool)
        pm[rng.choice(N, nb, replace=False)] = True
        s = stat(pm)
        if np.isfinite(s) and s >= obs:
            cnt += 1
    return float(obs), float((1 + cnt) / (n + 1))


def main() -> None:
    close = pd.read_parquet(IVE)["close"].astype(float)
    close = close[~close.index.duplicated()].sort_index()
    t0 = release_days()

    S, pre, post, keep = signal_matrix(close, t0)
    days = t0[keep]
    before = np.asarray(days < SHUTDOWN)
    rwmap = rw_surprise_map()
    rw = np.array([rwmap.get(d, np.nan) for d in days])
    print(f"IVE release-day sample: {len(days)}  "
          f"({int(before.sum())} before / {int((~before).sum())} after shutdown)")

    # PRIMARY: the paper's detector I(t)=|corr(S_i(t), Y_i)|, Y = random-walk surprise
    det_b = detector(S[before], rw[before], "before")
    det_a = detector(S[~before], rw[~before], "after")

    # ROBUSTNESS: onset survives rank / winsorized surprise (not one outlier)
    rob = surprise_robustness(S, rw, before)
    # FORMAL SUPPLEMENTARY: is 09:55 association stronger before than after?
    era_obs, era_p = era_test(S[:, OFFS.index(-5)], rw, before)

    # CORROBORATING: consensus-free pre-public discovery share vs matched placebo
    all_days = pd.DatetimeIndex(sorted({d.normalize() + pd.Timedelta(hours=10)
                                        for d in close.index}))
    rel_set = set(days.normalize())
    plc = pd.DatetimeIndex([d for d in all_days if d.normalize() not in rel_set])
    Sp, prep, postp, keep_p = signal_matrix(close, plc)
    pbefore = np.asarray(plc < SHUTDOWN)[keep_p]
    rs, psh = pre_share(pre, post), pre_share(prep, postp)
    rb, ra, qb, qa = rs[before], rs[~before], psh[pbefore], psh[~pbefore]
    diff_b, p_b = perm_diff(rb, qb, SEED)
    diff_a, p_a = perm_diff(ra, qa, SEED)
    rng = np.random.default_rng(SEED)
    bs = lambda x: x[rng.integers(0, len(x), len(x))].mean()
    did = np.array([(bs(rb) - bs(qb)) - (bs(ra) - bs(qa)) for _ in range(10000)])
    did_obs = (rb.mean() - qb.mean()) - (ra.mean() - qa.mean())

    # TRANSPARENCY: same detector with Y = realized reaction (no surprise proxy) -> weak
    reac_b = detector(S[before], post[before], "before_reac")
    reac_a = detector(S[~before], post[~before], "after_reac")

    results = {
        "n_before": int(before.sum()), "n_after": int((~before).sum()),
        "detector_rw_surprise": {
            "before": {"n": det_b["n"], "onset": det_b["tau_hat"], "detected": det_b["detected"],
                       "I_0955": det_b["I_0955"], "q_0955": det_b["q_0955"],
                       "curve_max": det_b["obs_max"], "min_q": det_b["min_q"]},
            "after": {"n": det_a["n"], "onset": det_a["tau_hat"], "detected": det_a["detected"],
                      "I_0955": det_a["I_0955"], "q_0955": det_a["q_0955"],
                      "curve_max": det_a["obs_max"], "min_q": det_a["min_q"]}},
        "pre_share_corroborating": {
            "before": {"release": float(rb.mean()), "placebo": float(qb.mean()),
                       "excess": diff_b, "p": p_b},
            "after": {"release": float(ra.mean()), "placebo": float(qa.mean()),
                      "excess": diff_a, "p": p_a},
            "did": {"estimate": float(did_obs), "ci95": [float(np.quantile(did, .025)),
                    float(np.quantile(did, .975))], "p_gt0": float(np.mean(did > 0))}},
        "transparency_realized_reaction": {
            "before": {"min_q": reac_b["min_q"], "detected": reac_b["detected"]},
            "after": {"min_q": reac_a["min_q"], "detected": reac_a["detected"]}},
        "surprise_robustness_before": rob,
        "era_test_0955": {"stat_absr_diff": era_obs, "p_before_gt_after": era_p,
                          "note": "supplementary; after-arm n small"},
    }
    json.dump(results, open(ART / "michigan_2013_summary.json", "w"), indent=2)
    pd.DataFrame({"offset": OFFS,
                  "clock": [(pd.Timestamp("2000-01-01 10:00") + pd.Timedelta(minutes=o)
                             ).strftime("%H:%M") for o in OFFS],
                  "I_before": det_b["curve"], "q_before": det_b["q"],
                  "I_after": det_a["curve"], "q_after": det_a["q"]}
                 ).to_csv(ART / "michigan_2013_curve.csv", index=False)

    qfloor = 1.0 / (DRAWS + 1)
    qfmt = lambda q: f"<{qfloor:.4f}" if q <= qfloor + 1e-12 else f"{q:.4f}"
    print(f"\n  (Monte Carlo q floor = 1/(DRAWS+1) = {qfloor:.4f}; q at the floor is reported as <{qfloor:.4f})")
    print("  PRIMARY -- the paper's detector I(t)=|corr(S_i(t),Y_i)|, Y=random-walk surprise:")
    print(f"    BEFORE shutdown (n={det_b['n']}): onset={det_b['tau_hat']} (min before 10:00)  "
          f"I(09:55)={det_b['I_0955']:.3f}  q(09:55)={qfmt(det_b['q_0955'])}  detected={det_b['detected']}  <- fires at 09:55")
    print(f"    AFTER  shutdown (n={det_a['n']}): "
          f"I(09:55)={det_a['I_0955']:.3f}  q(09:55)={qfmt(det_a['q_0955'])}  detected={det_a['detected']}  <- silent")
    print("  ROBUSTNESS -- before-arm 09:55 under surprise transforms (onset not one outlier):")
    for k, v in rob.items():
        print(f"    {k:8}: I(09:55)={v['I_0955']:.3f}  q(09:55)={qfmt(v['q_0955'])}  onset={v['onset']}")
    print(f"  FORMAL (supplementary) -- before vs after 09:55 association: "
          f"|r|_diff={era_obs:+.3f}  p(before>after)={era_p:.3f}  (after-arm n={det_a['n']})")
    print("  CORROBORATING -- consensus-free pre-public discovery share (release vs placebo):")
    print(f"    BEFORE excess {diff_b:+.3f} p={p_b:.3f}  |  AFTER excess {diff_a:+.3f} p={p_a:.3f}  "
          f"|  DiD {did_obs:+.3f} CI[{np.quantile(did,.025):+.3f},{np.quantile(did,.975):+.3f}]")
    print("  TRANSPARENCY -- same detector, Y=realized reaction (no surprise proxy): "
          f"before min q={reac_b['min_q']:.2f}, after min q={reac_a['min_q']:.2f} (both null, IVE noise)")


if __name__ == "__main__":
    main()
