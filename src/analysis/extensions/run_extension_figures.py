# src/analysis/extensions/run_extension_figures.py
"""
Regenerate the two main-text extension figures from the archived artifacts:

  fig_michigan_2013.png -- the 2013 early-access benchmark, detector information
                           curve before vs after the shutdown plus the
                           discovery-share corroboration (Figure 4).
  fig_channels.png      -- price and order-flow information curves with their
                           null thresholds, full sample and out-of-sample
                           (Figure 8).

Inputs are the frozen artifacts under artifacts/benchmark/ and artifacts/channels/
(produced by the michigan, orderflow, and price-oos stages). Fresh figures are
written to output/figures/ so the reference figures under figures/ stay untouched.
No number is drawn by hand; every value is read from an artifact.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

ROOT = HERE.parents[2]
BENCH = ROOT / "artifacts" / "benchmark"
CHAN = ROOT / "artifacts" / "channels"
FIGDIR = ROOT / "output" / "figures"
OFFSETS = list(range(-175, 0, 5))


def fig_michigan_2013() -> None:
    s = json.load(open(BENCH / "michigan_2013_summary.json"))
    cur = pd.read_csv(BENCH / "michigan_2013_curve.csv")
    det, sh = s["detector_rw_surprise"], s["pre_share_corroborating"]
    C = figstyle.C

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7),
                                   gridspec_kw={"width_ratios": [1.7, 1]})
    x = cur["offset"]
    ax1.plot(x, cur["I_before"], marker="o", ms=3, color=C["leak"], lw=1.8,
             label=f"before shutdown ($n={det['before']['n']}$)")
    ax1.plot(x, cur["I_after"], marker="o", ms=3, color=C["primary"], lw=1.4,
             ls="--", label=f"after shutdown ($n={det['after']['n']}$)")
    ax1.axvline(-5, color=C["ref"], lw=1.0)
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(cur["clock"][::2], rotation=45)
    ax1.set_xlabel("clock minute (public release at 10:00)")
    ax1.set_ylabel(r"$\hat{I}(t)=|\widehat{\mathrm{corr}}(S_i(t),\,Y_i)|$")
    ax1.legend(loc="upper left")

    b, a = sh["before"], sh["after"]
    xx = [0, 1]
    w = 0.36
    ax2.bar([i - w / 2 for i in xx], [b["release"], a["release"]], w,
            color=C["leak"], label="release days")
    ax2.bar([i + w / 2 for i in xx], [b["placebo"], a["placebo"]], w,
            color=C["placebo_red"], label="matched placebo")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(["before\nshutdown", "after\nshutdown"])
    ax2.set_ylim(0.30, 0.57)
    ax2.set_ylabel("pre-public discovery share")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "fig_michigan_2013.png")
    plt.close(fig)
    print("wrote fig_michigan_2013.png")


def fig_channels() -> None:
    price = json.load(open(CHAN / "price_audit_summary.json"))
    ofi = json.load(open(CHAN / "ofi_audit_summary.json"))
    C = figstyle.C

    # The out-of-sample panel needs macro-calendar events past the 2025-06 cut.
    # When the shipped calendar stops earlier, that key is absent and only the
    # full-sample panel is drawn; the reference figures/fig_channels.png keeps
    # both panels from the extended-calendar run.
    panels = [("full_2020_2026", "full sample")]
    if "oos_2025_06_plus" in price and "oos_2025_06_plus" in ofi:
        panels.append(("oos_2025_06_plus", "out-of-sample"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.5),
                             sharey=True, squeeze=False)
    for ax, (key, nlab) in zip(axes[0], panels):
        p, o = price[key], ofi[key]
        ax.plot(OFFSETS, p["curve"], color=C["primary"], lw=1.6,
                label=f"price ($n={p['n']:,}$)")
        ax.plot(OFFSETS, o["curve"], color=C["leak"], lw=1.6, ls="--",
                label=f"order flow ($n={o['n']:,}$)")
        ax.axhline(p["null_p95"], color=C["primary"], lw=1.0, ls=":")
        ax.axhline(o["null_p95"], color=C["leak"], lw=1.0, ls=":")
        ax.set_xlabel("minutes before release")
        ax.legend(loc="upper left", title=nlab, title_fontsize=8.5)
    axes[0][0].set_ylabel(r"$\hat{I}(t)$")
    fig.tight_layout()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "fig_channels.png")
    plt.close(fig)
    print("wrote fig_channels.png")


def main() -> None:
    figstyle.apply()
    fig_michigan_2013()
    fig_channels()
    print(f"\nWrote 2 extension figures to {FIGDIR} "
          "(reference figures in figures/ are untouched).")


if __name__ == "__main__":
    main()


__all__ = ["fig_michigan_2013", "fig_channels", "main"]
