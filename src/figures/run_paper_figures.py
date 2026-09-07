# src/figures/run_paper_figures.py
"""
Role: regenerate every figure in the paper from the archived artifacts.

House style (submission requirement): figures are BARE -- x axis, y axis, and a
legend only. No in-image titles, subtitles, panel headings, or caption-like text;
every description lives in the LaTeX \\caption{}. All variables on the axes and in
legends are typeset with mathtext (e.g. $I(t)$, $\\beta$, $q$, $Y^{\\mathrm{dir}}$).

Inputs are the persisted artifact CSVs (no expensive recomputation):
- papers/paper2_leakage_audit/artifacts/threshold_surprise_probe/*.csv
- papers/paper2_leakage_audit/artifacts/threshold_probe/*.csv
- papers/paper1_spurious_predictability/artifacts/*.csv   (shared p1_ figures)

Outputs -> papers/paper2_leakage_audit/figures/
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.shared_base_settings import PROJECT_ROOT  # noqa: E402

P2 = PROJECT_ROOT / "papers" / "paper2_leakage_audit"
P1_ART = PROJECT_ROOT / "papers" / "paper1_spurious_predictability" / "artifacts"
SURPRISE = P2 / "artifacts" / "threshold_surprise_probe"
PROBE = P2 / "artifacts" / "threshold_probe"
FIGS = P2 / "figures"

INK = "#1F2430"
OBSERVED = "#1857B0"     # observed curves
NULLBAND = "#8A93A6"     # null band / placebo references
FLAG = "#C0392B"         # significant / flagged points
LEAKED = "#C0392B"       # leaked constructions
CLEAN = "#2E7D6E"        # leak-free constructions
TRIAGE = "#9AA0A6"       # diagnostic-only rows


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
            "font.size": 11,
            # Real LaTeX typesetting for ALL text (labels, legends, ticks),
            # so every figure matches the manuscript's Computer Modern face.
            "text.usetex": True,
            "font.family": "serif",
        }
    )


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGS / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


# --------------------------------------------------------------------------
# Main-text audit figures
# --------------------------------------------------------------------------

def fig_information_curve() -> None:
    curve = pd.read_csv(SURPRISE / "surprise_information_curve.csv")
    summary = pd.read_csv(SURPRISE / "surprise_probe_summary.csv")
    p95 = float(summary["null_max_stat_p95"].iloc[0])
    y_max = 0.05

    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    visible_stat = curve["information_stat"].clip(upper=y_max)
    ax.plot(
        curve["offset_minutes"], visible_stat,
        color=OBSERVED, lw=1.8, marker="o", ms=3.5,
        label=r"observed $I(t)$",
    )
    if p95 <= y_max:
        ax.axhline(
            p95, color=NULLBAND, lw=1.4, ls="--",
            label=r"null 95th pct.\ of maxima",
        )
    else:
        ax.scatter(
            [curve["offset_minutes"].min()],
            [y_max],
            color=NULLBAND,
            marker="^",
            s=65,
            zorder=6,
            clip_on=False,
            label=rf"null 95th pct. = {p95:.3f} (above axis)",
        )
    sig = curve.loc[curve["is_significant"]]
    if not sig.empty:
        sig_visible = sig["information_stat"].clip(upper=y_max)
        ax.scatter(
            sig["offset_minutes"], sig_visible,
            color=FLAG, s=55, zorder=5, label=r"isolated crossing ($q<0.05$)",
        )
    clipped = curve.loc[curve["information_stat"] > y_max]
    if not clipped.empty:
        ax.scatter(
            clipped["offset_minutes"],
            np.full(len(clipped), y_max),
            color=OBSERVED,
            marker="^",
            s=55,
            zorder=6,
            clip_on=False,
            label=rf"observed $I(t)> {y_max:.2f}$",
        )
    ax.set_xlabel(r"offset $t$ (minutes before release)")
    ax.set_ylabel(r"$I(t)=\left|\,\mathrm{corr}\!\left(S_i(t),\,Y_i\right)\right|$")
    ax.set_ylim(0, y_max)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=9,
    )
    _save(fig, "fig_information_curve.png")


def fig_null_distribution() -> None:
    nulls = pd.read_csv(SURPRISE / "surprise_null_maxima.csv")["null_max_stat"].to_numpy()
    summary = pd.read_csv(SURPRISE / "surprise_probe_summary.csv")
    observed = float(summary["observed_max_stat"].iloc[0])
    p95 = float(summary["null_max_stat_p95"].iloc[0])
    q = (1.0 + (nulls >= observed).sum()) / (len(nulls) + 1.0)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    b_label = f"{len(nulls):,}".replace(",", "{,}")
    ax.hist(nulls, bins=40, color=NULLBAND, alpha=0.55, edgecolor="white", linewidth=0.4,
            label=rf"permutation null of $M^{{(b)}}$ ($B={b_label}$)")
    ax.axvline(p95, color=INK, lw=1.3, ls="--", label=r"null 95th percentile")
    ax.axvline(observed, color=FLAG, lw=2.0,
               label=r"observed $M^{(0)}$ ($q=%.3f$)" % q)
    ax.set_xlabel(r"maximum information statistic $\max_{t}\,\hat{I}(t)$")
    ax.set_ylabel(r"number of permutations")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save(fig, "fig_null_distribution.png")


def fig_power_curve() -> None:
    grid = pd.read_csv(SURPRISE / "surprise_power_multiseed.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(
        grid["beta"], grid["detection_rate"],
        color=OBSERVED, lw=1.8, marker="o", ms=6,
        label=r"detection rate (100 seeds)",
    )
    ax.axvline(
        0.125, color=FLAG, lw=1.3, ls="--",
        label=r"certified floor $\rho\approx 0.12$",
    )
    ax.set_xlabel(r"injected strength $\beta$ (induced correlation $\rho$)")
    ax.set_ylabel(r"detection rate")
    ax.set_ylim(-0.04, 1.04)
    ax.legend(frameon=False, loc="center right", fontsize=9)
    _save(fig, "fig_power_curve.png")


def fig_plumbing_validation() -> None:
    checks = pd.read_csv(SURPRISE / "surprise_plumbing_check.csv")
    tests = pd.read_csv(SURPRISE / "surprise_plumbing_tests.csv")
    planted = float(
        checks.loc[checks["test"].str.contains("perfect", case=False), "min_q"].iloc[0]
    )
    shuffled = float(
        tests.loc[tests["test"] == "shuffled_labels", "min_q_value"].iloc[0]
    )

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    bars = ax.bar(
        [0, 1], [planted, shuffled], width=0.55,
        color=[FLAG, NULLBAND],
    )
    ax.axhline(0.05, color=INK, lw=1.2, ls="--", label=r"$q=0.05$")
    ax.set_yscale("log")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["planted leakage", "shuffled labels"])
    ax.set_ylabel(r"minimum $q$-value (log scale)")
    for rect, value in zip(bars, (planted, shuffled)):
        ax.annotate(
            f"$q={value:.3f}$",
            (rect.get_x() + rect.get_width() / 2, value),
            ha="center", va="bottom", fontsize=9,
        )
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    _save(fig, "fig_plumbing_validation.png")


def fig_subcategory_counts() -> None:
    counts = pd.read_csv(SURPRISE / "subcategory_counts_extended.csv")
    counts = counts.sort_values("n_usable_test", ascending=True)

    def tier_color(status: str) -> str:
        s = str(status)
        if "powered" in s and "under" not in s:
            return CLEAN
        if "weak" in s:
            return OBSERVED
        if "marginal" in s or "n~60" in s or "60" in s:
            return NULLBAND
        return TRIAGE

    colors = [tier_color(s) for s in counts["per_category_status"]]
    fig, ax = plt.subplots(figsize=(7.6, 0.28 * len(counts) + 1.4))
    ax.barh(range(len(counts)), counts["n_usable_test"], color=colors, alpha=0.92)
    ax.set_yticks(range(len(counts)))
    ax.set_yticklabels(
        [str(s).replace("_", " ") for s in counts["subcategory"]], fontsize=7.5
    )
    ax.set_xlabel(r"usable occurrences $n$")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c)
        for c in (CLEAN, OBSERVED, NULLBAND, TRIAGE)
    ]
    ax.legend(
        handles,
        [
            r"powered ($\rho\approx 0.15$)",
            r"weak ($\rho\approx 0.30$)",
            r"marginal ($n\approx 60$)",
            r"underpowered / no surprise",
        ],
        frameon=False, loc="lower right", fontsize=8.5,
    )
    _save(fig, "fig_subcategory_counts.png")


# --------------------------------------------------------------------------
# Appendix: companion-target information curves (aggregate + per category)
# --------------------------------------------------------------------------

_TARGET_MATH = {"Y_dir": r"Y^{\mathrm{dir}}", "Y_abs": r"Y^{\mathrm{abs}}"}


def threshold_probe_curves() -> None:
    curve = pd.read_csv(PROBE / "threshold_probe_information_curve.csv")
    placebo = pd.read_csv(PROBE / "threshold_probe_placebo_curves.csv")
    band = (
        placebo.groupby(["scope", "target_family", "offset_minutes"])["information_stat"]
        .quantile(0.95)
        .rename("p95")
        .reset_index()
    )

    for (scope, target), obs in curve.groupby(["scope", "target_family"]):
        b = band.loc[(band["scope"] == scope) & (band["target_family"] == target)]
        ymath = _TARGET_MATH.get(target, target)
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        ax.plot(
            obs["offset_minutes"], obs["information_stat"],
            color=OBSERVED, lw=1.8, marker="o", ms=3.2,
            label=r"observed $I(t)$",
        )
        ax.plot(
            b["offset_minutes"], b["p95"],
            color=NULLBAND, lw=1.4, ls="--",
            label=r"null 95th pct.\ (per offset)",
        )
        sig = obs.loc[obs["is_significant"]]
        if not sig.empty:
            ax.scatter(
                sig["offset_minutes"], sig["information_stat"],
                color=FLAG, s=55, zorder=5, label=r"flagged ($q<0.05$)",
            )
        ax.set_xlabel(r"offset $t$ (minutes before release)")
        ax.set_ylabel(rf"$I(t)=\left|\,\mathrm{{corr}}\!\left(S_i(t),\,{ymath}_i\right)\right|$")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        safe_scope = scope.replace("subcategory/", "subcategory_")
        _save(fig, f"threshold_probe_{safe_scope}_{target}.png")


# --------------------------------------------------------------------------
# Shared p1_ figures, replotted from Paper 1 artifacts
# --------------------------------------------------------------------------

def p1_volatility_cluster() -> None:
    event = pd.read_csv(P1_ART / "efficiency_curve_aggregate.csv")
    plac = pd.read_csv(P1_ART / "efficiency_curve_placebo.csv")
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot(
        event["time_to_event"], event["rel_volatility"],
        color=OBSERVED, lw=1.5, label=r"event days",
    )
    ax.plot(
        plac["time_to_event"], plac["rel_volatility"],
        color=NULLBAND, lw=1.4, ls="--",
        label=r"weekday/time-of-day matched placebo",
    )
    ax.axvline(0, color=INK, lw=1.0, ls=":")
    ax.set_xlabel(r"event time $t$ (15-minute steps)")
    ax.set_ylabel(r"relative volatility")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save(fig, "p1_volatility_cluster.png")


def p1_volatility_bootstrap() -> None:
    boot = pd.read_csv(P1_ART / "placebo_bootstrap.csv")
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.fill_between(
        boot["time_to_event"], boot["placebo_p2_5"], boot["placebo_p97_5"],
        color=NULLBAND, alpha=0.35, lw=0,
        label=r"placebo 95\% band ($K=2000$)",
    )
    ax.plot(
        boot["time_to_event"], boot["placebo_mean"],
        color=NULLBAND, lw=1.2, ls="--", label=r"placebo mean",
    )
    ax.plot(
        boot["time_to_event"], boot["event_rel_vol"],
        color=OBSERVED, lw=1.5, label=r"event days",
    )
    sig = boot.loc[boot["fdr_sig"]]
    if not sig.empty:
        ax.scatter(
            sig["time_to_event"], sig["event_rel_vol"],
            color=FLAG, s=42, zorder=5, label=r"FDR-significant ($q<0.05$)",
        )
    ax.axvline(0, color=INK, lw=1.0, ls=":")
    ax.set_xlabel(r"event time $t$ (15-minute steps)")
    ax.set_ylabel(r"relative volatility")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save(fig, "p1_volatility_bootstrap.png")


def p1_leakage_performance() -> None:
    chk = pd.read_csv(P1_ART / "conditional_edge_leakage_check.csv")
    clean = pd.read_csv(P1_ART / "conditional_edge_clean_comparison.csv")
    trade = pd.read_csv(P1_ART / "trading_no_leakage.csv")
    leak_keys = {"full_window", "static_scaler"}

    rows = [
        (r["config"], r["wf_pooled_accuracy"] - r["wf_mean_baseline"])
        for _, r in chk.iterrows()
    ]
    rows.append((
        "clean engineered + window",
        clean["wf_pooled_accuracy"].iloc[0] - clean["majority_baseline"].iloc[0],
    ))
    edge = pd.DataFrame(rows, columns=["name", "edge"]).sort_values("edge")

    def color_a(name: str) -> str:
        key = name.split(" ")[0]
        if key in leak_keys:
            return LEAKED
        if key == "demeaned":
            return TRIAGE
        return CLEAN

    fig, ax = plt.subplots(
        1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.5, 1]}
    )
    colors = [color_a(n) for n in edge["name"]]
    ax[0].barh(range(len(edge)), edge["edge"], color=colors, alpha=0.9)
    ax[0].axvline(0, color=INK, lw=1)
    ax[0].set_yticks(range(len(edge)))
    ax[0].set_yticklabels(
        [str(n).replace("_", " ") for n in edge["name"]], fontsize=8.5
    )
    ax[0].set_xlabel(r"walk-forward accuracy $-$ baseline")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LEAKED, CLEAN, TRIAGE)]
    ax[0].legend(
        handles,
        [r"leaked construction", r"leak-free construction", r"de-mean diagnostic"],
        fontsize=8.5, loc="lower right", frameon=False,
    )

    t = trade.sort_values("mtm_sharpe", ascending=True)
    tcolors = [LEAKED if f in leak_keys else CLEAN for f in t["feature"]]
    ax[1].barh(range(len(t)), t["mtm_sharpe"], color=tcolors, alpha=0.9)
    ax[1].axvline(0, color=INK, lw=1)
    ax[1].set_yticks(range(len(t)))
    ax[1].set_yticklabels(
        [str(f).replace("_", " ") for f in t["feature"]], fontsize=8.5
    )
    ax[1].set_xlabel(r"mark-to-market Sharpe ratio")
    fig.tight_layout()
    _save(fig, "p1_leakage_performance.png")


def p1_synthetic_leakage() -> None:
    demo = pd.read_csv(P1_ART / "synthetic_leakage_demo.csv")
    order = ["full_window", "pre_decision", "raw_increments"]
    demo = demo.set_index("feature").loc[order].reset_index()
    colors = [LEAKED if f == "full_window" else CLEAN for f in demo["feature"]]
    labels = [str(f).replace("_", " ") for f in demo["feature"]]

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.0), sharey=True)
    panels = [
        ("oos_accuracy", "majority_baseline", r"single-split accuracy (pure noise)"),
        ("wf_pooled_accuracy", "wf_mean_baseline", r"walk-forward accuracy (pure noise)"),
    ]
    for k, (col, basecol, ylab) in enumerate(panels):
        ax[k].bar(range(len(demo)), demo[col], color=colors, alpha=0.92)
        ax[k].axhline(
            float(demo[basecol].iloc[0]), color=INK, lw=1.3, ls="--",
            label=r"majority baseline",
        )
        ax[k].set_xticks(range(len(demo)))
        ax[k].set_xticklabels(labels, fontsize=9)
        ax[k].set_ylabel(ylab)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LEAKED, CLEAN)]
    hl, ll = ax[0].get_legend_handles_labels()
    ax[0].legend(
        handles + hl,
        [r"leaked construction", r"leak-free construction"] + ll,
        frameon=False, fontsize=9, loc="upper right",
    )
    fig.tight_layout()
    _save(fig, "p1_synthetic_leakage.png")


# --------------------------------------------------------------------------
# Z-score panels (fig:trap and appendix), regenerated from the ACTIVE panel
# --------------------------------------------------------------------------

_ZPANEL_STEMS = {
    "crude_oil_inventories": "crude_oil",
    "nonfarm_payrolls": "nonfarm_payrolls",
    "cpi": "cpi",
    "jobless_claims": "jobless_claims",
    "home_sales": "home_sales",
}


def p1_zscore_panels() -> None:
    from src.common.helpers import resolve_optional_path
    from src.common.shared_base_settings import get_base_settings
    from src.figures.plot_trend_zscore_scatter import (
        classify_occurrences,
        label_panel,
        plot_subcategory as plot_zscore_subcategory,
        validate_panel,
    )

    settings = get_base_settings()
    processed = resolve_optional_path(settings.processed_data_output_dir, PROJECT_ROOT)
    metadata = resolve_optional_path(settings.metadata_output_dir, PROJECT_ROOT)
    panel = validate_panel(pd.read_csv(processed / "subcategory_zscore_panel.csv"))
    windows = pd.read_csv(metadata / "event_windows.csv")
    threshold = float(settings.trend_threshold)

    labels = classify_occurrences(panel, windows, threshold)
    labeled = label_panel(panel, labels)
    for subcategory, stem in _ZPANEL_STEMS.items():
        frame = labeled.loc[labeled["subcategory"].eq(subcategory)]
        if frame.empty:
            print(f"  [skip] {subcategory}")
            continue
        produced = plot_zscore_subcategory(
            subcategory=subcategory,
            frame=frame,
            output_dir=FIGS,
            threshold=threshold,
            point_size=10.0,
            alpha=0.75,
        )
        Path(produced).replace(FIGS / f"p1_zscore_panel_{stem}.png")
        print(f"  wrote p1_zscore_panel_{stem}.png")


def main() -> None:
    _style()
    FIGS.mkdir(parents=True, exist_ok=True)
    print("Main-text audit figures:")
    fig_information_curve()
    fig_null_distribution()
    fig_power_curve()
    fig_plumbing_validation()
    fig_subcategory_counts()
    print("Appendix companion-target curves:")
    threshold_probe_curves()
    print("Shared p1_ figures from Paper 1 artifacts:")
    p1_volatility_cluster()
    p1_volatility_bootstrap()
    p1_leakage_performance()
    p1_synthetic_leakage()
    print("Z-score panels from the active panel:")
    p1_zscore_panels()
    print("done")


if __name__ == "__main__":
    main()
