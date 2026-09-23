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

# Language of the in-figure text. "en" (default) reproduces the English figures
# byte-for-byte; "fr" renders every label, legend, and annotation in French for
# the manuscript/fr build. Set via the CLI (--lang fr) or by rebinding LANG.
LANG = "en"


def _tr(en: str, fr: str) -> str:
    """Return the French string when LANG == 'fr', else the English default."""
    return fr if LANG == "fr" else en


def _fnum(value: float, fmt: str = "%.3f") -> str:
    """Format a number, using the French decimal comma when LANG == 'fr'."""
    s = fmt % value
    return s.replace(".", "{,}") if LANG == "fr" else s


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
            # T1/inputenc so accented French labels compile under usetex; inert
            # for the accent-free English labels.
            "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}",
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
        label=_tr(r"observed $I(t)$", r"$I(t)$ observé"),
    )
    if p95 <= y_max:
        ax.axhline(
            p95, color=NULLBAND, lw=1.4, ls="--",
            label=_tr(r"null 95th pct.\ of maxima",
                      r"95\textsuperscript{e} centile nul des maxima"),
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
            label=(_tr(r"null 95th pct. = %s (above axis)",
                       r"95\textsuperscript{e} centile nul = %s (hors axe)") % _fnum(p95)),
        )
    sig = curve.loc[curve["is_significant"]]
    if not sig.empty:
        sig_visible = sig["information_stat"].clip(upper=y_max)
        ax.scatter(
            sig["offset_minutes"], sig_visible,
            color=FLAG, s=55, zorder=5,
            label=_tr(r"isolated crossing ($q<0.05$)",
                      r"franchissement isolé ($q<0{,}05$)"),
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
            label=(_tr(r"observed $I(t)> %s$", r"$I(t) > %s$ observé") % _fnum(y_max, "%.2f")),
        )
    ax.set_xlabel(_tr(r"offset $t$ (minutes before release)",
                      r"décalage $t$ (minutes avant publication)"))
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
    _sep = "\\," if LANG == "fr" else "{,}"
    b_label = f"{len(nulls):,}".replace(",", _sep)
    _null_lab = _tr(r"permutation null of", r"loi nulle de permutation de")
    ax.hist(nulls, bins=40, color=NULLBAND, alpha=0.55, edgecolor="white", linewidth=0.4,
            label=rf"{_null_lab} $M^{{(b)}}$ ($B={b_label}$)")
    ax.axvline(p95, color=INK, lw=1.3, ls="--",
               label=_tr(r"null 95th percentile", r"95\textsuperscript{e} centile nul"))
    _obs_lab = _tr(r"observed $M^{(0)}$", r"$M^{(0)}$ observé")
    ax.axvline(observed, color=FLAG, lw=2.0,
               label=rf"{_obs_lab} ($q={_fnum(q)}$)")
    ax.set_xlabel(_tr(r"maximum information statistic $\max_{t}\,\hat{I}(t)$",
                      r"statistique d'information maximale $\max_{t}\,\hat{I}(t)$"))
    ax.set_ylabel(_tr(r"number of permutations", r"nombre de permutations"))
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save(fig, "fig_null_distribution.png")


def fig_power_curve() -> None:
    grid = pd.read_csv(SURPRISE / "surprise_power_multiseed.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(
        grid["beta"], grid["detection_rate"],
        color=OBSERVED, lw=1.8, marker="o", ms=6,
        label=_tr(r"detection rate (100 seeds)", r"taux de détection (100 graines)"),
    )
    ax.axvline(
        0.125, color=FLAG, lw=1.3, ls="--",
        label=_tr(r"certified floor $\rho\approx 0.12$",
                  r"plancher certifié $\rho\approx 0{,}12$"),
    )
    ax.set_xlabel(_tr(r"injected strength $\beta$ (induced correlation $\rho$)",
                      r"force injectée $\beta$ (corrélation induite $\rho$)"))
    ax.set_ylabel(_tr(r"detection rate", r"taux de détection"))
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
    ax.axhline(0.05, color=INK, lw=1.2, ls="--", label=_tr(r"$q=0.05$", r"$q=0{,}05$"))
    ax.set_yscale("log")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(_tr(["planted leakage", "shuffled labels"],
                           ["fuite implantée", "étiquettes mélangées"]))
    ax.set_ylabel(_tr(r"minimum $q$-value (log scale)",
                      r"$q$-valeur minimale (échelle log)"))
    for rect, value in zip(bars, (planted, shuffled)):
        ax.annotate(
            rf"$q={_fnum(value)}$",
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
    ax.set_xlabel(_tr(r"usable occurrences $n$", r"occurrences exploitables $n$"))
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c)
        for c in (CLEAN, OBSERVED, NULLBAND, TRIAGE)
    ]
    ax.legend(
        handles,
        [
            _tr(r"powered ($\rho\approx 0.15$)", r"puissant ($\rho\approx 0{,}15$)"),
            _tr(r"weak ($\rho\approx 0.30$)", r"faible ($\rho\approx 0{,}30$)"),
            _tr(r"marginal ($n\approx 60$)", r"marginal ($n\approx 60$)"),
            _tr(r"underpowered / no surprise", r"sous-puissant / sans surprise"),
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
            label=_tr(r"observed $I(t)$", r"$I(t)$ observé"),
        )
        ax.plot(
            b["offset_minutes"], b["p95"],
            color=NULLBAND, lw=1.4, ls="--",
            label=_tr(r"null 95th pct.\ (per offset)",
                      r"95\textsuperscript{e} centile nul (par décalage)"),
        )
        sig = obs.loc[obs["is_significant"]]
        if not sig.empty:
            ax.scatter(
                sig["offset_minutes"], sig["information_stat"],
                color=FLAG, s=55, zorder=5,
                label=_tr(r"flagged ($q<0.05$)", r"signalé ($q<0{,}05$)"),
            )
        ax.set_xlabel(_tr(r"offset $t$ (minutes before release)",
                      r"décalage $t$ (minutes avant publication)"))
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
        color=OBSERVED, lw=1.5, label=_tr(r"event days", r"jours d'événement"),
    )
    ax.plot(
        plac["time_to_event"], plac["rel_volatility"],
        color=NULLBAND, lw=1.4, ls="--",
        label=_tr(r"weekday/time-of-day matched placebo",
                  r"placebo apparié (jour/heure)"),
    )
    ax.axvline(0, color=INK, lw=1.0, ls=":")
    ax.set_xlabel(_tr(r"event time $t$ (15-minute steps)",
                      r"temps d'événement $t$ (pas de 15 min)"))
    ax.set_ylabel(_tr(r"relative volatility", r"volatilité relative"))
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _save(fig, "p1_volatility_cluster.png")


def p1_volatility_bootstrap() -> None:
    boot = pd.read_csv(P1_ART / "placebo_bootstrap.csv")
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.fill_between(
        boot["time_to_event"], boot["placebo_p2_5"], boot["placebo_p97_5"],
        color=NULLBAND, alpha=0.35, lw=0,
        label=_tr(r"placebo 95\% band ($K=2000$)", r"bande placebo à 95\% ($K=2\,000$)"),
    )
    ax.plot(
        boot["time_to_event"], boot["placebo_mean"],
        color=NULLBAND, lw=1.2, ls="--", label=_tr(r"placebo mean", r"moyenne placebo"),
    )
    ax.plot(
        boot["time_to_event"], boot["event_rel_vol"],
        color=OBSERVED, lw=1.5, label=_tr(r"event days", r"jours d'événement"),
    )
    sig = boot.loc[boot["fdr_sig"]]
    if not sig.empty:
        ax.scatter(
            sig["time_to_event"], sig["event_rel_vol"],
            color=FLAG, s=42, zorder=5,
            label=_tr(r"FDR-significant ($q<0.05$)", r"significatif FDR ($q<0{,}05$)"),
        )
    ax.axvline(0, color=INK, lw=1.0, ls=":")
    ax.set_xlabel(_tr(r"event time $t$ (15-minute steps)",
                      r"temps d'événement $t$ (pas de 15 min)"))
    ax.set_ylabel(_tr(r"relative volatility", r"volatilité relative"))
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
    ax[0].set_xlabel(_tr(r"walk-forward accuracy $-$ baseline",
                         r"précision walk-forward $-$ référence"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LEAKED, CLEAN, TRIAGE)]
    ax[0].legend(
        handles,
        [_tr(r"leaked construction", r"construction avec fuite"),
         _tr(r"leak-free construction", r"construction sans fuite"),
         _tr(r"de-mean diagnostic", r"diagnostic de centrage")],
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
    ax[1].set_xlabel(_tr(r"mark-to-market Sharpe ratio",
                         r"ratio de Sharpe (valeur de marché)"))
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
        ("oos_accuracy", "majority_baseline",
         _tr(r"single-split accuracy (pure noise)", r"précision découpage unique (bruit pur)")),
        ("wf_pooled_accuracy", "wf_mean_baseline",
         _tr(r"walk-forward accuracy (pure noise)", r"précision walk-forward (bruit pur)")),
    ]
    for k, (col, basecol, ylab) in enumerate(panels):
        ax[k].bar(range(len(demo)), demo[col], color=colors, alpha=0.92)
        ax[k].axhline(
            float(demo[basecol].iloc[0]), color=INK, lw=1.3, ls="--",
            label=_tr(r"majority baseline", r"référence majoritaire"),
        )
        ax[k].set_xticks(range(len(demo)))
        ax[k].set_xticklabels(labels, fontsize=9)
        ax[k].set_ylabel(ylab)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (LEAKED, CLEAN)]
    hl, ll = ax[0].get_legend_handles_labels()
    ax[0].legend(
        handles + hl,
        [_tr(r"leaked construction", r"construction avec fuite"),
         _tr(r"leak-free construction", r"construction sans fuite")] + ll,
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
    import src.figures.plot_trend_zscore_scatter as _zscatter
    from src.figures.plot_trend_zscore_scatter import (
        classify_occurrences,
        label_panel,
        plot_subcategory as plot_zscore_subcategory,
        validate_panel,
    )

    _zscatter.LANG = LANG  # propagate the figure language to the scatter module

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


def _run(lang: str = "en", out: str | None = None) -> None:
    global LANG, FIGS
    LANG = lang
    if out is not None:
        FIGS = Path(out)
    main()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regenerate the paper figures.")
    parser.add_argument("--lang", choices=["en", "fr"], default="en",
                        help="language of the in-figure text (default: en)")
    parser.add_argument("--out", default=None,
                        help="output directory (default: the paper's figures/)")
    args = parser.parse_args()
    _run(args.lang, args.out)
