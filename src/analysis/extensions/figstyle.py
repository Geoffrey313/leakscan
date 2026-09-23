# src/analysis/extensions/figstyle.py
"""
Shared figure house style for every extension/manuscript figure.

Manuscript figure rules (see MANUSCRIPT_RESTRUCTURE_PLAN.md, "Figure styling
standard"): LaTeX-ready output, NO in-figure title, legend and axis labels only
(interpretation lives in the LaTeX caption), and one fixed palette reused across
all plots so a channel or era keeps its colour paper-wide.

Usage:
    import figstyle
    figstyle.apply()               # set rcParams
    figstyle.C["primary"] ...      # palette
"""
import matplotlib

# One shared palette, paper-wide.
C = {
    "primary": "#1f3b73",     # deep blue: primary series, clean/null
    "leak": "#b00020",        # red: leak / positive / before-shutdown / release days
    "leak_fill": "#f3d9d6",   # light red fill for shaded leak-on regions
    "placebo": "#b9c4dd",     # muted slate: secondary / placebo
    "placebo_red": "#f2b8be", # light red: placebo paired with the red series
    "ref": "#666666",         # reference lines
}

# Line conventions: solid = observed, dashed = null/after, dotted = threshold band.


def apply() -> None:
    matplotlib.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 10,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.titlesize": 10,       # titles are not used, but keep sane if one slips in
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "legend.framealpha": 0.9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        # T1/inputenc so accented French labels compile if usetex is enabled;
        # inert while text.usetex is off (this module renders via mathtext, so
        # accented French already renders through the serif font engine).
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}",
    })


__all__ = ["C", "apply"]
