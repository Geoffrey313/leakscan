# leakscan — reproduction repository for "No News Before the News"

Code, data, artifacts, and figures for the paper:

> **No News Before the News**
> A power-validated test of information leakage around macroeconomic releases.
> G. Ducournau, Y. Wang, J. Li.

The paper asks whether the content of scheduled macroeconomic announcements is
reflected in index-futures prices before the official release. The answer, on
1,715 releases and five years of Micro E-mini NASDAQ-100 futures, is a powered
negative: no sustained common-sign footprint of the announcement surprise above
a certified detection floor near a correlation of 0.12. The test certifies its
own power by recovering synthetic leakage planted in the real data.

Everything needed to reproduce the paper is in this repository: the analysis
code, the input data, the archived artifacts underlying every reported number,
and the figures. The manuscript itself is not distributed here.

## Quick start

```bash
pip install -r requirements.txt

python main.py list            # every stage, figure, and table
python main.py tables          # print each paper table from the artifacts
python main.py figures         # regenerate the audit figures from the artifacts
python main.py run all --quick # fast end-to-end pipeline check (reduced draws)
python main.py run all         # full pipeline at the paper's settings
```

`main.py` is the single entry point. Stages can be run individually
(`python main.py run power-control`) or by group
(`python main.py run robustness`); a single figure or table is selected with
`--name`. Fresh outputs never overwrite the reference artifacts.

## Repository layout

```
main.py              orchestrator: runs stages, figures, and tables
data/                input data (one-minute prices, event panel, macro calendar, event windows)
scripts/
  audit/             the surprise audit (aggregate and per-category probes)
  validation/        positive controls: power certification and plumbing tests
  robustness/        multi-seed, shape, base-anchor, and time-of-day checks
  figures/           figure generation from the artifacts
src/                 minimal library code the scripts import
assets/reference/    event-name taxonomy (YAML) and window labels
artifacts/           reference CSV outputs underlying every number in the paper
figures/             reference figures as used in the paper
output/              fresh outputs from your own runs (not tracked)
```

`src/configs/shared_base_settings.py` is a documented, repo-local slim version
of the original project's settings module, and script path defaults were
adjusted to this repository's layout. All other code is identical to the
research pipeline it was extracted from.

## Verifying the paper without computation

Every statistic quoted in the paper corresponds to a CSV in `artifacts/`,
printable via `python main.py tables --name <table>`:

| Table | Paper result | Artifact |
|---|---|---|
| `aggregate` | n=1,715, max 0.074, q=0.031 at -150, no onset | `surprise_probe_summary.csv` |
| `power` | 0/5 detections below 0.10, 5/5 from 0.125 | `surprise_power_multiseed.csv` |
| `plumbing` | perfect leakage recovered at -30; shuffled labels null | `surprise_plumbing_tests.csv` |
| `category` | per-category audit, all null after FDR | `surprise_category_probe.csv` |
| `shape` | T=+0.05, p=0.41; ramp control fires | `surprise_shape_test.csv` |
| `anchor` | closer anchors reveal nothing | `surprise_base_anchor_sweep.csv` |
| `spearman` | rank statistic confirms the null | `surprise_spearman_null.csv` |
| `support` | event universe and support gradient | `subcategory_counts_extended.csv` |

The directional and magnitude companion targets are under
`artifacts/threshold_probe/` and `artifacts/threshold_timeofday_placebo/`.

## Running the pipeline

The stages, in the order `python main.py run all` executes them:

| Stage | Group | What it does |
|---|---|---|
| `surprise-probe` | audit | aggregate information curve, max-stat null, onset rule |
| `category-probe` | audit | per-category audit with per-category positive controls and FDR |
| `power-control` | validation | injected-leakage detection-floor sweep |
| `plumbing` | validation | perfect-leakage and shuffled-label validity tests |
| `robustness` | robustness | multi-seed power curve and Spearman-statistic null |
| `shape-test` | robustness | build-toward-release trend test with ramp control |
| `anchor-sweep` | robustness | base-anchor robustness sweep |
| `timeofday-placebo` | robustness | time-of-day placebo for the magnitude target |

Each stage is an ordinary script under `scripts/` and can also be invoked
directly (run from the repository root with `PYTHONPATH=.`); `main.py list`
shows the exact invocation, and `main.py run` prints it before executing. The
scripts read the macro calendar and event-name mapping from their defaults in
`data/` and `assets/reference/`, so only `--price-data` and `--panel` need to
be passed explicitly.

All stages are deterministic: random seeds are fixed (the multi-seed power
certification sweeps seeds explicitly), so the reported detection floor and
null verdicts reproduce exactly. A full run at paper settings takes a few
hours on a laptop; `--quick` verifies the plumbing in minutes.

The motivating case in the paper (the release-region volatility cluster and
the collapse of the leaked directional edge) comes from a companion study on a
fifteen-minute panel of the same market; its figures ship pre-rendered as
`figures/p1_*.png`.

## Environment

Python 3.10 or later. Versions pinned in `requirements.txt` are the ones the
paper's results were produced with. Figure regeneration uses LaTeX text
rendering to match the manuscript; pass `--no-tex` to `main.py figures` if no
TeX installation is available.

## Citation

If you use this code, the data, or the audit protocol, please cite the paper
(full reference to be added upon publication).
