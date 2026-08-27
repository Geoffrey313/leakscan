# No News Before the News: reproduction repository

Code, data, artifacts, and figures for the paper:

> **No News Before the News**
> A power-validated test of information leakage around macroeconomic releases.
> Author: Anonymous (double-blind review).

The paper asks whether the content of scheduled macroeconomic announcements is
reflected in index-futures prices before the official release. The answer, on
1,715 releases and five years of Micro E-mini NASDAQ-100 futures, is a powered
negative: no sustained common-sign footprint of the announcement surprise above
a certified detection floor near a correlation of 0.12. The test certifies its
own power by recovering synthetic leakage planted in the real data.

Everything needed to reproduce the paper is in this repository: the analysis
code, the input data, the archived artifacts underlying every reported number,
and the figures. The manuscript itself is not distributed here. The input data
were provided by the data provider and are released publicly with the provider's permission
(see `data/README.md`).

## Research question and hypotheses

The paper asks a single question: is the content of a scheduled macroeconomic
announcement, its surprise relative to consensus, reflected in index-futures
prices before the official release, above a strength the test can certify?

The alternative is formalised as two implications tested against a common null.
Under the null the pre-release information curve `I(t) = |corr(S(t), Y)|`, the
absolute correlation between the pre-release signal at offset `t` and the surprise
`Y`, is flat at zero at every offset.

- **H1 (level).** There is a contiguous band of offsets over which `I(t)` is
  positive, with an onset defined as the earliest offset beginning a run of at
  least two jointly significant grid points.
- **H2 (shape).** The footprint strengthens towards the release, measured by the
  rank-trend statistic `T = spearman(t, I(t))` with `t` increasing towards zero.

A positive finding is credited only when the footprint is both elevated (H1) and
building (H2). The main result answers both: the omnibus flatness null is only
marginally rejected (q=0.028) and the leakage-form test does not reject (cluster
q=0.067), a powered negative down to an induced correlation near 0.12.

## Quick start

```bash
pip install -r requirements.txt

python reproduce.py list            # every stage, figure, and table
python reproduce.py tables          # print each paper table from the artifacts
python reproduce.py figures         # regenerate the audit figures from the artifacts
python reproduce.py run all --quick # fast end-to-end pipeline check (reduced draws)
python reproduce.py run all         # full pipeline at the paper's settings
```

`reproduce.py` is the single entry point. Stages can be run individually
(`python reproduce.py run power-control`) or by group
(`python reproduce.py run robustness`); a single figure or table is selected with
`--name`. Fresh outputs never overwrite the reference artifacts: stage scripts
write their CSVs to the untracked `output/reproduce/` tree, and fresh figures go
to `output/figures/`. Use `python reproduce.py run <stage> --compare-reference`
for mapped stages to compare scratch outputs against `artifacts/`.

The tracked `artifacts/` and `figures/` are a deliberate choice. A pure
reproduction repository would ship only code and regenerate every result, but
here the archived outputs serve as the hashed reference that makes two things
possible: reading every paper number without running the pipeline, and the
`python reproduce.py verify` check that recomputes each artifact's SHA-256 and
compares it against the committed manifest. Fresh runs never touch these files, so
they remain a fixed baseline rather than mutable state; the code is still the
sole source of every value.

## Repository layout

```
reproduce.py              orchestrator: runs stages, figures, and tables
data/                input data (one-minute prices, event panel, macro calendar, event windows)
src/                 all reproduction code, split by role
  common/            shared helpers and the repo-local settings module
  data/              data reading and cleaning (calendar, prices)
  engine/            feature construction for the trend-prediction case
  analysis/          the runnable analysis stages, invoked by the entry point
    audit/           the surprise audit (aggregate and per-category probes)
    validation/      positive controls: power certification and plumbing tests
    robustness/      multi-seed, shape, base-anchor, and time-of-day checks
    extensions/      order-flow, liquidity, price, and the 2013 Michigan benchmark
  figures/           figure and table generation from the artifacts
assets/reference/    event-name taxonomy (YAML) and window labels
artifacts/           reference CSV outputs underlying every number in the paper (with SHA256SUMS.txt)
figures/             reference figures as used in the paper
output/              fresh figures from your own runs (not tracked)
papers/              fresh CSV outputs from your own stage runs (not tracked)
```

`src/common/shared_base_settings.py` is a documented, repo-local slim version
of the original project's settings module, and stage path defaults were
adjusted to this repository's layout. The runnable analysis lives under
`src/analysis/`; the entry point invokes each stage as a module, and `src/`
holds the whole reproduction package split by role.
All other code is identical to the research pipeline it was extracted from.

## Verifying the paper without computation

Every statistic quoted in the paper corresponds to a CSV in `artifacts/`,
printable via `python reproduce.py tables --name <table>`:

| Table | Paper result | Artifact |
|---|---|---|
| `aggregate` | n=1,715, max 0.074, q=0.028 at -150 (B=50k), no onset | `surprise_probe_summary.csv` |
| `power` | 0/5 detections below 0.10, 5/5 from 0.125 | `surprise_power_multiseed.csv` |
| `plumbing` | perfect leakage recovered at -30; shuffled labels null | `surprise_plumbing_tests.csv` |
| `category` | per-category audit, all null after FDR | `surprise_category_probe.csv` |
| `shape` | T=+0.05, p=0.41; ramp control fires | `surprise_shape_test.csv` |
| `anchor` | closer anchors reveal nothing | `surprise_base_anchor_sweep.csv` |
| `spearman` | rank statistic confirms the null | `surprise_spearman_null.csv` |
| `support` | event universe and support gradient | `subcategory_counts_extended.csv` |
| `descriptive-stats` | N, mean, sd, min, P25, median, P75, max of the test variables | `descriptive_stats.csv` |
| `sign-aligned` | cross-fitted, both directions null (q=0.38, q=0.43) | `sign_aligned_aggregate.csv` |
| `sign-aligned-power` | per-direction floor certified (~0.12) | `sign_aligned_power.csv` |
| `kappa-bound` | CPI kappa>=0.16, floor multiplier <=2.5 | `kappa_bound.csv` |
| `subperiod` | full null; ex-2020 candidate (q=0.012) | `surprise_subperiod.csv` |
| `subperiod-spearman` | ex-2020 candidate: no cluster under ranks | `surprise_subperiod_spearman.csv` |
| `subperiod-signaligned` | same-sample alignment: max 0.089 -> 0.045 | `surprise_subperiod_signaligned.csv` |
| `subperiod-split` | 2021-22 q=0.006 / 2023-25 q=0.34 | `surprise_subperiod_split.csv` |
| `subperiod-disjoint-fwd` | out-of-period signs, forward: null (q=0.09) | `surprise_subperiod_signdisjoint_fwd.csv` |
| `subperiod-disjoint-rev` | out-of-period signs, reverse: null (q=0.65) | `surprise_subperiod_signdisjoint_rev.csv` |
| `ex2020-category` | ex-2020 per-category FDR: no survivor | `ex2020_category/surprise_category_probe.csv` |
| `ex2020-anchor` | ex-2020 detection only at base -180 | `ex2020_anchor/surprise_base_anchor_sweep.csv` |
| `strata-year` | category-by-year stratified null: omnibus q=0.041, cluster q=0.086 | `strata_year/surprise_probe_summary.csv` |
| `strata-era` | category-by-era stratified null: omnibus q=0.032, cluster q=0.073 | `strata_era/surprise_probe_summary.csv` |
| `orderflow` | order-flow channel null, full n=2,113 and hold-out n=391 | `channels/ofi_curve.csv` |
| `price-oos` | price channel on the extended 2020-2026 sample | `channels/price_curve.csv` |
| `liquidity` | liquidity/activity battery, null on the surprise | `channels/liquidity_curves.csv` |
| `michigan` | 2013 benchmark: fires before (q<0.0005), silent after | `benchmark/michigan_2013_curve.csv` |

The directional and magnitude companion targets are under
`artifacts/threshold_probe/` and `artifacts/threshold_timeofday_placebo/`.

Every reference artifact is fingerprinted in a committed SHA-256 manifest,
`artifacts/SHA256SUMS.txt`. To confirm the shipped numbers have not drifted:

```bash
python reproduce.py verify        # recompute and compare every artifact's SHA-256
```

It exits non-zero and names any file that mismatches, is missing, or is not yet
listed. The manifest is standard `sha256sum` format, so `sha256sum -c
artifacts/SHA256SUMS.txt` from the repository root works too. After extending the
pipeline, refresh it with `python reproduce.py verify --update`.

For stages with a reference-output mapping, a scratch rerun can be checked without
mutating `artifacts/`:

```bash
python reproduce.py run descriptive-stats --compare-reference
```

## Running the pipeline

The stages, in the order `python reproduce.py run all` executes them:

| Stage | Group | What it does |
|---|---|---|
| `surprise-probe` | audit | aggregate information curve, max-stat null, onset rule |
| `category-probe` | audit | per-category audit with per-category positive controls and FDR |
| `descriptive-stats` | audit | descriptive statistics of the surprise, signal, and reaction variables |
| `sign-aligned` | audit | cross-fitted sign-aligned aggregate test (disjoint train/test signs) |
| `power-control` | validation | injected-leakage detection-floor sweep |
| `plumbing` | validation | perfect-leakage and shuffled-label validity tests |
| `sign-aligned-power` | validation | detection-floor certification of the sign-aligned test |
| `robustness` | robustness | multi-seed power curve and Spearman-statistic null |
| `shape-test` | robustness | build-toward-release trend test with ramp control |
| `anchor-sweep` | robustness | base-anchor robustness sweep |
| `timeofday-placebo` | robustness | time-of-day placebo for the magnitude target |
| `kappa-bound` | robustness | surprise-reliability kappa lower bound and floor multiplier |
| `subperiod` | robustness | subperiod rerun (full / ex-2020 / 2020-only) with floor check |
| `subperiod-spearman` | robustness | battery: rank-statistic rerun of the ex-2020 candidate |
| `subperiod-signaligned` | robustness | battery: same-sample sign-aligned rerun |
| `subperiod-split` | robustness | battery: 2021-22 vs 2023-25 split |
| `subperiod-disjoint-fwd` | robustness | battery: 2021-22 signs applied out-of-period to 2023-25 |
| `subperiod-disjoint-rev` | robustness | battery: 2023-25 signs applied out-of-period to 2021-22 |
| `ex2020-category` | robustness | battery: per-category probe ex-2020 with FDR |
| `ex2020-anchor` | robustness | battery: base-anchor sweep ex-2020 |
| `strata-year` | robustness | aggregate omnibus/cluster under category-by-year permutation strata |
| `strata-era` | robustness | aggregate omnibus/cluster under category-by-era permutation strata |
| `orderflow` | extensions | order-flow channel audit on signed-volume imbalance |
| `price-oos` | extensions | price channel on the extended 2020-2026 sample (order-flow comparison) |
| `liquidity` | extensions | liquidity and activity battery against the surprise magnitude |
| `michigan` | extensions | 2013 Michigan early-access benchmark on IVE prices |

Each stage is an ordinary module under `src/analysis/` and can also be invoked
directly (run from the repository root with `PYTHONPATH=.`); `reproduce.py list`
shows the exact invocation, and `reproduce.py run` prints it before executing. The
stages read the macro calendar and event-name mapping from their defaults in
`data/` and `assets/reference/`, so only `--price-data` and `--panel` need to
be passed explicitly.

All stages are deterministic: random seeds are fixed (the multi-seed power
certification sweeps seeds explicitly), so the reported detection floor and
null verdicts reproduce exactly. A full run at paper settings takes a few
hours on a laptop; `--quick` verifies the plumbing in minutes.

### Subperiod verification battery

The supplement's subperiod battery (the ex-2020 candidate and its disposition)
runs as ordinary stages, all included in `python reproduce.py run all`: `subperiod`
(the primary Pearson rerun), `subperiod-spearman`, `subperiod-signaligned`,
`subperiod-split`, `subperiod-disjoint-fwd`, `subperiod-disjoint-rev`, and the
ex-2020 reruns `ex2020-category` and `ex2020-anchor`. Each is a single
invocation of `run_surprise_subperiod.py`, the category probe, or the anchor
sweep with the flags shown by `reproduce.py list`. The archived outcomes are under
`artifacts/threshold_surprise_probe/` (`surprise_subperiod*.csv`,
`ex2020_category/`, `ex2020_anchor/`) and print via
`python reproduce.py tables --name subperiod` and the related table names.

The motivating case in the paper (the release-region volatility cluster and
the collapse of the leaked directional edge) comes from a companion study on a
fifteen-minute panel of the same market; its figures ship pre-rendered as
`figures/p1_*.png`.

## Environment

Python 3.11 or later. Versions pinned in `requirements.txt` are the ones the
paper's results were produced with. Figure regeneration uses LaTeX text
rendering to match the manuscript; pass `--no-tex` to `reproduce.py figures` if no
TeX installation is available.

## Citation

If you use this code, the data, or the audit protocol, please cite the paper
(full reference to be added upon publication).
