"""Y_surprise leakage probe for Paper 2.

Tests the genuine content-leakage question: do pre-event prices contain
information about the release *surprise* (Actual - Forecast) before the public
timestamp?

I_surprise(t) = |corr(S_i(t), surprise_z_i)| over a grid of pre-event offsets,
where S_i(t) = log(P_{t} / P_{-180}) is the signed pre-event price move using only
prices at or before offset t. The null shuffles the surprise within subcategory
and takes the max stat across offsets (whole-curve FWER control).

Two-level inference. The max statistic is the omnibus flatness test: any single
offset relating to the surprise rejects it. The leakage-form alternative,
however, predicts a contiguous footprint (the two-offset onset rule), so the
decision rule itself is also run as an exact test: the cluster statistic is the
maximum over adjacent offset pairs of the smaller of the two information values,
recomputed on every permutation draw, and reported with its own exact q. An
isolated single-offset crossing can reject the omnibus test while leaving the
cluster test null; that pair of numbers is the paper's two-level result.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.data_cleaner import load_mapping

DEFAULT_MACRO = Path("data/macro_event_from_2000.csv")
DEFAULT_MAPPING = Path("assets/reference/event_name_mapping.yaml")
DEFAULT_PANEL = Path("results/NASDAQ-F15-L180/processed_data/subcategory_zscore_panel.csv")
DEFAULT_OUTPUT = Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe")

_SUFFIX = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def _parse_value(raw: object) -> float:
    if raw is None:
        return np.nan
    text = str(raw).strip().replace(",", "").replace("%", "")
    if text in {"", "nan", "NaN"}:
        return np.nan
    mult = 1.0
    if text and text[-1].upper() in _SUFFIX:
        mult = _SUFFIX[text[-1].upper()]
        text = text[:-1]
    try:
        return float(text) * mult
    except ValueError:
        return np.nan


def _load_surprise(macro_path: Path, mapping_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(macro_path, encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]
    _, _, secondary_map, _ = load_mapping(str(mapping_path))

    def base_name(evt: str) -> str:
        return re.sub(r"\s*\([A-Za-z]{3}\)\s*$", "", str(evt)).strip()

    current_date: pd.Timestamp | None = None
    rows: list[dict[str, object]] = []
    for record in raw.itertuples(index=False):
        time_cell = str(getattr(record, "Time", "")).strip()
        event_cell = getattr(record, "Event", np.nan)
        is_event = isinstance(event_cell, str) and event_cell.strip() != ""
        if not is_event:
            parsed = pd.to_datetime(time_cell, errors="coerce")
            if pd.notna(parsed):
                current_date = pd.Timestamp(parsed).normalize()
            continue
        if current_date is None or not re.match(r"^\d{1,2}:\d{2}$", time_cell):
            continue
        name = str(event_cell).strip()
        subcat = secondary_map.get(name) or secondary_map.get(base_name(name))
        if subcat is None:
            continue
        actual = _parse_value(getattr(record, "Actual", np.nan))
        forecast = _parse_value(getattr(record, "Forecast", np.nan))
        if not np.isfinite(actual) or not np.isfinite(forecast):
            continue
        rows.append(
            {
                "date": current_date,
                "subcategory": subcat,
                "surprise": actual - forecast,
            }
        )
    surprises = pd.DataFrame(rows)
    # one surprise per (date, subcategory) -- if duplicates, average.
    # Standardization is deferred to _build_samples so it is computed on the
    # analysis-window events only (full-history std is inflated by regime
    # outliers, e.g. COVID-era claims, which collapses recent surprise variance).
    return surprises.groupby(["date", "subcategory"], as_index=False)["surprise"].mean()


def _load_prices(path: Path, price_column: str) -> dict[pd.Timestamp, float]:
    prices = pd.read_csv(path)
    dt_col = "Datetime" if "Datetime" in prices.columns else "datetime"
    prices[dt_col] = pd.to_datetime(prices[dt_col], errors="coerce")
    prices[price_column] = pd.to_numeric(prices[price_column], errors="coerce")
    prices = prices.dropna(subset=[dt_col, price_column])
    prices = prices[prices[price_column].gt(0)].drop_duplicates(dt_col, keep="last")
    return dict(zip(prices[dt_col], prices[price_column], strict=True))


def _build_samples(
    surprises: pd.DataFrame,
    occurrences: pd.DataFrame,
    price_map: dict[pd.Timestamp, float],
    offsets: list[int],
    base_offset: int,
) -> pd.DataFrame:
    occ = occurrences.copy()
    occ["date"] = occ["datetime_occurrence"].dt.normalize()
    merged = occ.merge(surprises, on=["date", "subcategory"], how="inner")
    # window-local standardization within subcategory (computed on joined events)
    grp = merged.groupby("subcategory")["surprise"]
    merged["surprise_z"] = (merged["surprise"] - grp.transform("mean")) / grp.transform("std")
    merged = merged.dropna(subset=["surprise_z"])

    rows: list[dict[str, object]] = []
    for record in merged.itertuples(index=False):
        dt = pd.Timestamp(record.datetime_occurrence)
        p_base = price_map.get(dt + pd.Timedelta(minutes=base_offset))
        if p_base is None:
            continue
        row: dict[str, object] = {
            "subcategory": str(record.subcategory),
            "surprise_z": float(record.surprise_z),
            "occurrence": dt,
        }
        for offset in offsets:
            price = price_map.get(dt + pd.Timedelta(minutes=offset))
            row[f"S_{offset}"] = float(np.log(price / p_base)) if price else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_abscorr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    x, y = x[mask], y[mask]
    if np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan
    return float(abs(np.corrcoef(x, y)[0, 1]))


def _curve(samples: pd.DataFrame, y: np.ndarray, offsets: list[int]) -> np.ndarray:
    return np.asarray(
        [_safe_abscorr(samples[f"S_{o}"].to_numpy(dtype=float), y) for o in offsets],
        dtype=float,
    )


def _cluster_stat(curve: np.ndarray) -> float:
    """Cluster-level statistic: max over adjacent offset pairs of the smaller of
    the two information values. This is the exact-test form of the two-offset
    onset rule; a large value requires two neighbouring offsets to be jointly
    elevated, which is the contiguous footprint the leakage alternative predicts.
    Pairs with a missing member are skipped."""
    pair_min = np.fmin(curve[:-1], curve[1:])
    valid = ~(np.isnan(curve[:-1]) | np.isnan(curve[1:]))
    if not valid.any():
        return np.nan
    return float(np.max(pair_min[valid]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-data", type=Path, required=True)
    parser.add_argument("--price-column", default="Close")
    parser.add_argument("--macro", type=Path, default=DEFAULT_MACRO)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--base-offset", type=int, default=-180)
    parser.add_argument("--min-cluster", type=int, default=2)
    parser.add_argument(
        "--strata",
        choices=["category", "category-year", "category-era"],
        default="category",
        help=(
            "Permutation strata. 'category' is the paper's baseline (exchangeability "
            "within subcategory over the full window). 'category-year' and "
            "'category-era' (pre/post 2023) restrict shuffles to category-by-period "
            "cells, exact under the weaker assumption of local exchangeability; used "
            "as the regime-robustness rerun. The observed curve is unchanged, only "
            "the null draws differ."
        ),
    )
    args = parser.parse_args()

    offsets = list(range(-175, 0, 5))
    surprises = _load_surprise(args.macro, args.mapping)
    price_map = _load_prices(args.price_data, args.price_column)
    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()

    samples = _build_samples(surprises, occ, price_map, offsets, args.base_offset)
    n = len(samples)
    if n < 10:
        raise SystemExit(f"Too few joined surprise samples: {n}")
    y = samples["surprise_z"].to_numpy(dtype=float)
    observed = _curve(samples, y, offsets)

    # permutation groups; the baseline preserves category composition, the
    # stratified variants additionally preserve the period composition
    if args.strata == "category":
        strata_key = samples["subcategory"].astype(str)
    elif args.strata == "category-year":
        strata_key = (
            samples["subcategory"].astype(str)
            + "|" + samples["occurrence"].dt.year.astype(str)
        )
    else:  # category-era: pre/post 2023 split
        era = np.where(samples["occurrence"] < pd.Timestamp("2023-01-01"), "e1", "e2")
        strata_key = samples["subcategory"].astype(str) + "|" + era
    strata_arr = strata_key.to_numpy()
    group_index = [np.where(strata_arr == c)[0] for c in pd.unique(strata_arr)]
    rng = np.random.default_rng(args.seed)
    null_max = np.empty(args.draws, dtype=float)
    null_cluster = np.empty(args.draws, dtype=float)
    for d in range(args.draws):
        perm = y.copy()
        for idx in group_index:
            perm[idx] = rng.permutation(y[idx])
        # one permuted curve feeds both statistics; the RNG stream is unchanged,
        # so null_max remains byte-identical to earlier runs of this stage
        perm_curve = _curve(samples, perm, offsets)
        null_max[d] = np.nanmax(perm_curve)
        null_cluster[d] = _cluster_stat(perm_curve)

    q = np.array([(1.0 + np.sum(null_max >= stat)) / (args.draws + 1.0) for stat in observed])
    sig = q <= 0.05

    # leakage-form (cluster-level) exact test: the two-offset rule as a statistic
    cluster_observed = _cluster_stat(observed)
    cluster_q = float(
        (1.0 + np.sum(null_cluster >= cluster_observed)) / (args.draws + 1.0)
    )

    # tau_hat: earliest offset starting a run of >= min_cluster significant offsets
    tau_hat = None
    for i in range(len(offsets)):
        if np.all(sig[i : i + args.min_cluster]) and i + args.min_cluster <= len(offsets):
            tau_hat = offsets[i]
            break

    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve_df = pd.DataFrame(
        {"offset_minutes": offsets, "information_stat": observed, "q_value": q, "is_significant": sig}
    )
    curve_df.to_csv(args.output_dir / "surprise_information_curve.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "n_events": n,
                # count categories actually present in the joined analysis sample
                # (a subcategory-only merge overcounts: it picks up panel categories
                # with a calendar surprise on some date outside the panel window)
                "n_subcategories": int(samples["subcategory"].nunique()),
                "tau_hat": "none" if tau_hat is None else tau_hat,
                "has_threshold": tau_hat is not None,
                "min_q_value": float(np.nanmin(q)),
                "observed_max_stat": float(np.nanmax(observed)),
                "null_max_stat_p95": float(np.nanquantile(null_max, 0.95)),
                "cluster_stat_observed": cluster_observed,
                "cluster_q_value": cluster_q,
                "null_cluster_stat_p95": float(np.nanquantile(null_cluster, 0.95)),
                "strata": args.strata,
                "n_draws": args.draws,
            }
        ]
    )
    summary.to_csv(args.output_dir / "surprise_probe_summary.csv", index=False)
    # Persist the permutation null of maxima so the Monte Carlo test can be plotted
    # directly (histogram of the B null maxima vs the observed maximum).
    pd.DataFrame({"null_max_stat": null_max}).to_csv(
        args.output_dir / "surprise_null_maxima.csv", index=False
    )
    # Same for the cluster-level (leakage-form) null, for the two-level figure.
    pd.DataFrame({"null_cluster_stat": null_cluster}).to_csv(
        args.output_dir / "surprise_null_cluster.csv", index=False
    )
    print(summary.to_string(index=False))
    print(
        f"\ntwo-level inference: omnibus min q = {float(np.nanmin(q)):.4f} | "
        f"leakage-form cluster stat = {cluster_observed:.4f}, "
        f"cluster q = {cluster_q:.4f} (null p95 {float(np.nanquantile(null_cluster, 0.95)):.4f})"
    )
    print("\ncurve (offset, stat, q, sig):")
    print(curve_df.to_string(index=False))


if __name__ == "__main__":
    main()
