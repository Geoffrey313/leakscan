"""Run a time-of-day matched placebo for the Paper 2 Y_abs threshold.

This script requires continuous minute-level price data. It is intentionally
separate from ``run_threshold_feasibility_probe.py`` because this placebo tests a
different null: generic volatility persistence around non-event timestamps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_PANEL = Path("results/NASDAQ-F15-L180/processed_data/subcategory_zscore_panel.csv")
DEFAULT_WINDOWS = Path("results/NASDAQ-F15-L180/metadata/event_windows.csv")
DEFAULT_OUTPUT = Path("papers/paper2_leakage_audit/artifacts/threshold_timeofday_placebo")


def _load_prices(path: Path, price_column: str) -> pd.DataFrame:
    prices = pd.read_csv(path)
    datetime_col = "Datetime" if "Datetime" in prices.columns else "datetime"
    if datetime_col not in prices.columns:
        raise ValueError("Price data must contain 'Datetime' or 'datetime'")
    if price_column not in prices.columns:
        raise ValueError(f"Price data missing requested price column: {price_column}")
    out = prices[[datetime_col, price_column]].rename(
        columns={datetime_col: "datetime", price_column: "price"}
    )
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out = out.dropna(subset=["datetime", "price"]).drop_duplicates("datetime", keep="last")
    out = out[out["price"].gt(0)].sort_values("datetime").reset_index(drop=True)
    if out.empty:
        raise ValueError("No usable prices")
    return out


def _event_frame(panel_path: Path, windows_path: Path) -> pd.DataFrame:
    panel = pd.read_csv(panel_path, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    panel = panel.dropna().drop_duplicates()
    windows = pd.read_csv(windows_path, usecols=["subcategory", "end"])
    return panel.merge(windows, on="subcategory", how="inner")


def _price_at(price_map: dict[pd.Timestamp, float], timestamp: pd.Timestamp) -> float | None:
    value = price_map.get(timestamp)
    if value is None or not np.isfinite(value) or value <= 0:
        return None
    return float(value)


def _build_curve_events(
    timestamps: pd.DataFrame,
    price_map: dict[pd.Timestamp, float],
    offsets: list[int],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in timestamps.itertuples(index=False):
        dt = pd.Timestamp(row.datetime_occurrence)
        end = int(row.end)
        p0 = _price_at(price_map, dt)
        p_end = _price_at(price_map, dt + pd.Timedelta(minutes=end))
        p_base = _price_at(price_map, dt + pd.Timedelta(minutes=-180))
        if p0 is None or p_end is None or p_base is None:
            continue
        event: dict[str, object] = {
            "subcategory": row.subcategory,
            "datetime_occurrence": dt,
            "y_abs": abs(float(np.log(p_end / p0))),
        }
        previous = p_base
        increments: list[float] = []
        path_complete = True
        for offset in offsets:
            price = _price_at(price_map, dt + pd.Timedelta(minutes=offset))
            if price is None or not path_complete:
                event[f"pre_realized_vol_{offset}"] = np.nan
                path_complete = False
                continue
            increments.append(float(np.log(price / previous)))
            previous = price
            event[f"pre_realized_vol_{offset}"] = float(np.sqrt(np.sum(np.square(increments))))
        rows.append(event)
    return pd.DataFrame(rows)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    x = x[mask]
    y = y[mask]
    if np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _curve(events: pd.DataFrame, offsets: list[int]) -> np.ndarray:
    y = events["y_abs"].to_numpy(dtype=float)
    return np.asarray(
        [
            _safe_corr(events[f"pre_realized_vol_{offset}"].to_numpy(dtype=float), y)
            for offset in offsets
        ],
        dtype=float,
    )


_MINUTE_NS = 60_000_000_000


def _in_index(times_ns: np.ndarray, price_ts_sorted: np.ndarray) -> np.ndarray:
    """Vectorized membership: True where a timestamp exists in the sorted index."""
    if price_ts_sorted.size == 0:
        return np.zeros(times_ns.shape, dtype=bool)
    idx = np.clip(np.searchsorted(price_ts_sorted, times_ns), 0, price_ts_sorted.size - 1)
    return price_ts_sorted[idx] == times_ns


def _valid_candidate_times(
    price_ts_sorted: np.ndarray,
    clock_seconds: np.ndarray,
    weekday: np.ndarray,
    event_ts_sorted: np.ndarray,
    event_dt: pd.Timestamp,
    end_offset: int,
    offsets: list[int],
    blackout_minutes: int,
    *,
    match_weekday: bool,
) -> np.ndarray:
    # same clock-time (and optionally weekday) mask, fully vectorized
    seconds_of_day = event_dt.hour * 3600 + event_dt.minute * 60 + event_dt.second
    mask = clock_seconds == seconds_of_day
    if match_weekday:
        mask = mask & (weekday == event_dt.weekday())
    candidates = price_ts_sorted[mask]
    if candidates.size == 0:
        return candidates

    # blackout: nearest real event must be farther than the blackout window
    blackout_ns = blackout_minutes * _MINUTE_NS
    pos = np.searchsorted(event_ts_sorted, candidates)
    left = np.clip(pos - 1, 0, event_ts_sorted.size - 1)
    right = np.clip(pos, 0, event_ts_sorted.size - 1)
    nearest = np.minimum(
        np.abs(candidates - event_ts_sorted[left]),
        np.abs(candidates - event_ts_sorted[right]),
    )
    keep = nearest > blackout_ns

    # every required offset price must exist for the candidate
    for offset in [-180, 0, end_offset] + offsets:
        keep &= _in_index(candidates + offset * _MINUTE_NS, price_ts_sorted)
    return candidates[keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-data", type=Path, required=True)
    parser.add_argument("--price-column", default="Close")
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--event-windows", type=Path, default=DEFAULT_WINDOWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--blackout-minutes", type=int, default=360)
    parser.add_argument("--no-weekday-match", action="store_true")
    args = parser.parse_args()

    offsets = list(range(-175, 0, 5))
    prices = _load_prices(args.price_data, args.price_column)
    price_map = dict(zip(prices["datetime"], prices["price"], strict=True))
    events = _event_frame(args.panel, args.event_windows)
    observed_events = _build_curve_events(events, price_map, offsets)
    observed_curve = _curve(observed_events, offsets)

    # Precompute sorted int64 arrays once for the vectorized candidate search.
    price_dt = prices["datetime"].to_numpy(dtype="datetime64[ns]")
    price_ts_sorted = price_dt.astype("int64")  # prices already sorted
    clock_seconds = (
        prices["datetime"].dt.hour * 3600
        + prices["datetime"].dt.minute * 60
        + prices["datetime"].dt.second
    ).to_numpy(dtype="int64")
    weekday = prices["datetime"].dt.weekday.to_numpy(dtype="int64")
    event_ts_sorted = np.sort(
        events["datetime_occurrence"].to_numpy(dtype="datetime64[ns]").astype("int64")
    )

    rng = np.random.default_rng(args.seed)
    candidate_cache: dict[tuple[pd.Timestamp, int], np.ndarray] = {}
    placebo_rows: list[dict[str, object]] = []
    skipped = 0
    for draw in range(args.draws):
        sampled = events.copy()
        fake_times: list[pd.Timestamp | None] = []
        for event in sampled.itertuples(index=False):
            key = (pd.Timestamp(event.datetime_occurrence), int(event.end))
            candidates = candidate_cache.get(key)
            if candidates is None:
                candidates = _valid_candidate_times(
                    price_ts_sorted,
                    clock_seconds,
                    weekday,
                    event_ts_sorted,
                    key[0],
                    key[1],
                    offsets,
                    args.blackout_minutes,
                    match_weekday=not args.no_weekday_match,
                )
                candidate_cache[key] = candidates
            fake_times.append(
                pd.Timestamp(rng.choice(candidates)) if candidates.size else None
            )
        sampled["datetime_occurrence"] = fake_times
        sampled = sampled.dropna(subset=["datetime_occurrence"])
        placebo_events = _build_curve_events(sampled, price_map, offsets)
        if len(placebo_events) < 3:
            skipped += 1
            continue
        curve = _curve(placebo_events, offsets)
        max_stat = float(np.nanmax(curve))
        for offset, stat in zip(offsets, curve, strict=True):
            placebo_rows.append(
                {
                    "draw": draw,
                    "offset_minutes": offset,
                    "information_stat": stat,
                    "max_stat": max_stat,
                    "n_events": len(placebo_events),
                }
            )

    placebo = pd.DataFrame(placebo_rows)
    if placebo.empty:
        raise SystemExit("No placebo draws could be built")
    max_stats = placebo.groupby("draw")["max_stat"].first().to_numpy(dtype=float)
    curve_rows = []
    for offset, stat in zip(offsets, observed_curve, strict=True):
        q = (1.0 + np.sum(max_stats >= stat)) / (len(max_stats) + 1.0)
        curve_rows.append(
            {
                "offset_minutes": offset,
                "observed_information_stat": stat,
                "q_value_timeofday_max_stat": q,
                "is_significant": bool(q <= 0.05),
                "n_observed_events": len(observed_events),
                "n_placebo_draws": len(max_stats),
            }
        )
    observed = pd.DataFrame(curve_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observed.to_csv(args.output_dir / "timeofday_placebo_observed_curve.csv", index=False)
    placebo.to_csv(args.output_dir / "timeofday_placebo_curves.csv", index=False)
    summary = pd.DataFrame(
        [
            {
                "n_observed_events": len(observed_events),
                "n_placebo_draws": len(max_stats),
                "skipped_draws": skipped,
                "observed_max_stat": float(np.nanmax(observed_curve)),
                "placebo_max_stat_p95": float(np.nanquantile(max_stats, 0.95)),
                "min_q_value": float(observed["q_value_timeofday_max_stat"].min()),
            }
        ]
    )
    summary.to_csv(args.output_dir / "timeofday_placebo_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
