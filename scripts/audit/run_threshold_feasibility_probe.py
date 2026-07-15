"""Run the Paper 2 threshold feasibility probe.

The probe uses raw prices, not full-window z-scores. For each candidate
pre-event offset, it computes:

- I_dir(t): abs corr(pre-event signed move, signed post-event move)
- I_abs(t): corr(pre-event realized volatility, absolute post-event move)

The null is a curve-level max-stat permutation: each permutation shuffles the
target within subcategory, recomputes the whole offset curve, and records the
maximum statistic across offsets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_PANEL = Path("results/NASDAQ-F15-L180/processed_data/subcategory_zscore_panel.csv")
DEFAULT_WINDOWS = Path("results/NASDAQ-F15-L180/metadata/event_windows.csv")
DEFAULT_OUTPUT = Path("papers/paper2_leakage_audit/artifacts/threshold_probe")
DEFAULT_FIGURES = Path("papers/paper2_leakage_audit/figures")
HIGH_SUPPORT_MIN_N = 50


@dataclass(frozen=True)
class TargetConfig:
    name: str
    feature_col: str
    target_col: str
    use_abs_corr: bool
    interpretation: str


TARGETS = (
    TargetConfig(
        name="Y_dir",
        feature_col="signed_pre_move",
        target_col="y_dir",
        use_abs_corr=True,
        interpretation="directional information; prior leak-free audits predict tau_hat=none",
    ),
    TargetConfig(
        name="Y_abs",
        feature_col="pre_realized_vol",
        target_col="y_abs",
        use_abs_corr=False,
        interpretation="anticipatory volatility/risk timing, not directional leakage",
    ),
)


def _safe_corr(x: np.ndarray, y: np.ndarray, *, use_abs: bool) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    x = x[mask]
    y = y[mask]
    if np.std(x) <= 0 or np.std(y) <= 0:
        return np.nan
    corr = float(np.corrcoef(x, y)[0, 1])
    if use_abs:
        corr = abs(corr)
    return corr


def _load_event_matrix(panel_path: Path, windows_path: Path) -> tuple[pd.DataFrame, list[int]]:
    panel = pd.read_csv(
        panel_path,
        usecols=["subcategory", "datetime_occurrence", "time_to_event", "price"],
    )
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"])
    windows = pd.read_csv(windows_path, usecols=["subcategory", "end"])
    end_by_subcategory = windows.set_index("subcategory")["end"].to_dict()

    offsets = [offset for offset in range(-175, 0, 5)]
    required_offsets = sorted(set(offsets + [-180, 0] + [int(v) for v in end_by_subcategory.values()]))
    panel = panel[panel["time_to_event"].isin(required_offsets)].copy()

    wide = panel.pivot_table(
        index=["subcategory", "datetime_occurrence"],
        columns="time_to_event",
        values="price",
        aggfunc="first",
    )
    wide.columns = [int(col) for col in wide.columns]
    wide = wide.reset_index()

    rows: list[dict[str, object]] = []
    for _, row in wide.iterrows():
        subcategory = row["subcategory"]
        end_offset = int(end_by_subcategory.get(subcategory, 0))
        needed = [-180, 0, end_offset]
        if any(offset not in wide.columns or pd.isna(row.get(offset)) for offset in needed):
            continue
        p_anchor = float(row[0])
        p_end = float(row[end_offset])
        p_base = float(row[-180])
        if p_anchor <= 0 or p_end <= 0 or p_base <= 0:
            continue
        y_return = float(np.log(p_end / p_anchor))
        y_dir = 1.0 if y_return > 0 else -1.0 if y_return < 0 else 0.0
        event: dict[str, object] = {
            "subcategory": subcategory,
            "datetime_occurrence": row["datetime_occurrence"],
            "y_return": y_return,
            "y_dir": y_dir,
            "y_abs": abs(y_return),
        }
        prices = {-180: p_base}
        for offset in offsets:
            price = row.get(offset)
            if pd.isna(price) or float(price) <= 0:
                event[f"signed_pre_move_{offset}"] = np.nan
                event[f"pre_realized_vol_{offset}"] = np.nan
                continue
            price = float(price)
            prices[offset] = price
            event[f"signed_pre_move_{offset}"] = float(np.log(price / p_base))
        previous = p_base
        increments: list[float] = []
        path_complete = True
        for offset in offsets:
            price = prices.get(offset)
            if price is None or not path_complete:
                event[f"pre_realized_vol_{offset}"] = np.nan
                path_complete = False
                continue
            increments.append(float(np.log(price / previous)))
            previous = price
            event[f"pre_realized_vol_{offset}"] = float(np.sqrt(np.sum(np.square(increments))))
        rows.append(event)

    events = pd.DataFrame(rows)
    return events, offsets


def _stat_curve(
    frame: pd.DataFrame,
    offsets: list[int],
    config: TargetConfig,
    target: np.ndarray | None = None,
) -> np.ndarray:
    y = frame[config.target_col].to_numpy(dtype=float) if target is None else target
    stats = []
    for offset in offsets:
        x = frame[f"{config.feature_col}_{offset}"].to_numpy(dtype=float)
        stats.append(_safe_corr(x, y, use_abs=config.use_abs_corr))
    return np.asarray(stats, dtype=float)


def _permute_within_subcategory(frame: pd.DataFrame, target_col: str, rng: np.random.Generator) -> np.ndarray:
    target = frame[target_col].to_numpy(dtype=float).copy()
    for indices in frame.groupby("subcategory", sort=False).indices.values():
        if len(indices) > 1:
            target[list(indices)] = rng.permutation(target[list(indices)])
    return target


def _max_stat_null(
    frame: pd.DataFrame,
    offsets: list[int],
    config: TargetConfig,
    permutations: int,
    rng: np.random.Generator,
    *,
    within_subcategory: bool,
) -> tuple[np.ndarray, np.ndarray]:
    curves = np.empty((permutations, len(offsets)), dtype=float)
    max_stats = np.empty(permutations, dtype=float)
    base_target = frame[config.target_col].to_numpy(dtype=float)
    for i in range(permutations):
        if within_subcategory:
            target = _permute_within_subcategory(frame, config.target_col, rng)
        else:
            target = rng.permutation(base_target)
        curve = _stat_curve(frame, offsets, config, target=target)
        curves[i] = curve
        max_stats[i] = np.nanmax(curve)
    return curves, max_stats


def _threshold_from_q(offsets: list[int], q_values: np.ndarray, alpha: float, min_cluster_width: int) -> tuple[float | None, int, list[int]]:
    significant = np.isfinite(q_values) & (q_values <= alpha)
    clusters: list[list[int]] = []
    current: list[int] = []
    for idx, is_sig in enumerate(significant):
        if is_sig:
            current.append(idx)
        elif current:
            clusters.append(current)
            current = []
    if current:
        clusters.append(current)

    eligible = [cluster for cluster in clusters if len(cluster) >= min_cluster_width]
    if not eligible:
        return None, 0, []
    first = eligible[0]
    return float(offsets[first[0]]), len(first), [offsets[i] for i in first]


def _cluster_ids(q_values: np.ndarray, alpha: float, min_cluster_width: int) -> list[int | None]:
    significant = np.isfinite(q_values) & (q_values <= alpha)
    cluster_ids: list[int | None] = [None] * len(q_values)
    current: list[int] = []
    next_id = 1
    for idx, is_sig in enumerate(significant):
        if is_sig:
            current.append(idx)
            continue
        if len(current) >= min_cluster_width:
            for member in current:
                cluster_ids[member] = next_id
            next_id += 1
        current = []
    if len(current) >= min_cluster_width:
        for member in current:
            cluster_ids[member] = next_id
    return cluster_ids


def _run_scope(
    frame: pd.DataFrame,
    offsets: list[int],
    scope: str,
    permutations: int,
    seed: int,
    alpha: float,
    min_cluster_width: int,
    *,
    within_subcategory: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    curve_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    placebo_rows: list[dict[str, object]] = []

    for config in TARGETS:
        observed = _stat_curve(frame, offsets, config)
        null_curves, max_stats = _max_stat_null(
            frame,
            offsets,
            config,
            permutations,
            rng,
            within_subcategory=within_subcategory,
        )
        q_values = np.array(
            [
                (1.0 + np.sum(max_stats >= stat)) / (permutations + 1.0)
                if np.isfinite(stat)
                else np.nan
                for stat in observed
            ]
        )
        tau_hat, cluster_width, cluster_offsets = _threshold_from_q(
            offsets,
            q_values,
            alpha,
            min_cluster_width,
        )
        cluster_ids = _cluster_ids(q_values, alpha, min_cluster_width)
        for offset, stat, q_value, cluster_id in zip(
            offsets,
            observed,
            q_values,
            cluster_ids,
            strict=True,
        ):
            curve_rows.append(
                {
                    "scope": scope,
                    "target_family": config.name,
                    "offset_minutes": offset,
                    "information_stat": stat,
                    "q_value_max_stat": q_value,
                    "cluster_id": cluster_id,
                    "is_significant": bool(np.isfinite(q_value) and q_value <= alpha),
                    "n_events": int(len(frame)),
                    "interpretation": config.interpretation,
                }
            )
        summary_rows.append(
            {
                "scope": scope,
                "target_family": config.name,
                "tau_hat": "none" if tau_hat is None else tau_hat,
                "has_threshold": tau_hat is not None,
                "cluster_width": cluster_width,
                "cluster_offsets": ",".join(str(v) for v in cluster_offsets),
                "min_q_value": float(np.nanmin(q_values)),
                "max_observed_stat": float(np.nanmax(observed)),
                "null_max_stat_p95": float(np.nanquantile(max_stats, 0.95)),
                "n_events": int(len(frame)),
                "n_permutations": permutations,
                "null_design": "within_subcategory_max_stat"
                if within_subcategory
                else "scope_max_stat",
                "interpretation": config.interpretation,
            }
        )
        for perm_id, (curve, max_stat) in enumerate(zip(null_curves, max_stats, strict=True)):
            for offset, stat in zip(offsets, curve, strict=True):
                placebo_rows.append(
                    {
                        "scope": scope,
                        "target_family": config.name,
                        "permutation": perm_id,
                        "offset_minutes": offset,
                        "information_stat": stat,
                        "max_stat": max_stat,
                    }
                )

    return pd.DataFrame(curve_rows), pd.DataFrame(summary_rows), pd.DataFrame(placebo_rows)


def _plot_curves(curves: pd.DataFrame, placebos: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for (scope, target), observed in curves.groupby(["scope", "target_family"], sort=False):
        null = placebos[(placebos["scope"].eq(scope)) & (placebos["target_family"].eq(target))]
        bands = (
            null.groupby("offset_minutes")["information_stat"]
            .quantile([0.05, 0.5, 0.95])
            .unstack()
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.fill_between(
            bands["offset_minutes"].to_numpy(dtype=float),
            bands[0.05].to_numpy(dtype=float),
            bands[0.95].to_numpy(dtype=float),
            color="#b8c7dd",
            alpha=0.45,
            label="permutation 5-95%",
        )
        ax.plot(
            bands["offset_minutes"],
            bands[0.5],
            color="#6f7f95",
            linewidth=1.2,
            label="permutation median",
        )
        ax.plot(
            observed["offset_minutes"],
            observed["information_stat"],
            color="#0f5b78",
            linewidth=2.0,
            marker="o",
            markersize=3,
            label="observed",
        )
        sig = observed[observed["is_significant"]]
        if not sig.empty:
            ax.scatter(
                sig["offset_minutes"],
                sig["information_stat"],
                color="#b42318",
                s=35,
                zorder=5,
                label="max-stat significant",
            )
        ax.axvline(0, color="#222222", linewidth=1.0, linestyle="--")
        ax.set_title(f"{scope} - {target}")
        ax.set_xlabel("Minutes before release")
        ax.set_ylabel("Information statistic")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        safe_scope = scope.replace("/", "_")
        fig.savefig(figures_dir / f"threshold_probe_{safe_scope}_{target}.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--event-windows", type=Path, default=DEFAULT_WINDOWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-cluster-width", type=int, default=2)
    args = parser.parse_args()

    events, offsets = _load_event_matrix(args.panel, args.event_windows)
    if events.empty:
        raise SystemExit("No usable events found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    high_support = (
        events.groupby("subcategory")["datetime_occurrence"]
        .nunique()
        .loc[lambda s: s.ge(HIGH_SUPPORT_MIN_N)]
        .sort_values(ascending=False)
    )

    all_curves: list[pd.DataFrame] = []
    all_summaries: list[pd.DataFrame] = []
    all_placebos: list[pd.DataFrame] = []

    curve, summary, placebo = _run_scope(
        events,
        offsets,
        "aggregate",
        args.permutations,
        args.seed,
        args.alpha,
        args.min_cluster_width,
        within_subcategory=True,
    )
    all_curves.append(curve)
    all_summaries.append(summary)
    all_placebos.append(placebo)

    for idx, subcategory in enumerate(high_support.index, start=1):
        frame = events[events["subcategory"].eq(subcategory)].reset_index(drop=True)
        curve, summary, placebo = _run_scope(
            frame,
            offsets,
            f"subcategory/{subcategory}",
            args.permutations,
            args.seed + idx,
            args.alpha,
            args.min_cluster_width,
            within_subcategory=False,
        )
        all_curves.append(curve)
        all_summaries.append(summary)
        all_placebos.append(placebo)

    curves = pd.concat(all_curves, ignore_index=True)
    summaries = pd.concat(all_summaries, ignore_index=True)
    placebos = pd.concat(all_placebos, ignore_index=True)

    events[["subcategory", "datetime_occurrence", "y_return", "y_dir", "y_abs"]].to_csv(
        args.output_dir / "threshold_probe_events.csv",
        index=False,
    )
    high_support.rename("n_events").reset_index().to_csv(
        args.output_dir / "threshold_probe_high_support_categories.csv",
        index=False,
    )
    curves.to_csv(args.output_dir / "threshold_probe_information_curve.csv", index=False)
    summaries.to_csv(args.output_dir / "threshold_probe_summary.csv", index=False)
    placebos.to_csv(args.output_dir / "threshold_probe_placebo_curves.csv", index=False)
    _plot_curves(curves, placebos, args.figures_dir)

    print("events", len(events))
    print("offsets", offsets[0], offsets[-1], len(offsets))
    print("high_support_categories")
    print(high_support.to_string())
    print("summary")
    print(summaries.to_string(index=False))


if __name__ == "__main__":
    main()
