# src/analysis/audit/run_descriptive_stats.py
"""
Role: paper 2 -- descriptive statistics for the variables that enter the test.

Publishes the distribution (N, mean, standard deviation, P25, median, P75, min, max) of
every variable the test uses, computed on the same joined analysis sample, so
the appendix descriptive table is generated from the code rather than typed by
hand.

Variables (one row each):
  Y_surprise   standardised surprise Y_i (the primary target), pooled over the
               analysis sample.
  S_terminal   pre-release signal S_i(-5) at the offset closest to release.
  S_grid       pre-release signal S_i(t) pooled over the whole evaluation grid
               T = {-175,...,-5} (one value per occurrence and offset).
  R_post       post-release move log(P(+15)/P(-1)), the 15-minute reaction used
               for sign alignment and the reliability bound.
  R_post_abs   its absolute value, the magnitude auxiliary target of Section 7.
  R_post_sign  its sign, the directional auxiliary target of Section 7.

The order-flow and liquidity channels of Section 7 draw on a separate
signed-volume feed that is not part of this price-only reproduction sample, so
they are outside this table.

Outputs -> papers/paper2_leakage_audit/artifacts/threshold_surprise_probe/descriptive_stats.csv
"""

from pathlib import Path
import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_PROBE = REPO_ROOT / "src/analysis/audit/run_threshold_surprise_probe.py"


def _load_probe():
    spec = importlib.util.spec_from_file_location("surprise_probe", _PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary(name: str, values: np.ndarray) -> dict[str, object]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return {
        "variable": name,
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)),
        "p25": float(np.percentile(v, 25)),
        "median": float(np.median(v)),
        "p75": float(np.percentile(v, 75)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-data", type=Path, required=True)
    ap.add_argument("--price-column", default="Close")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--base-offset", type=int, default=-180)
    ap.add_argument("--reaction-pre", type=int, default=-1)
    ap.add_argument("--reaction-post", type=int, default=15)
    ap.add_argument(
        "--output-dir", type=Path,
        default=Path("papers/paper2_leakage_audit/artifacts/threshold_surprise_probe"),
    )
    args = ap.parse_args()

    probe = _load_probe()
    offsets = list(range(args.base_offset + 5, 0, 5))
    surprises = probe._load_surprise(probe.DEFAULT_MACRO, probe.DEFAULT_MAPPING)
    price_map = probe._load_prices(args.price_data, args.price_column)

    panel = pd.read_csv(args.panel, usecols=["subcategory", "datetime_occurrence"])
    panel["datetime_occurrence"] = pd.to_datetime(panel["datetime_occurrence"], errors="coerce")
    occ = panel.dropna().drop_duplicates()

    samples = probe._build_samples(surprises, occ, price_map, offsets, args.base_offset)

    y = samples["surprise_z"].to_numpy(dtype=float)
    s_terminal = samples[f"S_{offsets[-1]}"].to_numpy(dtype=float)
    s_grid = np.concatenate([samples[f"S_{o}"].to_numpy(dtype=float) for o in offsets])

    # Post-release reaction, rebuilt from the same occurrences the samples use.
    occ_d = occ.copy()
    occ_d["date"] = occ_d["datetime_occurrence"].dt.normalize()
    merged = occ_d.merge(surprises, on=["date", "subcategory"], how="inner").drop_duplicates(
        ["date", "subcategory"]
    )
    reaction: list[float] = []
    for dt in merged["datetime_occurrence"]:
        dt = pd.Timestamp(dt)
        p_pre = price_map.get(dt + pd.Timedelta(minutes=args.reaction_pre))
        p_post = price_map.get(dt + pd.Timedelta(minutes=args.reaction_post))
        reaction.append(float(np.log(p_post / p_pre)) if p_pre and p_post else np.nan)

    reaction_arr = np.asarray(reaction, dtype=float)
    finite_react = reaction_arr[np.isfinite(reaction_arr)]
    rows = [
        _summary("Y_surprise", y),
        _summary("S_terminal", s_terminal),
        _summary("S_grid", s_grid),
        _summary("R_post", reaction_arr),
        _summary("R_post_abs", np.abs(reaction_arr)),
        _summary("R_post_sign", np.sign(finite_react)),
    ]
    out = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_dir / "descriptive_stats.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nsaved -> {args.output_dir / 'descriptive_stats.csv'}")


if __name__ == "__main__":
    main()
