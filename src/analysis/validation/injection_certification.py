"""Shared machinery for the injection-recovery certification of the leakage probe.

Holds the pieces every positive control needs, so no stage has to restate them:
the absolute-correlation information curve, the within-subcategory permutation
that builds the null, the two-offset cluster rule that declares an onset, and
the planted-leakage footprint shapes. A footprint is a per-offset weight vector;
the level shape switches the leak on at the planted onset and holds it, the ramp
shape lets it build toward the release.

Inputs: the event sample assembled by the threshold surprise probe, namely the
matrix of pre-event signed moves S (events by offsets), the surprise target y,
the per-offset scale sigma_S, and the subcategory row groups.
Outputs: information curves, permutation q-values, and the declared onset for a
single (footprint, strength, seed) certification cell.

Serves the aggregate positive control reported in the paper's detection grid and
its strength-by-onset extension.
"""

from __future__ import annotations

import numpy as np


def absolute_correlation_curve(signed_moves: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Absolute Pearson correlation between each offset column and the target."""
    out = np.full(signed_moves.shape[1], np.nan)
    for j in range(signed_moves.shape[1]):
        column = signed_moves[:, j]
        usable = np.isfinite(column) & np.isfinite(target)
        if usable.sum() < 3:
            continue
        x, yy = column[usable], target[usable]
        if np.std(x) <= 0 or np.std(yy) <= 0:
            continue
        out[j] = abs(np.corrcoef(x, yy)[0, 1])
    return out


def within_group_permutation(
    target: np.ndarray,
    groups: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle the target inside each subcategory, preserving category composition."""
    permuted = target.copy()
    for rows in groups:
        permuted[rows] = rng.permutation(target[rows])
    return permuted


def first_cluster_onset(
    significant: np.ndarray,
    offsets: list[int],
    min_cluster: int = 2,
) -> int | None:
    """Earliest offset starting a run of `min_cluster` consecutive significant offsets."""
    for i in range(len(offsets)):
        if i + min_cluster <= len(offsets) and np.all(significant[i : i + min_cluster]):
            return offsets[i]
    return None


def level_footprint(offsets: list[int], onset: int) -> np.ndarray:
    """Leak switches on at the onset and holds its level to the release."""
    return np.array([1.0 if o >= onset else 0.0 for o in offsets])


def ramp_footprint(offsets: list[int], onset: int) -> np.ndarray:
    """Leak starts at the onset and builds linearly toward the release."""
    return np.array(
        [max(0.0, (o - onset) / (0.0 - onset)) if o >= onset else 0.0 for o in offsets]
    )


FOOTPRINT_SHAPES = {"level": level_footprint, "ramp": ramp_footprint}


def inject_leakage(
    signed_moves: np.ndarray,
    target: np.ndarray,
    offset_scale: np.ndarray,
    footprint: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Add `strength * target * offset_scale * footprint` to the pre-event moves."""
    added = np.zeros_like(signed_moves)
    active = footprint > 0
    if active.any():
        added[:, active] = (
            strength * target[:, None] * (offset_scale * footprint)[None, active]
        )
    return signed_moves + added


def certify_cell(
    signed_moves: np.ndarray,
    target: np.ndarray,
    offset_scale: np.ndarray,
    groups: list[np.ndarray],
    offsets: list[int],
    footprint: np.ndarray,
    strength: float,
    seed: int,
    draws: int,
    min_cluster: int = 2,
    alpha: float = 0.05,
    observed: np.ndarray | None = None,
) -> dict[str, object]:
    """Run one certification cell: inject, permute, and report whether the test fires.

    `observed` may be supplied when the caller has already computed the
    contaminated information curve, which does not depend on the seed.
    """
    contaminated = inject_leakage(
        signed_moves, target, offset_scale, footprint, strength
    )
    if observed is None:
        observed = absolute_correlation_curve(contaminated, target)
    rng = np.random.default_rng(seed)
    null_maxima = np.array(
        [
            np.nanmax(
                absolute_correlation_curve(
                    contaminated, within_group_permutation(target, groups, rng)
                )
            )
            for _ in range(draws)
        ]
    )
    q = np.array(
        [(1.0 + np.sum(null_maxima >= stat)) / (draws + 1.0) for stat in observed]
    )
    onset_hat = first_cluster_onset(q <= alpha, offsets, min_cluster)
    return {
        "detected": onset_hat is not None,
        "tau_hat": "none" if onset_hat is None else onset_hat,
        "min_q_value": float(np.nanmin(q)),
        "observed_max_stat": float(np.nanmax(observed)),
        "null_max_stat_p95": float(np.nanquantile(null_maxima, 0.95)),
    }
