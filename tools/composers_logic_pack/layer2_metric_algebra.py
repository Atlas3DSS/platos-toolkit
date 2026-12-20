#!/usr/bin/env python3
"""Generate additive meters and Euclidean rhythms in layer 2.

Use Bjorklund's pulse distribution algorithm (1975) and additive groups
to vary syncopation while preserving the length of a bar.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


# 12 meters: (num, den) -> canonical additive sub-beat grouping (in 1/8 or
# 1/4 units)
ADDITIVE_METERS: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {
    "2/4": (2, 4, (2, 2)),
    "3/4": (3, 4, (2, 2, 2)),
    "4/4": (4, 4, (2, 2, 2, 2)),
    "6/8": (6, 8, (3, 3)),
    "5/8": (5, 8, (3, 2)),  # Delphic Paeonic / Ethiopian Anchihoye
    "7/8": (7, 8, (3, 2, 2)),  # Rupak / Armenian / Turkic / Nahuatl
    "9/8": (9, 8, (2, 2, 2, 3)),  # Aksak / Semachi / Sumerian / Cantiga
    "10/8": (10, 8, (3, 2, 2, 3)),  # Andalusian Sama'i Thaqil
    "5/4": (5, 4, (3, 2, 3, 2)),  # Kalevala / Steppe (in 8ths = 10)
    "7/4": (7, 4, (4, 4, 3, 3)),  # Egyptian / Bylina (in 8ths = 14)
    "11/8": (11, 8, (3, 3, 3, 2)),  # Balkan / Asymmetric rupture
    "13/8": (13, 8, (3, 3, 3, 2, 2)),
}


def bjorklund_euclidean(pulses: int, steps: int) -> List[int]:
    """Distribute pulses across steps with Bjorklund's algorithm (1975)."""
    if steps <= 0:
        raise ValueError("steps must be > 0")
    pulses = max(0, min(pulses, steps))
    if pulses == 0:
        return [0] * steps
    if pulses == steps:
        return [1] * steps

    pattern: List[List[int]] = [[1] for _ in range(pulses)]
    remainder: List[List[int]] = [[0] for _ in range(steps - pulses)]
    while len(remainder) > 1:
        k = min(len(pattern), len(remainder))
        new_pat = [pattern[i] + remainder[i] for i in range(k)]
        if len(pattern) > k:
            remainder = pattern[k:]
        else:
            remainder = remainder[k:]
        pattern = new_pat
    flat: List[int] = []
    for grp in pattern + remainder:
        flat.extend(grp)
    return flat


def synthesize_metric_bar_durations(
    meter_key: str,
    symmetry_violation_dial: float = 0.0,
    unit_den: int = 32,
) -> Tuple[List[int], List[float]]:
    """Return bar durations and accents for the chosen asymmetry.

    Durations sum to unit_den * num / den. Raising the asymmetry setting
    from zero to one shifts weight from strong beats to off-beat
    accents.
    """
    num, den, groups = ADDITIVE_METERS[meter_key]
    total_units = int(round(unit_den * num / den))
    assert abs(total_units - (unit_den * num / den)) < 1e-9

    # Work on an 8th-note grid (n_eighths = total_units // 4)
    step_unit = unit_den // 8  # = 4 thirty-seconds per 8th note
    n_slots = total_units // step_unit
    assert sum(groups) == n_slots, (
        f"{meter_key}: groups {groups} sum != {n_slots}"
    )

    dial = float(np.clip(symmetry_violation_dial, 0.0, 1.0))

    # Build base on-beat mask from canonical additive groups
    base_mask = [0] * n_slots
    pos = 0
    for g in groups:
        base_mask[pos] = 1
        pos += g

    # Build maximally syncopated / off-beat pulse mask via rotated Bjorklund
    # + weak-beat shifts
    k_pulses = max(
        2,
        min(
            n_slots - 1, len(groups) + int(round(dial * max(1, n_slots // 4)))
        ),
    )
    euc = bjorklund_euclidean(k_pulses, n_slots)
    rot = int(round(dial * max(1, n_slots - 1)))
    sync_mask = euc[-rot:] + euc[:-rot] if rot > 0 else euc

    # Interpolate accent profile between symmetric base_mask and
    # syncopated/rotated mask
    # plus weak-beat boost proportional to dial
    accents = []
    for i in range(n_slots):
        is_strong = base_mask[i]
        weak_boost = (1.0 - is_strong) * (0.25 + 0.75 * sync_mask[i])
        val = (1.0 - dial) * (0.9 * is_strong + 0.1) + dial * (
            0.2 * is_strong + 0.8 * weak_boost + 0.15 * ((i % 2) == 1)
        )
        accents.append(float(val))

    # Convert active onsets into exact bar-conserving durations in 1/32 units
    # Ensure at least one onset at slot 0 when dial < 0.65, else allow
    # pickup/rest syncopation
    onsets = [
        i
        for i in range(n_slots)
        if (base_mask[i] and dial < 0.5) or (sync_mask[i] and dial >= 0.5)
    ]
    if not onsets:
        onsets = [0]
    if onsets[0] != 0:
        onsets = [0] + onsets

    durs: List[int] = []
    for idx_o, start in enumerate(onsets):
        end = onsets[idx_o + 1] if idx_o + 1 < len(onsets) else n_slots
        durs.append((end - start) * step_unit)

    assert sum(durs) == total_units, (
        f"Bar conservation violated: {sum(durs)} != {total_units}"
    )
    return durs, accents


def rhythm_asymmetry_syncopation_score(
    meter_key: str, symmetry_violation_dial: float
) -> float:
    """Score rhythmic asymmetry and syncopation.

    Combine the weak-beat accent ratio, inter-onset interval entropy and
    a bonus for asymmetric or odd meters.
    """
    num, den, groups = ADDITIVE_METERS[meter_key]
    durs, accents = synthesize_metric_bar_durations(
        meter_key, symmetry_violation_dial
    )
    base_strong = set()
    pos = 0
    for g in groups:
        base_strong.add(pos)
        pos += g
    weak_mass = sum(a for i, a in enumerate(accents) if i not in base_strong)
    tot_mass = sum(accents) + 1e-12
    weak_ratio = weak_mass / tot_mass

    # IOI entropy
    p = np.asarray(durs, dtype=np.float64)
    p = p / (p.sum() + 1e-12)
    ent = float(-np.sum(p * np.log2(p + 1e-12))) / max(
        math.log2(max(len(durs), 2)), 1e-9
    )
    odd_bonus = 0.25 if (len(set(groups)) > 1 or (num % 2 == 1)) else 0.0
    return round(float(weak_ratio + 0.35 * ent + odd_bonus), 5)
