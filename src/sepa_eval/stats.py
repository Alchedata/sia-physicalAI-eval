"""
stats.py — how far a success rate, or the gap between two of them, can be trusted.

A success rate measured on a few runs is an estimate: 10 successes in 20 runs fit any true rate
between about 30% and 70%.  Everything here works on success counts and needs only the standard library.

* :func:`wilson_interval` — the range a success rate can plausibly have (Wilson score interval)
* :func:`gap_interval` — the same for the difference between two rates (Newcombe's hybrid of two Wilson intervals)
* :func:`fisher_p_value` — how often two equal models would look at least this different (Fisher's exact test)
* :func:`runs_needed` — runs per model that usually settle a gap of a given size

Decisions use Fisher's test because its error rate is guaranteed at any number of runs.  The two intervals are
approximations: at 20 to 50 runs, the gap interval misses up to about 1.4 times as often as its nominal level.
"""

from __future__ import annotations

import math
from statistics import NormalDist


def wilson_interval(successes: int, runs: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided ``1 - alpha`` interval for a success rate."""
    if not 0 <= successes <= runs:
        raise ValueError(f"successes must be between 0 and runs, got {successes} of {runs}")
    if runs == 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(1 - alpha / 2)
    rate = successes / runs
    scale = 1 + z * z / runs
    centre = (rate + z * z / (2 * runs)) / scale
    half = z / scale * math.sqrt(rate * (1 - rate) / runs + z * z / (4 * runs * runs))
    # At 0% and 100% the formula gives exactly 0 and 1 up to rounding.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == runs else min(1.0, centre + half)
    return low, high


def gap_interval(a: tuple[int, int], b: tuple[int, int], alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided ``1 - alpha`` interval for ``rate(a) - rate(b)``; *a* and *b* are ``(successes, runs)``."""
    if not a[1] or not b[1]:
        return -1.0, 1.0
    rate_a, rate_b = a[0] / a[1], b[0] / b[1]
    (low_a, high_a), (low_b, high_b) = wilson_interval(*a, alpha), wilson_interval(*b, alpha)
    gap = rate_a - rate_b
    return gap - math.hypot(rate_a - low_a, high_b - rate_b), gap + math.hypot(high_a - rate_a, rate_b - low_b)


def fisher_p_value(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Two-sided p-value (twice the smaller tail) for "both models have the same success rate"."""
    (k_a, n_a), (k_b, n_b) = a, b
    total = k_a + k_b
    ways = [math.comb(n_a, k) * math.comb(n_b, total - k) for k in range(max(0, total - n_b), min(n_a, total) + 1)]
    at = k_a - max(0, total - n_b)
    return min(1.0, 2 * min(sum(ways[: at + 1]), sum(ways[at:])) / sum(ways))


def runs_needed(rate_a: float, rate_b: float, alpha: float = 0.05, power: float = 0.8) -> int | None:
    """Runs per model after which Fisher's test usually (*power*) tells the two rates apart; None if they are equal."""
    gap = abs(rate_a - rate_b)
    if gap == 0:
        return None
    normal = NormalDist()
    mean = (rate_a + rate_b) / 2
    spread = normal.inv_cdf(1 - alpha / 2) * math.sqrt(2 * mean * (1 - mean)) + normal.inv_cdf(power) * math.sqrt(
        rate_a * (1 - rate_a) + rate_b * (1 - rate_b)
    )
    runs = (spread / gap) ** 2
    return math.ceil(runs / 4 * (1 + math.sqrt(1 + 4 / (runs * gap))) ** 2)  # continuity correction (Fleiss)
