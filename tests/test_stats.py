"""Intervals and tests on success counts, against published or independently computed values."""

import math

import pytest

from sepa_eval.stats import fisher_p_value, gap_interval, runs_needed, wilson_interval


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # vla-evaluation-harness, docs/reproductions/lerobot.md: Wilson intervals of 500-episode runs
        ((427, 500), (0.820, 0.882)),
        ((416, 500), (0.797, 0.862)),
        ((150, 500), (0.261, 0.342)),
    ],
)
def test_wilson_interval_matches_published_values(counts, expected):
    assert wilson_interval(*counts) == pytest.approx(expected, abs=5e-4)


def test_wilson_interval_at_the_ends():
    assert wilson_interval(0, 20)[0] == 0.0 and wilson_interval(20, 20)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError, match="between 0 and runs"):
        wilson_interval(3, 2)


def test_gap_interval_matches_newcombes_example():
    # Newcombe (1998), Statistics in Medicine 17:873-890, Table II, method 10: 56/70 against 48/80
    assert gap_interval((56, 70), (48, 80)) == pytest.approx((0.0524, 0.3339), abs=5e-5)
    low, high = gap_interval((48, 80), (56, 70))
    assert (-high, -low) == pytest.approx((0.0524, 0.3339), abs=5e-5)


def test_fisher_p_value_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for a, b in [((18, 20), (8, 20)), ((10, 20), (10, 20)), ((0, 20), (5, 50)), ((50, 50), (31, 50))]:
        table = [[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]]
        tails = [stats.fisher_exact(table, alternative=side)[1] for side in ("less", "greater")]
        assert fisher_p_value(a, b) == pytest.approx(min(1.0, 2 * min(tails)))


@pytest.mark.parametrize("runs", [20, 50])
@pytest.mark.parametrize("alpha", [0.025, 0.0005])
def test_fisher_error_rate_is_guaranteed(runs, alpha):
    """Exact, not simulated: the chance of p <= alpha when both models have the same rate."""
    different = [
        (a, b) for a in range(runs + 1) for b in range(runs + 1) if fisher_p_value((a, runs), (b, runs)) <= alpha
    ]
    for rate in (0.05, 0.2, 0.5):
        pmf = [math.comb(runs, k) * rate**k * (1 - rate) ** (runs - k) for k in range(runs + 1)]
        assert sum(pmf[a] * pmf[b] for a, b in different) <= alpha


def test_runs_needed():
    assert runs_needed(0.5, 0.5) is None
    assert runs_needed(0.9, 0.5) < runs_needed(0.9, 0.7)
    assert runs_needed(0.9, 0.5) < runs_needed(0.9, 0.5, alpha=0.001)
