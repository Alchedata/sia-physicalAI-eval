"""
Promotion gates for the SEPA-Eval candidate task pipeline.

Five gates in order:
  1. SolvabilityGate         — at least one model can solve the task
  2. ReproducibilityGate     — the failure recurs reliably
  3. RedundancyGate          — the task is not a near-duplicate of an existing one
  4. DiscriminativePowerGate — the task differentiates model quality
  5. HumanReviewGate         — async queue for human oversight (always PASS immediately)

Gates 1, 2 and 4 judge the same runs (see ``sepa_eval.promotion.trials``) and answer UNDECIDED when these are too few
to tell.  Gates 1 and 2 pass on the measured rate and reject only when the whole interval misses the threshold, so a
scene is not thrown out over a few unlucky runs.  Gate 4 carries the error guarantee: it passes only if a gap this
large would hardly ever appear between equally good models.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from typing import Any

from sepa_eval.promotion.human_review_queue import HumanReviewQueue
from sepa_eval.promotion.trials import SceneTrials
from sepa_eval.stats import fisher_p_value, gap_interval, runs_needed, wilson_interval

# ---------------------------------------------------------------------------
# Shared result types
# ---------------------------------------------------------------------------

class GateOutcome(Enum):
    PASS = "pass"
    FAIL = "fail"
    UNDECIDED = "undecided"  # more runs would settle it
    DEFER = "defer"
    ARCHIVE = "archive"
    DISCARD = "discard"


@dataclass
class GateResult:
    """Result produced by a single promotion gate."""

    gate_name: str
    outcome: GateOutcome
    evidence: dict = field(default_factory=dict)
    message: str = ""


#: 12/20 - 8/20 is 0.19999999999999996 in floating point, but it is a gap of 0.2.
_ROUNDING = 1e-9


def _rate_evidence(counts: dict[str, tuple[int, int]]) -> dict:
    """Success rate, 95% interval, and number of runs per model."""
    return {
        "model_sr": {m: k / n for m, (k, n) in counts.items()},
        "model_sr_ci95": {m: list(wilson_interval(k, n)) for m, (k, n) in counts.items()},
        "model_runs": {m: n for m, (_, n) in counts.items()},
    }


def _judge_threshold(counts: dict[str, tuple[int, int]], threshold: float, reject_alpha: float) -> GateOutcome:
    """Does any model reach *threshold*?  FAIL only if that is implausible for every model."""
    if max(k / n for k, n in counts.values()) >= threshold - _ROUNDING:
        return GateOutcome.PASS
    if max(wilson_interval(k, n, reject_alpha)[1] for k, n in counts.values()) < threshold:
        return GateOutcome.FAIL
    return GateOutcome.UNDECIDED


# ---------------------------------------------------------------------------
# Gate 1 — Solvability
# ---------------------------------------------------------------------------

class SolvabilityGate:
    """
    Pass if at least one model has a measured SR >= min_sr.
    Discard (hard reject) if every model's interval lies below min_sr; undecided in between.
    """

    def __init__(self, min_sr: float = 0.5) -> None:
        self.min_sr = min_sr

    def evaluate(self, candidate: Any, trials: SceneTrials, **kwargs: Any) -> GateResult:
        counts = trials.counts()
        evidence = _rate_evidence(counts)
        best_sr = evidence["best_sr"] = max(evidence["model_sr"].values())
        outcome = _judge_threshold(counts, self.min_sr, trials.reject_alpha)
        messages = {
            GateOutcome.PASS: f"Best SR {best_sr:.3f} >= threshold {self.min_sr}",
            GateOutcome.FAIL: f"No model reaches SR {self.min_sr}. Best SR was {best_sr:.3f}. Discarding candidate.",
            GateOutcome.UNDECIDED: f"Best SR {best_sr:.3f} is too close to {self.min_sr} to tell.",
        }
        return GateResult(
            gate_name="SolvabilityGate",
            outcome=GateOutcome.DISCARD if outcome is GateOutcome.FAIL else outcome,
            evidence=evidence,
            message=messages[outcome],
        )


# ---------------------------------------------------------------------------
# Gate 2 — Reproducibility
# ---------------------------------------------------------------------------

class ReproducibilityGate:
    """
    Pass if at least one model fails the task in >= min_failure_rate of its runs,
    confirming the failure is a reliable, reproducible signal and not noise.
    Fail if every model's failure rate is plausibly only below that; undecided in between.
    """

    def __init__(self, min_failure_rate: float = 0.6) -> None:
        self.min_failure_rate = min_failure_rate

    def evaluate(self, candidate: Any, trials: SceneTrials, **kwargs: Any) -> GateResult:
        failures = {m: (n - k, n) for m, (k, n) in trials.counts().items()}
        rates = {m: k / n for m, (k, n) in failures.items()}
        worst = max(rates.values())
        outcome = _judge_threshold(failures, self.min_failure_rate, trials.reject_alpha)
        messages = {
            GateOutcome.PASS: f"Max failure rate {worst:.3f} >= threshold {self.min_failure_rate}",
            GateOutcome.FAIL: f"Failure is not reliably reproducible: max failure rate {worst:.3f}.",
            GateOutcome.UNDECIDED: f"Max failure rate {worst:.3f} is too close to {self.min_failure_rate} to tell.",
        }
        return GateResult(
            gate_name="ReproducibilityGate",
            outcome=outcome,
            evidence={
                "model_failure_rate": rates,
                "model_failure_rate_ci95": {m: list(wilson_interval(k, n)) for m, (k, n) in failures.items()},
                "model_runs": {m: n for m, (_, n) in failures.items()},
                "max_failure_rate": worst,
            },
            message=messages[outcome],
        )


# ---------------------------------------------------------------------------
# Gate 3 — Redundancy
# ---------------------------------------------------------------------------

class RedundancyGate:
    """
    Pass if the candidate's instruction embedding has cosine similarity < threshold
    vs. every already-promoted task embedding.

    Archive (soft reject) if the candidate is too similar to an existing task.
    """

    def __init__(self, similarity_threshold: float = 0.85) -> None:
        self.similarity_threshold = similarity_threshold

    def evaluate(
        self,
        candidate: Any,
        promoted_embeddings: list[bytes],
        **kwargs: Any,
    ) -> GateResult:
        """
        Parameters
        ----------
        candidate:
            CandidateTask with a .embedding attribute (bytes, float32 vector).
        promoted_embeddings:
            List of float32 embedding bytes for all promoted tasks.
        """
        if not promoted_embeddings:
            return GateResult(
                gate_name="RedundancyGate",
                outcome=GateOutcome.PASS,
                evidence={"max_similarity": 0.0, "n_promoted": 0},
                message="No promoted tasks yet; no redundancy check needed.",
            )

        candidate_vec = _bytes_to_vec(candidate.embedding or b"")
        if candidate_vec is None:
            return GateResult(
                gate_name="RedundancyGate",
                outcome=GateOutcome.PASS,
                evidence={"max_similarity": None, "n_promoted": len(promoted_embeddings)},
                message="Candidate has no embedding; skipping redundancy check.",
            )

        max_sim = 0.0
        most_similar_idx = -1
        for idx, emb_bytes in enumerate(promoted_embeddings):
            promoted_vec = _bytes_to_vec(emb_bytes)
            if promoted_vec is None:
                continue
            sim = _cosine_similarity(candidate_vec, promoted_vec)
            if sim > max_sim:
                max_sim = sim
                most_similar_idx = idx

        if max_sim >= self.similarity_threshold:
            return GateResult(
                gate_name="RedundancyGate",
                outcome=GateOutcome.ARCHIVE,
                evidence={
                    "max_similarity": max_sim,
                    "most_similar_idx": most_similar_idx,
                    "n_promoted": len(promoted_embeddings),
                },
                message=(
                    f"Candidate is too similar to an existing promoted task "
                    f"(similarity {max_sim:.3f} >= {self.similarity_threshold}). Archiving."
                ),
            )
        return GateResult(
            gate_name="RedundancyGate",
            outcome=GateOutcome.PASS,
            evidence={
                "max_similarity": max_sim,
                "most_similar_idx": most_similar_idx,
                "n_promoted": len(promoted_embeddings),
            },
            message=f"Max similarity {max_sim:.3f} < threshold {self.similarity_threshold}.",
        )


# ---------------------------------------------------------------------------
# Gate 4 — Discriminative Power
# ---------------------------------------------------------------------------

class DiscriminativePowerGate:
    """
    Pass if two models differ by at least min_spread *and* the difference is not chance: Fisher's exact test has to
    reject "equally good" at this look's level, shared over all pairs of models.
    Fail if every pair's interval stays inside +-min_spread, so no gap worth having is plausible.
    Undecided in between; the evidence then says how many runs would usually settle it.
    """

    def __init__(self, min_spread: float = 0.2) -> None:
        self.min_spread = min_spread

    def evaluate(self, candidate: Any, trials: SceneTrials, **kwargs: Any) -> GateResult:
        if len(trials.model_ids) < 2:
            # Cannot compute spread with fewer than 2 models; defer.
            return GateResult(
                gate_name="DiscriminativePowerGate",
                outcome=GateOutcome.DEFER,
                evidence={"model_sr": {}, "spread": None, "model_ids": trials.model_ids},
                message="Need at least 2 models to evaluate discriminative power.",
            )

        counts = trials.counts()
        pairs = list(combinations(counts, 2))
        alpha = trials.alpha / len(pairs)

        def gap(pair: tuple[str, str]) -> float:
            (k_a, n_a), (k_b, n_b) = counts[pair[0]], counts[pair[1]]
            return abs(k_a / n_a - k_b / n_b)

        p_values = {pair: fisher_p_value(counts[pair[0]], counts[pair[1]]) for pair in pairs}
        proven = [pair for pair in pairs if gap(pair) >= self.min_spread - _ROUNDING and p_values[pair] <= alpha]
        # Report the pair the decision rests on: the clearest one if a gap is proven, else the widest.
        pair = min(proven, key=p_values.__getitem__) if proven else max(pairs, key=gap)
        better, worse = sorted(pair, key=lambda m: counts[m][0] / counts[m][1], reverse=True)

        evidence = _rate_evidence(counts)
        rates = evidence["model_sr"]
        spread = rates[better] - rates[worse]
        evidence |= {
            "best_sr": max(rates.values()),
            "worst_sr": min(rates.values()),
            "spread": spread,
            "spread_pair": [better, worse],
            "spread_ci95": list(gap_interval(counts[better], counts[worse])),
            "p_value": p_values[pair],
            "alpha": alpha,
        }

        if proven:
            outcome = GateOutcome.PASS
            message = f"SR gap {spread:.3f} between {better} and {worse}, p={p_values[pair]:.2g} <= {alpha:.2g}."
        elif all(
            max(map(abs, gap_interval(counts[a], counts[b], trials.reject_alpha))) < self.min_spread for a, b in pairs
        ):
            outcome = GateOutcome.FAIL
            message = f"No two models differ by {self.min_spread} or more on this scene."
        else:
            outcome = GateOutcome.UNDECIDED
            # The next look has half this budget.  No estimate for a gap that is too small to pass as measured.
            needed = runs_needed(rates[better], rates[worse], alpha / 2) if spread >= self.min_spread - _ROUNDING else None
            evidence["runs_needed"] = needed
            message = f"SR gap {spread:.3f} could be chance: p={p_values[pair]:.2g} > {alpha:.2g}." + (
                f" About {needed} runs per model would usually settle a gap this size." if needed else ""
            )
        return GateResult(
            gate_name="DiscriminativePowerGate",
            outcome=outcome,
            evidence=evidence,
            message=message,
        )


# ---------------------------------------------------------------------------
# Gate 5 — Human Review (async, non-blocking)
# ---------------------------------------------------------------------------

class HumanReviewGate:
    """
    Async human review gate.  Enqueues the candidate and immediately returns
    PASS so it does not block the automated pipeline.
    """

    def __init__(
        self,
        queue_path: str = "./eval_memory/human_review_queue.jsonl",
    ) -> None:
        self._queue = HumanReviewQueue(queue_path=queue_path)

    def enqueue(self, candidate: Any) -> None:
        """Delegate directly to HumanReviewQueue.enqueue."""
        self._queue.enqueue(candidate)

    def evaluate(self, candidate: Any, **kwargs: Any) -> GateResult:
        """Enqueue and return PASS immediately (non-blocking)."""
        self._queue.enqueue(candidate)
        return GateResult(
            gate_name="HumanReviewGate",
            outcome=GateOutcome.PASS,
            evidence={"queued": True, "task_id": getattr(candidate, "task_id", None)},
            message="Candidate queued for async human review.",
        )


# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------

def _bytes_to_vec(data: bytes) -> list[float] | None:
    """Decode a bytes blob as a packed float32 vector."""
    if not data:
        return None
    n_floats = len(data) // 4
    if n_floats == 0:
        return None
    try:
        return list(struct.unpack_from(f"{n_floats}f", data))
    except struct.error:
        return None


def _dot(a: list[float], b: list[float]) -> float:
    """Dot product of two equal-length lists."""
    return sum(x * y for x, y in zip(a, b, strict=False))


def _norm(v: list[float]) -> float:
    """L2 norm."""
    import math
    return math.sqrt(sum(x * x for x in v))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity in [0, 1]; returns 0.0 for zero vectors."""
    na = _norm(a)
    nb = _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    # Clamp to handle floating-point rounding past ±1.
    sim = _dot(a, b) / (na * nb)
    return max(0.0, min(1.0, sim))
