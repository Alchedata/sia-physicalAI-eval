"""
Promotion gates for the SEPA-Eval candidate task pipeline.

Five gates in order:
  1. RedundancyGate          — the task is not a near-duplicate of an existing one (before any run, for a whole batch)
  2. SolvabilityGate         — at least one model can solve the task
  3. ReproducibilityGate     — the failure recurs reliably
  4. DiscriminativePowerGate — the task differentiates model quality
  5. HumanReviewGate         — async queue for human oversight (always PASS immediately)

Gates 2 to 4 judge the same runs (see ``sepa_eval.promotion.trials``) and answer UNDECIDED when these are too few
to tell.  Gates 2 and 3 pass on the measured rate and reject only when the whole interval misses the threshold, so a
scene is not thrown out over a few unlucky runs.  Gate 4 carries the error guarantee: it passes only if a gap this
large would hardly ever appear between equally good models.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from typing import Any

from sepa_eval.promotion.human_review_queue import HumanReviewQueue
from sepa_eval.promotion.trials import SceneTrials
from sepa_eval.scenes import difference, setting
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
# Gate 1 — Redundancy
# ---------------------------------------------------------------------------

class RedundancyGate:
    """
    Archive a scene that hardly differs from one there already is: the same task with every object within
    ``max_shift`` metres and ``max_turn_deg`` degrees of where the other scene has it.

    This takes no runs, so it comes before the other gates and for the whole batch at once:
    :meth:`archive_duplicates` returns the scenes that are worth running.
    """

    def __init__(self, max_shift: float = 0.02, max_turn_deg: float = 10.0) -> None:
        self.max_shift = max_shift
        self.max_turn_deg = max_turn_deg

    def archive_duplicates(self, candidates: list[Any], memory: Any) -> list[Any]:
        """Set duplicates of a promoted scene, or of an earlier candidate, to "archived"; return the others."""
        own = {candidate.task_id for candidate in candidates}
        promoted = [scene for scene in memory.get_tasks("promoted") if scene.task_id not in own]
        new, duplicates = self.split(candidates, promoted)
        for candidate, evidence in duplicates:
            # Keep the evidence there is: the runs of an undecided scene, and the error budget they used, still count.
            evidence = {**candidate.promotion_evidence, "RedundancyGate": evidence}
            memory.update_task_promotion_status(candidate.task_id, "archived", evidence)
        return new

    def split(self, candidates: list[Any], known: list[Any]) -> tuple[list[Any], list[tuple[Any, dict]]]:
        """``(new scenes, [(duplicate, evidence)])``, given the *known* scenes."""
        seen: dict[str, list[Any]] = {}
        for scene in known:
            seen.setdefault(setting(scene), []).append(scene)
        new, duplicates = [], []
        for candidate in candidates:
            comparable = seen.setdefault(setting(candidate), [])
            evidence = next(filter(None, (self._compare(candidate, scene) for scene in comparable)), None)
            if evidence:
                duplicates.append((candidate, evidence))
            else:
                new.append(candidate)
                comparable.append(candidate)
        return new, duplicates

    def _compare(self, candidate: Any, scene: Any) -> dict | None:
        shift, turn = difference(candidate.scene_config, scene.scene_config)
        if shift > self.max_shift or math.degrees(turn) > self.max_turn_deg:
            return None
        return {"duplicate_of": scene.task_id, "shift": shift, "turn_deg": math.degrees(turn)}


# ---------------------------------------------------------------------------
# Gate 2 — Solvability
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
# Gate 3 — Reproducibility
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
