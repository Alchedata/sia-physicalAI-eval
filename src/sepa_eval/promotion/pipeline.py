"""
PromotionPipeline — orchestrates the SEPA-Eval promotion gates that judge one scene.

Gate execution order:
  1. SolvabilityGate
  2. ReproducibilityGate
  3. DiscriminativePowerGate
  4. HumanReviewGate

RedundancyGate looks at a whole batch and needs no runs, so callers apply it before this pipeline.

Each gate runs in a ThreadPoolExecutor with a configurable timeout.
The pipeline stops early on DISCARD, ARCHIVE, or timeout (deferred).

A gate that answers UNDECIDED sends the scene back for more runs, as far as the
TrialPlan allows, and all gates then judge all runs again from the start.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Callable

from sepa_eval.promotion.gates import GateOutcome, GateResult
from sepa_eval.promotion.trials import SceneTrials, TrialPlan
from sepa_eval.replay import InvalidSceneError

logger = logging.getLogger(__name__)


class PromotionPipeline:
    """
    Runs promotion gates sequentially (each submitted to a thread pool for
    timeout enforcement) and collects evidence.

    Parameters
    ----------
    gates:
        Ordered list of gate objects.  Each must expose
        ``evaluate(candidate, **gate_kwargs) -> GateResult``.
    max_parallel_eval_workers:
        Maximum worker threads for the internal ThreadPoolExecutor.
    gate_timeout_minutes:
        Per-gate wall-clock timeout in minutes.  Fractional values are accepted
        (e.g. 0.001 for unit tests).
    plan:
        How many runs a scene gets and how sure a decision has to be.
    """

    def __init__(
        self,
        gates: list[Any],
        max_parallel_eval_workers: int = 4,
        gate_timeout_minutes: float = 120,
        run_inline: bool = False,
        plan: TrialPlan | None = None,
    ) -> None:
        self.gates = gates
        self.max_parallel_eval_workers = max_parallel_eval_workers
        self.gate_timeout_minutes = gate_timeout_minutes
        #: When True, gates run synchronously on the caller's thread (no timeout
        #: enforcement).  Required for real-simulator eval_fns whose rendering
        #: backend is main-thread-bound (e.g. glfw offscreen contexts on macOS).
        self.run_inline = run_inline
        self.plan = plan or TrialPlan()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        candidate: Any,
        eval_fn: Callable[..., float] | None = None,
        model_ids: list[str] | None = None,
        n_scenes: int = 1,
        previous: dict | None = None,
        **gate_kwargs: Any,
    ) -> tuple[str, dict]:
        """
        Run all gates in order for *candidate*.

        Parameters
        ----------
        candidate:
            A CandidateTask (or any object with ``task_id``, ``instruction``, etc.)
        eval_fn, model_ids:
            What to run; see :class:`~sepa_eval.promotion.trials.SceneTrials`.
        n_scenes:
            Number of scenes decided in this batch.  The more there are, the
            stronger the evidence each one needs.
        previous:
            ``evidence["runs"]`` of an earlier decision on this scene, to go
            on from there.
        **gate_kwargs:
            Passed through to every gate's ``evaluate`` call, next to
            ``trials``.

        Returns
        -------
        (final_status, evidence_dict)

        final_status one of:
          "promoted"  — all gates passed
          "rejected"  — a DISCARD or FAIL outcome was returned by any gate, or the
                        scene's objects do not stay in place
          "archived"  — a ARCHIVE outcome was returned by any gate
          "undecided" — all planned runs are used up and more are needed to tell
          "deferred"  — a gate timed out or returned DEFER
        evidence_dict:
          {gate_name: gate_evidence_dict}  — full audit trail, plus "runs", the
          success counts all gates judged
        """
        trials = None
        if eval_fn is not None:
            trials = SceneTrials(candidate, eval_fn, model_ids, self.plan, n_scenes, previous)
            gate_kwargs["trials"] = trials
        timeout_seconds = self.gate_timeout_minutes * 60

        while True:
            evidence: dict[str, Any] = {}
            if self.run_inline:
                status, evidence = self._run_gates(candidate, gate_kwargs, evidence, executor=None, timeout_seconds=None)
            else:
                with ThreadPoolExecutor(max_workers=self.max_parallel_eval_workers) as executor:
                    status, evidence = self._run_gates(candidate, gate_kwargs, evidence, executor, timeout_seconds)
            if status == "undecided" and trials is not None and trials.extend():
                continue
            if trials is not None:
                evidence["runs"] = trials.state()
            return status, evidence

    def _run_gates(
        self,
        candidate: Any,
        gate_kwargs: dict,
        evidence: dict,
        executor: ThreadPoolExecutor | None,
        timeout_seconds: float | None,
    ) -> tuple[str, dict]:
        """Run gates in order; via *executor* with timeout, or inline when it is None."""
        for gate in self.gates:
            gate_name = type(gate).__name__

            try:
                if executor is None:
                    result: GateResult = gate.evaluate(candidate, **gate_kwargs)
                else:
                    future = executor.submit(gate.evaluate, candidate, **gate_kwargs)
                    result = future.result(timeout=timeout_seconds)
            except FuturesTimeout:
                logger.warning(
                    "Gate %s timed out after %.2f minutes for task %s.",
                    gate_name,
                    self.gate_timeout_minutes,
                    getattr(candidate, "task_id", "?"),
                )
                evidence[gate_name] = {"timeout": True}
                return "deferred", evidence
            except InvalidSceneError as exc:
                logger.info("Task %s has an invalid scene: %s", getattr(candidate, "task_id", "?"), exc)
                evidence[gate_name] = {"invalid_scene": str(exc)}
                return "rejected", evidence
            except Exception as exc:
                logger.error("Gate %s raised an unexpected exception: %s", gate_name, exc)
                evidence[gate_name] = {"error": str(exc)}
                return "deferred", evidence

            evidence[gate_name] = result.evidence

            if result.outcome == GateOutcome.UNDECIDED:
                logger.info(
                    "Gate %s cannot decide task %s yet: %s",
                    gate_name,
                    getattr(candidate, "task_id", "?"),
                    result.message,
                )
                return "undecided", evidence

            if result.outcome == GateOutcome.DISCARD:
                logger.info(
                    "Gate %s DISCARDED task %s: %s",
                    gate_name,
                    getattr(candidate, "task_id", "?"),
                    result.message,
                )
                return "rejected", evidence

            if result.outcome == GateOutcome.ARCHIVE:
                logger.info(
                    "Gate %s ARCHIVED task %s: %s",
                    gate_name,
                    getattr(candidate, "task_id", "?"),
                    result.message,
                )
                return "archived", evidence

            if result.outcome == GateOutcome.DEFER:
                logger.info(
                    "Gate %s DEFERRED task %s: %s",
                    gate_name,
                    getattr(candidate, "task_id", "?"),
                    result.message,
                )
                return "deferred", evidence

            if result.outcome == GateOutcome.FAIL:
                logger.info(
                    "Gate %s FAILED task %s: %s",
                    gate_name,
                    getattr(candidate, "task_id", "?"),
                    result.message,
                )
                return "rejected", evidence

            # GateOutcome.PASS — continue to next gate.
            logger.debug(
                "Gate %s PASSED for task %s.",
                gate_name,
                getattr(candidate, "task_id", "?"),
            )

        return "promoted", evidence
