"""
Tests for the SEPA-Eval promotion pipeline.

  1. test_promotion_gates_mock      — all gates pass → status "promoted"
  2. test_gate_timeout_deferred     — first gate times out → status "deferred"
  3. undecided scenes, topping up runs, many scenes at once, error rates
"""
from __future__ import annotations

import json
import random
import time
from unittest.mock import MagicMock

import pytest

from sepa_eval.promotion.gates import (
    DiscriminativePowerGate,
    GateOutcome,
    GateResult,
    HumanReviewGate,
    RedundancyGate,
    ReproducibilityGate,
    SolvabilityGate,
)
from sepa_eval.promotion.pipeline import PromotionPipeline
from sepa_eval.promotion.trials import TrialPlan

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_candidate(task_id: str = "task_test_001") -> MagicMock:
    """Return a minimal CandidateTask-like mock."""
    candidate = MagicMock()
    candidate.task_id = task_id
    candidate.instruction = "Pick the blue mug from the shelf"
    candidate.mutation_type = "PosePerturbation"
    candidate.embedding = None  # no embedding → RedundancyGate skips similarity
    return candidate


def _eval_fn_high_sr(candidate, model_id: str, n_trials: int) -> float:
    """Always return SR=0.8 — satisfies both SolvabilityGate and ReproducibilityGate."""
    return 0.8


def _eval_fn_with(rates: dict[str, float], calls: list | None = None):
    def eval_fn(candidate, model_id, n_trials, first_trial=0):
        if calls is not None:
            calls.append((model_id, first_trial, n_trials))
        return rates[model_id]

    return eval_fn


def _pipeline(tmp_path, **kwargs) -> PromotionPipeline:
    gates = [
        SolvabilityGate(),
        ReproducibilityGate(),
        RedundancyGate(),
        DiscriminativePowerGate(),
        HumanReviewGate(queue_path=str(tmp_path / "review_queue.jsonl")),
    ]
    return PromotionPipeline(gates=gates, run_inline=True, **kwargs)


# ---------------------------------------------------------------------------
# Test 1: all gates pass → "promoted"
# ---------------------------------------------------------------------------

def test_promotion_gates_mock(tmp_path):
    """A clear gap passes all five gates on the first 20 runs per model, which all gates share."""
    calls = []
    status, evidence = _pipeline(tmp_path).run(
        _make_candidate(),
        eval_fn=_eval_fn_with({"good": 0.95, "bad": 0.1}, calls),
        model_ids=["good", "bad"],
        promoted_embeddings=[],
    )

    assert status == "promoted", evidence
    assert calls == [("good", 0, 20), ("bad", 0, 20)]
    assert list(evidence) == [
        "SolvabilityGate",
        "ReproducibilityGate",
        "RedundancyGate",
        "DiscriminativePowerGate",
        "HumanReviewGate",
        "runs",
    ]
    gap = evidence["DiscriminativePowerGate"]
    assert gap["spread_pair"] == ["good", "bad"]
    assert 0 < gap["spread_ci95"][0] < gap["spread"] < gap["spread_ci95"][1]
    low, high = gap["model_sr_ci95"]["good"]
    assert low < 0.95 < high


# ---------------------------------------------------------------------------
# Test 2: first gate times out → "deferred"
# ---------------------------------------------------------------------------

def test_gate_timeout_deferred():
    """
    When SolvabilityGate.evaluate sleeps beyond the pipeline timeout,
    the pipeline should return status="deferred".
    """
    # Build a gate whose evaluate blocks indefinitely until the timeout fires.
    def _slow_evaluate(candidate, **kwargs):
        # Sleep much longer than the configured timeout.
        time.sleep(10)
        return GateResult(
            gate_name="SolvabilityGate",
            outcome=GateOutcome.PASS,
            evidence={},
        )

    slow_gate = MagicMock(spec=SolvabilityGate)
    slow_gate.evaluate = _slow_evaluate

    pipeline = PromotionPipeline(
        gates=[slow_gate],
        max_parallel_eval_workers=2,
        # 0.001 minutes = 0.06 seconds — much shorter than the 10-second sleep.
        gate_timeout_minutes=0.001,
    )
    candidate = _make_candidate()

    status, evidence = pipeline.run(candidate, eval_fn=_eval_fn_high_sr, model_ids=["m"])

    assert status == "deferred", f"Expected 'deferred', got '{status}'. Evidence: {evidence}"
    # The evidence dict should contain a timeout marker for the slow gate.
    gate_key = list(evidence.keys())[0]
    assert evidence[gate_key].get("timeout") is True


# ---------------------------------------------------------------------------
# Test 3: error bars
# ---------------------------------------------------------------------------

BOTH = ["a", "b"]


def test_a_gap_that_could_be_chance_is_undecided_and_says_what_it_needs(tmp_path):
    """12 of 20 against 8 of 20 is a gap of 0.2, but even the same rates over 50 runs can be chance."""
    calls = []
    status, evidence = _pipeline(tmp_path).run(
        _make_candidate(), eval_fn=_eval_fn_with({"a": 0.6, "b": 0.4}, calls), model_ids=BOTH, promoted_embeddings=[]
    )
    assert status == "undecided"
    assert calls == [("a", 0, 20), ("b", 0, 20), ("a", 20, 30), ("b", 20, 30)]
    gap = evidence["DiscriminativePowerGate"]
    assert gap["spread"] == pytest.approx(0.2)
    assert gap["p_value"] > gap["alpha"]
    assert gap["runs_needed"] > 100
    assert not (tmp_path / "review_queue.jsonl").exists()


def test_an_undecided_scene_goes_on_from_the_runs_it_has(tmp_path):
    rates = {"a": 0.7, "b": 0.4}
    status, evidence = _pipeline(tmp_path).run(
        _make_candidate(), eval_fn=_eval_fn_with(rates), model_ids=BOTH, promoted_embeddings=[], n_scenes=10
    )
    assert status == "undecided"

    calls = []
    status, later = _pipeline(tmp_path, plan=TrialPlan(looks=(200,))).run(
        _make_candidate(),
        eval_fn=_eval_fn_with(rates, calls),
        model_ids=BOTH,
        promoted_embeddings=[],
        previous=json.loads(json.dumps(evidence["runs"])),
    )
    assert status == "promoted"
    assert calls == [("a", 50, 150), ("b", 50, 150)]
    assert later["runs"]["counts"] == {"a": [140, 200], "b": [80, 200]}
    # The third look has an eighth of the scene's tenth of the 5% budget, although this batch has one scene.
    assert later["DiscriminativePowerGate"]["alpha"] == pytest.approx(0.05 / 10 / 8)


def test_without_new_runs_an_undecided_scene_stays_undecided(tmp_path):
    kwargs = {"eval_fn": _eval_fn_with({"a": 0.6, "b": 0.4}), "model_ids": BOTH, "promoted_embeddings": []}
    _, evidence = _pipeline(tmp_path).run(_make_candidate(), **kwargs)
    status, again = _pipeline(tmp_path).run(_make_candidate(), previous=evidence["runs"], **kwargs)
    assert status == "undecided"
    assert again["runs"] == evidence["runs"]


def test_runs_made_under_other_settings_are_not_added_up(tmp_path):
    calls = []
    eval_fn = _eval_fn_with({"a": 0.95, "b": 0.1}, calls)
    eval_fn.settings = {"max_steps": 220}
    previous = {
        "counts": {"a": [0, 50], "b": [0, 50]},
        "looks": 2,
        "scene_alpha": 0.01,
        "settings": {"max_steps": 60},
    }
    status, evidence = _pipeline(tmp_path).run(
        _make_candidate(), eval_fn=eval_fn, model_ids=BOTH, promoted_embeddings=[], previous=previous
    )
    assert status == "promoted"
    assert calls[0] == ("a", 0, 20)
    assert evidence["DiscriminativePowerGate"]["alpha"] == pytest.approx(0.01 / 8)  # the budget stays spent


def test_more_scenes_and_more_models_need_stronger_evidence(tmp_path):
    rates = {"a": 0.9, "b": 0.4, "c": 0.4}
    plan = TrialPlan(looks=(20,))

    def decide(models, n_scenes):
        return _pipeline(tmp_path, plan=plan).run(
            _make_candidate(), eval_fn=_eval_fn_with(rates), model_ids=models, promoted_embeddings=[], n_scenes=n_scenes
        )

    assert decide(BOTH, 1)[0] == "promoted"
    assert decide(BOTH, 50)[0] == "undecided"
    assert decide(["a", "b", "c"], 1)[1]["DiscriminativePowerGate"]["alpha"] == pytest.approx(0.05 / 2 / 3)


def test_bad_luck_on_a_few_runs_does_not_reject_a_scene(tmp_path):
    """9 of 20 is below the 50% threshold, but not proof that the model cannot do it."""
    status, evidence = _pipeline(tmp_path, plan=TrialPlan(looks=(20,))).run(
        _make_candidate(), eval_fn=_eval_fn_with({"a": 0.45, "b": 0.0}), model_ids=BOTH, promoted_embeddings=[]
    )
    assert (status, list(evidence)) == ("undecided", ["SolvabilityGate", "runs"])


@pytest.mark.parametrize(
    ("rates", "gate"), [((0.05, 0.0), "SolvabilityGate"), ((1.0, 1.0), "ReproducibilityGate")]
)
def test_hopeless_and_too_easy_scenes_are_rejected_after_20_runs(tmp_path, rates, gate):
    status, evidence = _pipeline(tmp_path).run(
        _make_candidate(),
        eval_fn=_eval_fn_with(dict(zip(BOTH, rates, strict=True))),
        model_ids=BOTH,
        promoted_embeddings=[],
    )
    assert status == "rejected"
    assert list(evidence)[-2] == gate
    assert evidence["runs"]["counts"]["a"][1] == 20


def test_equal_models_almost_never_look_different():
    """The promise of the whole design, on simulated runs: at most 5% per batch, against 22% per scene before."""
    rng = random.Random(0)

    def coin(candidate, model_id, n_trials):
        return sum(rng.random() < 0.5 for _ in range(n_trials)) / n_trials

    def passes(n_scenes):
        pipeline = PromotionPipeline([DiscriminativePowerGate()], run_inline=True)
        return pipeline.run(None, eval_fn=coin, model_ids=BOTH, n_scenes=n_scenes)[0] == "promoted"

    assert sum(passes(1) for _ in range(2000)) / 2000 <= 0.05
    assert sum(any(passes(20) for _ in range(20)) for _ in range(200)) / 200 <= 0.05


def test_cli_parses_run_counts():
    from sepa_eval.__main__ import _build_parser

    parser = _build_parser()
    assert parser.parse_args(["promote", "--gate-trials", "20,50"]).gate_trials == (20, 50)
    assert parser.parse_args(["promote"]).max_steps is None
    for bad in ("0", "50,20", "x"):
        with pytest.raises(SystemExit):
            parser.parse_args(["promote", "--gate-trials", bad])
