"""Directed moves have to learn from judged scenes, and only from the right ones."""

from __future__ import annotations

import math
import random

import pytest

from sepa_eval.__main__ import main
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import EpisodeTrace, RolloutData, SceneConfig, TraceIdentity
from sepa_eval.mutation import DirectedMoves, MutationError, PosePerturbation
from sepa_eval.mutation.directed_moves import _yaw
from sepa_eval.scenes import _angle

SEED = {
    "bowl_pos": [0.0, 0.0, 0.9],
    "bowl_quat": [1.0, 0.0, 0.0, 0.0],
    "plate_pos": [0.2, 0.1, 0.9],
    "plate_quat": [1.0, 0.0, 0.0, 0.0],
    "cup_pos": [-0.2, 0.1, 0.9],
    "cup_quat": [1.0, 0.0, 0.0, 0.0],
}
MODELS = ["strong", "weak"]


@pytest.fixture(autouse=True)
def _seeded():
    random.seed(0)


@pytest.fixture
def memory(tmp_path):
    memory = EvalMemory(db_path=str(tmp_path / "eval.db"), memory_dir=str(tmp_path / "traces"))
    yield memory
    memory.close()


def bowl_moved_right(scene):
    """The weak model fails if the bowl stands 4 cm or more to the right; nothing else matters."""
    return scene["bowl_pos"][0] > 0.04


def record_judged(memory, n=45, models=MODELS, instruction="pick up the bowl", settings=None, rates=None, **evidence):
    scenes = [c for _ in range(n // 9) for c in PosePerturbation().generate(SEED, instruction, "trace", "tabletop")]
    for scene in scenes:
        scene.promotion_status = "rejected"
        weak = 2 if bowl_moved_right(scene.scene_config) else 18
        counts = dict(zip(models, rates or ([19, 20], [weak, 20]), strict=True))
        scene.promotion_evidence = {"runs": {"counts": counts, "settings": settings}, **evidence}
        memory.record_candidate_task(scene)
    return scenes


def hits(memory, instruction="pick up the bowl", repeats=5, **kwargs):
    operator = DirectedMoves(memory, kwargs.pop("models", MODELS), **kwargs)
    chosen = [c for _ in range(repeats) for c in operator.generate(SEED, instruction, "trace", "tabletop")]
    assert len(chosen) == 9 * repeats
    return sum(bowl_moved_right(c.scene_config) for c in chosen) / len(chosen)


def test_moves_go_where_the_weaker_model_fails(memory):
    record_judged(memory)
    assert hits(memory) >= 0.8  # about 0.45 without learning


@pytest.mark.parametrize(
    ("judged", "asked"),
    [
        ({"n": 0}, {}),
        ({"instruction": "pick up the cup"}, {}),  # another task
        ({"settings": {"max_steps": 60}}, {}),  # runs that would not count for the gates either
        ({"models": ["strong", "other"]}, {}),
        ({}, {"models": ["strong"]}),
        ({}, {"models": None}),
    ],
)
def test_without_matching_scenes_nothing_is_learned(memory, judged, asked):
    record_judged(memory, **judged)
    assert hits(memory, **asked) < 0.6


@pytest.mark.parametrize("bad", [{"rates": ([0, 20], [0, 20])}, {"SolvabilityGate": {"invalid_scene": "the bowl fell"}}])
def test_scenes_nobody_solves_and_scenes_that_cannot_exist_are_avoided(memory, bad):
    for scene in record_judged(memory, **bad):
        if not bowl_moved_right(scene.scene_config):  # only the scenes on the right are bad
            scene.promotion_evidence = {"runs": {"counts": {"strong": [19, 20], "weak": [2, 20]}, "settings": None}}
            memory.record_candidate_task(scene)
    assert hits(memory) <= 0.1


def _spread(scenes):
    """Smallest distance between any two of the scenes."""
    spots = [c.scene_config["bowl_pos"] + c.scene_config["plate_pos"] + c.scene_config["cup_pos"] for c in scenes]
    return min(math.dist(a, b) for i, a in enumerate(spots) for b in spots[:i])


def test_the_first_moves_are_spread_out(memory):
    args = (SEED, "pick up the bowl", "trace", "tabletop")
    directed = DirectedMoves(memory, MODELS).generate(*args)
    assert _spread(directed) > 2 * _spread(PosePerturbation().generate(*args))


def test_tried_scenes_are_kept_away_from_even_with_stacked_objects(memory):
    """The gap between a bowl and the plate it stands on is the same after every move, but not in every recording."""
    limits = {"placement_limits": {"radius": {"bowl": 0.05, "plate": 0.10, "cup": 0.05}, "robot_base": [-0.5, 0.0]}}
    recorded = {**SEED, "bowl_pos": [0.2, 0.1, 0.95], **limits}
    again = {**recorded, "bowl_pos": [0.203, 0.101, 0.95]}
    operator = DirectedMoves(memory, MODELS)
    tried = [c for _ in range(3) for c in operator.generate(recorded, "pick up the bowl", "trace", "tabletop")]
    random.seed(1)
    unaware = operator.generate(again, "pick up the bowl", "trace", "tabletop")
    for scene in tried:
        memory.record_candidate_task(scene)
    random.seed(1)
    aware = operator.generate(again, "pick up the bowl", "trace", "tabletop")
    assert [c.scene_config for c in aware] != [c.scene_config for c in unaware]


@pytest.mark.parametrize("rates", [([20, 20], [20, 20]), ([0, 20], [0, 20])])
def test_moves_stay_spread_out_while_all_scenes_go_the_same_way(memory, rates):
    args = (SEED, "pick up the bowl", "trace", "tabletop")
    record_judged(memory, rates=rates)
    assert _spread(DirectedMoves(memory, MODELS).generate(*args)) > 2 * _spread(PosePerturbation().generate(*args))


def test_scenes_waiting_in_the_same_cycle_are_kept_away_from(memory):
    """Two failure clusters of one task are mutated one after the other, before anything runs."""
    operator = DirectedMoves(memory, MODELS, pool_size=9)  # everything in the pool is chosen, so the order tells
    random.seed(1)
    first = operator.generate(SEED, "pick up the bowl", "trace", "tabletop")
    memory.record_candidate_task(first[0])
    random.seed(1)
    second = operator.generate(SEED, "pick up the bowl", "trace", "tabletop")
    assert second[-1].scene_config == first[0].scene_config


def test_it_keeps_the_rules_of_random_moves(memory):
    with pytest.raises(MutationError, match="nothing to move"):
        DirectedMoves(memory, MODELS).generate({"lamp": "on"}, "pick up the bowl")
    record_judged(memory)
    limits = {"radius": {"bowl": 0.05, "plate": 0.10, "cup": 0.05}, "robot_base": [-0.5, 0.0]}
    for c in DirectedMoves(memory, MODELS).generate({**SEED, "placement_limits": limits}, "pick up the bowl"):
        pos = {obj: c.scene_config[f"{obj}_pos"][:2] for obj in ("bowl", "plate", "cup")}
        assert math.dist(pos["bowl"], pos["plate"]) >= 0.15 - 1e-9
        assert c.mutation_type == "DirectedMoves"


def test_yaw_is_measured_from_the_seed():
    lying = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
    for degrees in (-170, -20, 0, 20, 170):
        c, s = math.cos(math.radians(degrees) / 2), math.sin(math.radians(degrees) / 2)
        w, x, y, z = lying
        turned = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
        assert math.degrees(_yaw(turned, lying)) == pytest.approx(degrees)
        assert math.degrees(_yaw([-v for v in turned], lying)) == pytest.approx(degrees)
        assert math.degrees(_angle(turned, lying)) == pytest.approx(abs(degrees))


def _record_failures(memory):
    for i in range(6):
        identity = TraceIdentity(f"t{i}", "run", "tabletop", "task", "pick up the bowl", "weak", "1")
        rollout = RolloutData(observations=[], actions=[], episode_length=20, success=False, failure_step=10)
        memory.record_trace(EpisodeTrace(identity, SceneConfig(SEED, b""), rollout))


@pytest.mark.parametrize(("args", "expected"), [([], "DirectedMoves"), (["--moves", "random"], "PosePerturbation")])
def test_run_learns_from_one_cycle_to_the_next(tmp_path, monkeypatch, args, expected):
    folder = tmp_path / "memory"
    folder.mkdir()
    memory = EvalMemory(db_path=str(folder / "eval.db"), memory_dir=str(folder / "traces"))
    _record_failures(memory)
    memory.close()

    def eval_fn(candidate=None, model_id="weak", n_trials=1):
        if candidate is None or model_id == "strong":
            return 1.0
        return 0.1 if bowl_moved_right(candidate.scene_config) else 0.9

    eval_fn.settings = {"backend": "stand-in"}
    monkeypatch.setattr("sepa_eval.__main__._build_real_eval", lambda *_: (eval_fn, MODELS))
    config = tmp_path / "config.yaml"
    config.write_text("orchestrator: {max_candidates_per_cycle: 9}\n")
    found = []
    for _ in range(4):
        assert main(["--memory-dir", str(folder), "run", "--config", str(config), *args]) == 0
        memory = EvalMemory(db_path=str(folder / "eval.db"), memory_dir=str(folder / "traces"))
        assert {row["mutation_lineage"] for row in memory.query("SELECT * FROM tasks")} == {expected}
        found.append(len(memory.get_tasks("promoted")))
        memory.close()
    last = found[-1] - found[-2]
    assert last >= 7 if expected == "DirectedMoves" else last <= 4
