"""Duplicates of a scene are found by where the objects are, and never run."""

from __future__ import annotations

import math
from collections import Counter

import pytest

from sepa_eval.__main__ import main
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import CandidateTask
from sepa_eval.promotion import RedundancyGate
from sepa_eval.scenes import difference, setting

UPRIGHT = [1.0, 0.0, 0.0, 0.0]


def turned(degrees):
    return [math.cos(math.radians(degrees) / 2), 0.0, 0.0, math.sin(math.radians(degrees) / 2)]


def scene(x=0.0, plate_x=0.3, quat=UPRIGHT, instruction="pick up the bowl", benchmark="libero_spatial", **extra):
    config = {"bowl_pos": [x, 0.0, 0.9], "bowl_quat": list(quat), "plate_pos": [plate_x, 0.0, 0.9], **extra}
    return CandidateTask.new("trace", benchmark, instruction, config, "PosePerturbation", {})


def duplicates(candidates, known=()):
    return [(c, evidence["duplicate_of"]) for c, evidence in RedundancyGate().split(candidates, list(known))[1]]


@pytest.mark.parametrize(
    "other",
    [
        scene(x=0.015),
        scene(quat=turned(9)),
        scene(quat=[-v for v in UPRIGHT]),  # the same orientation written differently
        scene(instruction="Pick up  the bowl"),
        scene(placement_limits={"radius": {"bowl": 0.05}}),
    ],
)
def test_nearly_the_same_scene_is_a_duplicate(other):
    known = scene()
    assert duplicates([other], [known]) == [(other, known.task_id)]


@pytest.mark.parametrize(
    "other",
    [
        scene(x=0.025),
        scene(plate_x=0.33),  # one object out of several is enough
        scene(quat=turned(11)),
        scene(instruction="pick up the plate"),
        scene(benchmark="libero_goal"),
        scene(num_distractors=1),
        scene(cup_pos=[0.5, 0.0, 0.9]),
    ],
)
def test_a_different_scene_is_not(other):
    assert duplicates([other], [scene()]) == []


def test_euler_angles_and_two_dimensional_positions():
    a = {"cup_pos": [0.0, 0.0], "cup_rot": [0.0, 0.0, 0.1]}
    b = {"cup_pos": [0.03, 0.04], "cup_rot": [0.0, 0.0, 0.4]}
    assert difference(a, b) == pytest.approx((0.05, 0.3))


def test_a_pose_key_without_a_pose_is_just_a_setting():
    assert setting(scene(camera_pos="front")) != setting(scene(camera_pos="side"))


def test_a_position_that_is_not_finite_matches_nothing():
    assert duplicates([scene(x=math.inf)], [scene()]) == []


def test_the_first_of_a_batch_stays_and_its_duplicates_do_not_chain():
    """0 and 1.5 cm are duplicates, and so are 1.5 and 3 cm, but 3 cm is new next to the scene that was kept."""
    a, b, c = scene(x=0.0), scene(x=0.015), scene(x=0.03)
    new, archived = RedundancyGate().split([a, b, c], [])
    assert new == [a, c]
    assert [s for s, _ in archived] == [b]


@pytest.fixture
def memory_dir(tmp_path):
    return tmp_path / "memory"


def _open(memory_dir):
    memory_dir.mkdir(exist_ok=True)
    return EvalMemory(db_path=str(memory_dir / "eval.db"), memory_dir=str(memory_dir / "traces"))


def _statuses(memory):
    return {row["task_id"]: row["promotion_status"] for row in memory.query("SELECT * FROM tasks")}


def test_promote_runs_no_duplicate_of_a_stored_scene(memory_dir, monkeypatch, capsys):
    promoted, twin, new = scene(), scene(x=0.01), scene(x=0.1)
    promoted.promotion_status = "promoted"
    memory = _open(memory_dir)
    for task in (promoted, twin, new):
        memory.record_candidate_task(task)
    memory.close()

    asked, announced = Counter(), []

    def eval_fn(candidate, model_id, n_trials):
        asked[candidate.task_id] += n_trials
        return {"good": 1.0, "bad": 0.0}[model_id]

    eval_fn.announce = announced.extend
    monkeypatch.setattr("sepa_eval.__main__._build_real_eval", lambda *_: (eval_fn, ["good", "bad"]))
    assert main(["--memory-dir", str(memory_dir), "promote"]) == 0

    assert "archived: 1, promoted: 1" in capsys.readouterr().out
    assert asked == {new.task_id: 40}
    assert [c.task_id for c in announced] == [new.task_id]
    memory = _open(memory_dir)
    assert _statuses(memory) == {promoted.task_id: "promoted", twin.task_id: "archived", new.task_id: "promoted"}
    evidence = memory.get_tasks("archived")[0].promotion_evidence["RedundancyGate"]
    assert evidence == {"duplicate_of": promoted.task_id, "shift": pytest.approx(0.01), "turn_deg": 0.0}
    memory.close()


def test_judging_promoted_scenes_again_keeps_one_of_each_pair(memory_dir):
    """Scenes promoted before duplicates were removed must not archive each other."""
    pair = [scene(), scene(x=0.01)]
    memory = _open(memory_dir)
    for task in pair:
        task.promotion_status = "promoted"
        memory.record_candidate_task(task)
    kept = RedundancyGate().archive_duplicates(memory.get_tasks("promoted"), memory)
    assert [task.task_id for task in kept] == [pair[0].task_id]
    assert sorted(_statuses(memory).values()) == ["archived", "promoted"]
    memory.close()


def test_an_archived_scene_keeps_the_runs_it_had(memory_dir):
    promoted, undecided = scene(), scene(x=0.01)
    promoted.promotion_status, undecided.promotion_status = "promoted", "undecided"
    undecided.promotion_evidence = {"runs": {"looks": 2, "scene_alpha": 0.01}}
    memory = _open(memory_dir)
    memory.record_candidate_task(promoted)
    memory.record_candidate_task(undecided)
    assert RedundancyGate().archive_duplicates(memory.get_tasks("undecided"), memory) == []
    assert memory.get_tasks("archived")[0].promotion_evidence["runs"] == {"looks": 2, "scene_alpha": 0.01}
    memory.close()


def test_the_limits_come_from_the_config(memory_dir, tmp_path, monkeypatch):
    memory = _open(memory_dir)
    for task in (scene(), scene(x=0.03)):
        memory.record_candidate_task(task)
    memory.close()
    (tmp_path / "config.yaml").write_text("redundancy: {max_shift: 0.05}\n")
    monkeypatch.setattr("sepa_eval.__main__._build_real_eval", lambda *_: (lambda *a, **k: 0.5, ["good", "bad"]))
    assert main(["--memory-dir", str(memory_dir), "promote", "--config", str(tmp_path / "config.yaml")]) == 0
    memory = _open(memory_dir)
    assert list(_statuses(memory).values()).count("archived") == 1
    memory.close()
