"""Recording a RoboCasa365 kitchen and starting it again with moved objects.

Runs on tests/fake_robocasa.py, not in RoboCasa.
"""

import itertools
import json
import math

import pytest

from sepa_eval.hooks.robocasa_trace_hook import RobocasaHook, run_robocasa_episode_with_trace
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import TraceIdentity
from sepa_eval.mutation.pose_perturbation import PosePerturbation
from sepa_eval.replay import KITCHEN_KEY, InvalidSceneError, ReplayError, capture_kitchen, reset_kitchen
from sepa_eval.replay.robocasa_replay import find_kitchen
from sepa_eval.scenes import PLACEMENT_LIMITS_KEY, difference, setting
from tests import fake_robocasa as fake

TASK = "PickPlaceCounterToCabinet"
SEED = 11


@pytest.fixture
def env():
    return fake.make()


@pytest.fixture
def scene(env):
    reset_kitchen(env, SEED)
    return capture_kitchen(env, TASK, SEED)


def poses(env) -> dict:
    kitchen = find_kitchen(env)
    return {n: [*kitchen.position(n), *kitchen.quat(n)] for n in kitchen.object_placements}


def forward(distance) -> dict:
    return {"action.end_effector_position": [distance, 0.0, 0.0]}


def moved(scene, **positions) -> dict:
    return {**scene, **{f"{name}_pos": [*xy, scene[f"{name}_pos"][2]] for name, xy in positions.items()}}


# --- recording -------------------------------------------------------------------------------------------------------


def test_scene_holds_the_kitchen_and_every_object(env, scene):
    names = {"obj", "distr_counter", "distr_drawer"}
    assert {key for key in scene if key.endswith("_pos")} == {f"{n}_pos" for n in names}
    assert scene["obj_pos"][2] == pytest.approx(fake.COUNTER_Z)  # where it came to rest, not where it was dropped
    kitchen = scene[KITCHEN_KEY]
    assert (kitchen["task"], kitchen["split"], kitchen["seed"]) == (TASK, "pretrain", SEED)
    assert set(kitchen["objects"]) == names
    assert all(path.startswith("lightwheel/") for path in kitchen["objects"].values())
    assert set(scene[PLACEMENT_LIMITS_KEY]["radius"]) == names
    assert "robot_base" not in scene[PLACEMENT_LIMITS_KEY]  # the robot drives, so its start is no limit
    assert json.loads(json.dumps(scene)) == scene


def test_loose_parts_of_the_furniture_are_not_objects():
    env = fake.make(loose_part=True)
    reset_kitchen(env, SEED)
    scene = capture_kitchen(env, TASK, SEED)
    assert not [key for key in scene if "kettle_lid" in key]
    assert "kettle_lid" not in scene[PLACEMENT_LIMITS_KEY]["radius"]
    reset_kitchen(env, 0, scene)


# --- loading ---------------------------------------------------------------------------------------------------------


def test_unchanged_scene_comes_back_whatever_ran_in_between(env, scene):
    before = poses(env)
    reset_kitchen(env, 99)
    assert poses(env) != before
    reset_kitchen(env, 0, scene)
    # Includes the object in the drawer: RoboCasa's own correction for the open drawer must not be added twice.
    assert {n: pytest.approx(p) for n, p in before.items()} == poses(env)
    assert difference(capture_kitchen(env, TASK, SEED), scene) == pytest.approx((0.0, 0.0), abs=1e-6)


def test_another_process_builds_the_same_scene(scene):
    env = fake.make()
    reset_kitchen(env, 0, json.loads(json.dumps(scene)))
    assert poses(env)["obj"] == pytest.approx([*scene["obj_pos"], *scene["obj_quat"]])


def test_moved_object_stands_where_the_scene_puts_it(env, scene):
    half_turn = [0.0, 0.0, 0.0, 1.0]
    obs = reset_kitchen(env, 0, {**moved(scene, obj=(0.2, -0.3)), "obj_quat": half_turn})
    assert poses(env)["obj"] == pytest.approx([0.2, -0.3, fake.COUNTER_Z, *half_turn])
    assert poses(env)["distr_counter"][:3] == pytest.approx(scene["distr_counter_pos"])
    assert fake.seen_at(obs["video.robot0_agentview_left"]) == pytest.approx([0.2, -0.3], abs=0.01)  # what a policy sees


def test_trials_differ_only_in_where_the_robot_starts(env, scene):
    starts = []
    for trial in (0, 1, 0):
        reset_kitchen(env, 0, scene, trial)
        starts.append(find_kitchen(env).robot_xy.tolist())
        assert poses(env)["obj"][:3] == pytest.approx(scene["obj_pos"])
    assert starts[0] == starts[2] != starts[1]


def test_scenes_do_not_leak_into_the_next_episode(env, scene):
    reset_kitchen(env, 0, moved(scene, obj=(0.2, -0.3)))
    reset_kitchen(env, SEED)
    assert poses(env)["obj"][:3] == pytest.approx(scene["obj_pos"])


# --- scenes that cannot be used --------------------------------------------------------------------------------------


@pytest.mark.parametrize("xy", [(0.4, -0.8), (0.4, 0.1)], ids=["over the edge", "into the wall"])
def test_object_that_does_not_stay_makes_the_scene_invalid(env, scene, xy):
    with pytest.raises(InvalidSceneError, match="obj by"):
        reset_kitchen(env, 0, moved(scene, obj=xy))


def test_other_version_of_robocasa_is_noticed(scene):
    env = fake.make(version=1)
    with pytest.raises(ReplayError, match=r"another kitchen .*layout"):
        reset_kitchen(env, 0, scene)
    reset_kitchen(env, SEED)  # the env is still usable


def test_scene_that_does_not_fit_the_kitchen_is_refused(env, scene):
    with pytest.raises(ReplayError, match="no object named ghost"):
        reset_kitchen(env, 0, {**scene, "ghost_pos": [0.0, 0.0, 0.0]})
    with pytest.raises(ReplayError, match="does not say where obj stands"):
        reset_kitchen(env, 0, {k: v for k, v in scene.items() if k != "obj_pos"})
    with pytest.raises(ReplayError, match="DistractorAdd"):
        reset_kitchen(env, 0, {**scene, "distractors": [{"id": 0}]})
    with pytest.raises(ReplayError, match="which kitchen"):
        reset_kitchen(env, 0, {k: v for k, v in scene.items() if k != KITCHEN_KEY})


def test_changes_inside_robocasa_are_noticed(env, scene, monkeypatch):
    monkeypatch.setattr(fake.FakeKitchen, "_reset_internal", lambda self: None)
    with pytest.raises(ReplayError, match="no longer places objects"):
        reset_kitchen(env, 0, scene)
    monkeypatch.delattr(fake.FakeKitchen, "_update_sliding_fxtr_obj_placement")
    with pytest.raises(ReplayError, match="has no `_update"):
        reset_kitchen(env, 0, scene)


def test_other_envs_are_refused():
    with pytest.raises(ReplayError, match="not a RoboCasa kitchen"):
        find_kitchen(fake.GymWrapper(object()))


# --- with the rest of SEPA-Eval --------------------------------------------------------------------------------------


def test_recorded_failure_becomes_moved_scenes_that_load(env, tmp_path):
    memory = EvalMemory(str(tmp_path / "eval.db"), str(tmp_path / "traces"))
    identity = TraceIdentity("t1", "run", "robocasa365", TASK, "Pick the food ...", "model", "")
    trace = run_robocasa_episode_with_trace(env, TASK, lambda _: forward(0.0), memory, identity, seed=SEED, max_steps=5)
    assert (trace.rollout.success, trace.rollout.episode_length) == (False, 5)
    (row,) = memory.query("SELECT * FROM traces")
    stored = memory.load_trace_file(memory.resolve_trace_path(row)).scene.scene_config
    memory.close()

    candidates = PosePerturbation(delta_pos=[0.05, 0.10]).generate(stored, "Pick the food ...", "t1", "robocasa365")
    assert len(candidates) == 6
    assert len({setting(c) for c in candidates}) == 1  # so duplicates among them can be found
    for candidate in candidates:
        reset_kitchen(env, 0, candidate.scene_config)
        now = capture_kitchen(env, TASK, SEED)
        assert difference(now, candidate.scene_config) == pytest.approx((0.0, 0.0), abs=1e-6)
        assert math.dist(now["obj_pos"], stored["obj_pos"]) > 0


def test_objects_stay_apart_but_may_leave_the_reach_of_a_parked_robot(env, scene):
    base = find_kitchen(env).robot_xy
    beyond = 0
    for candidate in PosePerturbation(delta_pos=[0.5], delta_rot_deg=[0.0] * 30).generate(scene, "Pick ...", "t1"):
        after = [candidate.scene_config[f"{name}_pos"] for name in ("obj", "distr_counter", "distr_drawer")]
        assert min(math.dist(a[:2], b[:2]) for a, b in itertools.combinations(after, 2)) >= 2 * fake.RADIUS - 1e-9
        beyond += math.dist(after[0][:2], base) > max(0.8, math.dist(scene["obj_pos"][:2], base))
    assert beyond


def test_episode_ends_on_success(env, tmp_path):
    memory = EvalMemory(str(tmp_path / "eval.db"), str(tmp_path / "traces"))
    identity = TraceIdentity("t1", "run", "robocasa365", TASK, "Pick the food ...", "model", "")
    trace = run_robocasa_episode_with_trace(env, TASK, lambda _: forward(1.0), memory, identity, seed=SEED, max_steps=5)
    memory.close()
    assert (trace.rollout.success, trace.rollout.episode_length) == (True, 1)


def test_hook_loads_a_moved_scene(env, scene):
    hook = RobocasaHook(env, TASK, TASK, scene_config=moved(scene, obj=(0.2, -0.3)), trial=3)
    hook.reset()
    assert hook.get_scene_config()["obj_pos"] == pytest.approx([0.2, -0.3, fake.COUNTER_Z])
    assert hook.get_scene_config()[KITCHEN_KEY] == scene[KITCHEN_KEY]
