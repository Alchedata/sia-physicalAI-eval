"""A moved object has to end up moved in the scene that runs: recording -> mutation -> storage -> replay."""

from __future__ import annotations

import json
import math
import random
import sys
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from sepa_eval.__main__ import main
from sepa_eval.evalfn import make_libero_eval_fn
from sepa_eval.evalfn.libero_eval_fn import _resolve_libero_task
from sepa_eval.hooks.libero_trace_hook import LiberoHook, run_libero_episode_with_trace
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import CandidateTask, TraceIdentity
from sepa_eval.mining import FailureClusterer, SeedExtractor
from sepa_eval.mutation import DistractorAdd, MaterialSwap, MutationError, PosePerturbation
from sepa_eval.promotion import PromotionPipeline, SolvabilityGate, TrialPlan
from sepa_eval.replay import InvalidSceneError, ReplayError, capture_scene_config, check_scene_settled
from sepa_eval.replay.libero_replay import SETTLE_STEPS
from tests.fake_libero import OBJECTS, FakeLiberoEnv, TimeLimit, resting_env

INSTRUCTION = "pick up the black bowl on the ramekin and place it on the plate"


@pytest.fixture(autouse=True)
def _seeded():
    random.seed(0)


@pytest.fixture()
def memory(tmp_path):
    mem = EvalMemory(db_path=str(tmp_path / "eval.db"), memory_dir=str(tmp_path / "traces"))
    yield mem
    mem.close()


def record_failures(memory, env, n=5):
    for i in range(n):
        run_libero_episode_with_trace(
            env=TimeLimit(env, max_steps=12),
            policy_fn=lambda obs: [0.0] * 7,
            memory=memory,
            identity=TraceIdentity(
                trace_id=f"trace-{i}",
                eval_run_id="run",
                benchmark="libero_spatial",
                task_id="bowl_on_ramekin",
                task_instruction=INSTRUCTION,
                model_id="m",
                model_version="v0",
            ),
        )


def seed_from(memory):
    rows = memory.get_failures_by_cluster_window(last_n_runs=5)
    cluster = FailureClusterer().cluster(rows)[0]
    return SeedExtractor(memory=memory).extract(cluster, rows)


def eval_fn_for(env, started_at):
    """An eval_fn on *env* that notes where every object is at the first policy step of each episode."""

    def policy(obs, instruction, model_id):
        if env.t == SETTLE_STEPS:
            started_at.append({n: env.position(n).copy() for n in env.names})
        return [0.0] * 7

    return make_libero_eval_fn(
        policy,
        max_steps=3,
        env_factory=lambda benchmark, instruction: {
            "env": env,
            "instruction": instruction,
            "init_states": [env.initial.copy()],
        },
    )


def test_moved_objects_are_moved_in_the_scene_that_runs(memory):
    env = FakeLiberoEnv()
    record_failures(memory, env)
    seed = seed_from(memory)
    candidates = PosePerturbation().generate(
        seed.scene_config, seed.task_instruction, parent_task_id=seed.trace_id, benchmark=seed.benchmark
    )
    assert candidates

    for candidate in candidates:
        memory.record_candidate_task(candidate)
        (row,) = memory.query("SELECT scene_config FROM tasks WHERE task_id = ?", (candidate.task_id,))
        candidate.scene_config = json.loads(row["scene_config"])

        started_at = []
        eval_fn_for(env, started_at)(candidate, "m", 1)

        moved = {n: math.dist(started_at[0][n][:2], OBJECTS[n][0][:2]) for n in env.names}
        assert max(moved.values()) > 1e-3, f"{candidate.mutation_params} ran the original scene"
        for name in env.names:
            assert started_at[0][name] == pytest.approx(candidate.scene_config[f"{name}_pos"])


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def test_recording_keeps_the_poses_the_episode_started_from(memory):
    env = FakeLiberoEnv()

    def push_the_plate(obs):
        env.position("plate_1")[0] += 0.01
        return [0.0] * 7

    trace = run_libero_episode_with_trace(
        env=TimeLimit(env, 5), policy_fn=push_the_plate, memory=memory, identity=TraceIdentity(*"abcdefg")
    )
    scene = trace.scene.scene_config
    for name, (position, _radius) in OBJECTS.items():
        assert scene[f"{name}_pos"] == pytest.approx(position)
        assert scene[f"{name}_quat"] == pytest.approx([1, 0, 0, 0])
    assert scene["placement_limits"]["radius"]["plate_1"] == pytest.approx(0.08)
    assert scene["placement_limits"]["robot_base"] == pytest.approx([-0.66, 0.0])


def test_recording_works_through_a_wrapper_that_only_forwards_sim():
    env = FakeLiberoEnv()
    env.sim.get_state = lambda: SimpleNamespace(flatten=lambda: env.state)
    assert capture_scene_config(SimpleNamespace(sim=env.sim)) == capture_scene_config(env)


def test_hook_reports_where_objects_are_not_where_they_were_asked_to_be():
    """Without replay_on_reset the configured move is not loaded, so the recorded scene must not claim it was."""
    hook = LiberoHook(FakeLiberoEnv(), "t", scene_config={"plate_1_pos": [0.3, 0.3, 0.9]})
    hook.reset()
    assert hook.get_scene_config()["plate_1_pos"] == pytest.approx(OBJECTS["plate_1"][0])


# ---------------------------------------------------------------------------
# Moving objects
# ---------------------------------------------------------------------------


@pytest.fixture()
def scene():
    return capture_scene_config(resting_env())


def test_objects_keep_their_height_turn_upright_and_stay_apart_and_in_reach(scene):
    radius = scene["placement_limits"]["radius"]
    for candidate in PosePerturbation(delta_pos=[0.10] * 60, delta_rot_deg=[30.0]).generate(scene, INSTRUCTION):
        moved = candidate.scene_config
        for name in OBJECTS:
            assert moved[f"{name}_pos"][2] == scene[f"{name}_pos"][2]
            w, x, y, z = moved[f"{name}_quat"]
            assert (x, y) == (0.0, 0.0) and abs(z) > 0 and math.hypot(w, z) == pytest.approx(1.0)
            assert math.dist(moved[f"{name}_pos"][:2], (-0.66, 0.0)) <= 0.80 + 1e-6
        for a, b in combinations(["plate_1", "cookies_1", "ramekin_1"], 2):
            touching = min(radius[a] + radius[b], math.dist(scene[f"{a}_pos"][:2], scene[f"{b}_pos"][:2]))
            assert math.dist(moved[f"{a}_pos"][:2], moved[f"{b}_pos"][:2]) >= touching - 1e-6


def test_stacked_objects_move_together(scene):
    scene["akita_black_bowl_1_pos"][0] += 0.02  # off centre, so turning the ramekin swings the bowl
    for candidate in PosePerturbation().generate(scene, INSTRUCTION):
        bowl, ramekin = (candidate.scene_config[f"{n}_pos"] for n in ("akita_black_bowl_1", "ramekin_1"))
        assert math.dist(bowl[:2], ramekin[:2]) == pytest.approx(0.02)
        assert bowl[:2] != scene["akita_black_bowl_1_pos"][:2]


def test_no_room_is_an_error(scene):
    scene["placement_limits"]["robot_base"] = [5.0, 0.0]
    scene["placement_limits"]["radius"] = {name: 0.0 for name in OBJECTS}
    scene.update({f"crumb_{i}_pos": [0.0, 0.0, 0.9] for i in range(60)})  # all would have to move towards the base
    with pytest.raises(MutationError, match="no free, reachable placement"):
        PosePerturbation().generate(scene, INSTRUCTION)


def test_numpy_poses_are_moved_too():
    (candidate,) = PosePerturbation([0.05], [5.0]).generate({"cube_pos": np.array([0.1, 0.2, 0.3])}, "pick")
    assert candidate.scene_config["cube_pos"][:2] != [0.1, 0.2]


# ---------------------------------------------------------------------------
# Records without positions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scene", [{}, {"seed": 3}, {"objects": [{"name": "cup", "pos": [0, 0, 0]}]}])
def test_scene_without_positions_is_an_error_not_a_copy(scene):
    with pytest.raises(MutationError, match="no object positions"):
        PosePerturbation().generate(scene, INSTRUCTION)


def test_cycle_says_why_a_trace_without_positions_gave_no_candidates(tmp_path, capsys):
    class NoSim(FakeLiberoEnv):
        sim = property(lambda self: None, lambda self, value: None)

        def _forward(self):
            pass

    mem = EvalMemory(db_path=str(tmp_path / "eval.db"), memory_dir=str(tmp_path / "traces"))
    record_failures(mem, NoSim())
    mem.close()
    assert main(["--memory-dir", str(tmp_path), "run"]) == 0
    assert "PosePerturbation on trace" in (out := capsys.readouterr().out)
    assert "no object positions" in out


# ---------------------------------------------------------------------------
# Loading the changed scene
# ---------------------------------------------------------------------------


def candidate_with(scene_config, mutation="PosePerturbation"):
    return CandidateTask.new("trace-0", "libero_spatial", INSTRUCTION, scene_config, mutation, {})


def judge(env, candidate):
    """Run the solvability gate the way `promote --real-eval libero` does."""
    pipeline = PromotionPipeline(gates=[SolvabilityGate()], run_inline=True, plan=TrialPlan(looks=(1,)))
    return pipeline.run(candidate, eval_fn=eval_fn_for(env, []), model_ids=["m"])


def test_scene_that_stays_in_place_is_scored(scene):
    status, evidence = judge(FakeLiberoEnv(succeed_at=SETTLE_STEPS + 2), candidate_with(scene))
    assert status == "promoted" and evidence["SolvabilityGate"]["best_sr"] == 1.0


@pytest.mark.parametrize(("position", "blocked"), [([0.45, 0.02, 0.90], None), ([0.05, 0.02, 0.90], (0.03, 0.02, 0.10))])
def test_scene_that_falls_or_overlaps_furniture_is_rejected(scene, position, blocked):
    scene["plate_1_pos"] = position
    status, evidence = judge(FakeLiberoEnv(blocked=blocked), candidate_with(scene))
    assert status == "rejected"
    assert "plate_1" in evidence["SolvabilityGate"]["invalid_scene"]


def test_object_that_leans_over_is_rejected_but_turning_is_not(scene):
    env = resting_env()
    half = math.radians(40) / 2
    env.quat("plate_1")[:] = [math.cos(half), 0.0, 0.0, math.sin(half)]
    check_scene_settled(env, scene)
    env.quat("plate_1")[:] = [math.cos(half), math.sin(half), 0.0, 0.0]
    with pytest.raises(InvalidSceneError, match="plate_1 leaning 40 degrees"):
        check_scene_settled(env, scene)


def test_scene_recorded_in_mid_air_is_rejected_with_a_hint():
    in_mid_air = capture_scene_config(FakeLiberoEnv())
    status, evidence = judge(FakeLiberoEnv(), candidate_with(in_mid_air))
    assert status == "rejected"
    assert "before they had come to rest" in evidence["SolvabilityGate"]["invalid_scene"]


def test_changes_the_simulator_cannot_load_are_not_scored(scene):
    unknown = candidate_with({**scene, "teapot_1_pos": [0.0, 0.0, 0.9]})
    distractor = DistractorAdd(counts=[1]).generate(scene, INSTRUCTION, benchmark="libero_spatial")[0]
    material = MaterialSwap().generate(scene, INSTRUCTION, benchmark="libero_spatial")[0]
    for candidate, reason in [(unknown, "teapot_1_pos"), (distractor, "distractor"), (material, "material")]:
        status, evidence = judge(FakeLiberoEnv(succeed_at=1), candidate)
        assert status == "deferred"
        assert reason in evidence["SolvabilityGate"]["error"]


def test_unknown_instruction_does_not_fall_back_to_another_task(monkeypatch):
    class Suite:
        n_tasks = 1

        def get_task(self, i):
            return SimpleNamespace(language="open the drawer")

    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_goal": Suite})
    monkeypatch.setitem(sys.modules, "libero", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "libero.libero", SimpleNamespace(benchmark=benchmark))
    assert _resolve_libero_task("libero_goal", "Open the drawer")[1].language == "open the drawer"
    with pytest.raises(ReplayError, match="First, open the drawer"):
        _resolve_libero_task("libero_goal", "First, open the drawer")
