"""RoboCasa365 through vla-evaluation-harness, with stand-ins for both (tests/fake_vla_eval.py, tests/fake_robocasa.py).

tests/test_harness_robocasa_real.py runs the real harness, still with the stand-in for RoboCasa.
"""

import importlib
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

import tests.fake_vla_eval as fake
from sepa_eval.__main__ import main
from sepa_eval.harness.config import (
    LIBERO_IMAGE,
    ROBOCASA,
    ROBOCASA_CLASS,
    ROBOCASA_IMAGE,
    ROBOCASA_SUITES,
    benchmark_entry,
    eval_config,
    scene_entry,
    scenes_config,
)
from sepa_eval.harness.runner import run_harness
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import CandidateTask
from sepa_eval.replay import KITCHEN_KEY, InvalidSceneError, ReplayError, capture_kitchen, reset_kitchen
from tests import fake_robocasa
from tests.test_harness import (  # noqa: F401  # fixtures
    COMMAND,
    make_eval_fn,
    make_scene,
    memory,
    runs_started,
    vla_eval_on_path,
)

TASK = "PickPlaceCounterToCabinet"
INSTRUCTION = "Pick the lemon from the counter and place it in the cabinet."
FORWARD, NOTHING = {"actions": [1.0] + [0.0] * 11}, {"actions": [0.0] * 12}


def make_kitchen_scene(xy=(1.0, -0.1), task=TASK, seed=5, split="pretrain") -> CandidateTask:
    """The kitchen of *seed* with the object somewhere else."""
    env = fake_robocasa.make(task=task)
    reset_kitchen(env, seed)
    config = capture_kitchen(env, task, seed, split)
    config["obj_pos"] = [*xy, config["obj_pos"][2]]
    return CandidateTask.new("seed", ROBOCASA, INSTRUCTION, config, "PosePerturbation", {})


# --- the benchmark class, as the harness drives it -------------------------------------------------------------------


@pytest.fixture
def benchmark_class(monkeypatch):
    for name, module in fake.modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    module, _, name = ROBOCASA_CLASS.partition(":")
    monkeypatch.delitem(sys.modules, module, raising=False)
    yield getattr(importlib.import_module(module), name)
    sys.modules.pop(module, None)


def seen(benchmark, obs, task):
    return fake_robocasa.seen_at(benchmark.make_obs(obs, task)["images"]["video.robot0_agentview_left"])


def test_without_scenes_it_is_the_harness_benchmark(benchmark_class):
    ours, theirs = benchmark_class(tasks=[TASK], seed=3), fake.RoboCasa365Benchmark(tasks=[TASK], seed=3)
    assert ours.get_tasks() == theirs.get_tasks()
    assert ours.get_metadata() == theirs.get_metadata()
    task = {**ours.get_tasks()[0], "episode_idx": 2}
    observations = [b.make_obs(b.reset(task), task) for b in (ours, theirs)]
    assert str(observations[0]) == str(observations[1])

    result = ours.get_step_result(ours.step(NOTHING))
    assert result["success"] is False
    kitchen = result["sepa_start_scene"][KITCHEN_KEY]
    assert (kitchen["task"], kitchen["split"], kitchen["seed"]) == (TASK, "pretrain", 5)
    assert result["sepa_instruction"] == observations[1]["task_description"]


def test_scene_moves_the_object_and_only_the_robot_differs_between_runs(benchmark_class):
    scene = make_kitchen_scene()
    benchmark = benchmark_class(scenes=[scene_entry(scene)], first_episode=20)
    (task,) = benchmark.get_tasks()
    robots, starts = [], []
    for episode in (0, 1, 0):
        obs = benchmark.reset({**task, "episode_idx": episode})
        assert seen(benchmark, obs, task) == pytest.approx([1.0, -0.1], abs=0.01)
        # The model gets the scene's instruction, not the name that tells scenes apart.
        assert benchmark.make_obs(obs, task)["task_description"] == INSTRUCTION
        robots.append(obs["state.base_position"].tolist())
        starts.append(benchmark.get_step_result(benchmark.step(NOTHING))["sepa_start_scene"])
    assert robots[0] == robots[2] != robots[1]
    assert starts[0][KITCHEN_KEY] == starts[1][KITCHEN_KEY] == scene.scene_config[KITCHEN_KEY]
    assert starts[0]["obj_pos"] == pytest.approx(scene.scene_config["obj_pos"])


def test_scenes_of_several_tasks_run_side_by_side(benchmark_class):
    scenes = [scene_entry(make_kitchen_scene(task=t)) for t in (TASK, "KettleBoiling", TASK)]
    benchmark = benchmark_class(scenes=scenes)
    tasks = benchmark.get_tasks()
    assert [t["env_name"] for t in tasks] == [TASK, "KettleBoiling", TASK]
    assert [t["scene_id"] for t in tasks] == [s["scene_id"] for s in scenes]
    assert len({t["name"] for t in tasks}) == 3
    assert benchmark.get_metadata()["max_steps"] == 60  # step limits belong to the tasks, not to the scenes' names
    assert benchmark.get_tasks() == tasks


def test_scene_that_falls_apart_ends_at_once_and_says_so(benchmark_class):
    bad, good = make_kitchen_scene(xy=(1.0, -0.9)), make_kitchen_scene()
    benchmark = benchmark_class(scenes=[scene_entry(bad), scene_entry(good)])
    benchmark.reset(benchmark.get_tasks()[0])
    step = benchmark.step(FORWARD)
    assert benchmark.check_done(step)
    result = benchmark.get_step_result(step)
    assert result["success"] is False
    assert "obj by" in result["sepa_invalid_scene"]

    benchmark.reset(benchmark.get_tasks()[1])
    step = benchmark.step(FORWARD)
    assert not benchmark.check_done(step)
    assert "sepa_invalid_scene" not in benchmark.get_step_result(step)


def test_episode_ends_with_the_first_success_the_harness_credits(benchmark_class):
    benchmark = benchmark_class(tasks=[TASK])
    benchmark.reset(benchmark.get_tasks()[0])
    steps = 1
    while not benchmark.check_done(result := benchmark.step(FORWARD)):
        steps += 1
    assert (steps, benchmark.get_step_result(result)["success"]) == (16, True)
    rows = benchmark._recorder.rows
    assert [row["step"] for row in rows] == list(range(16))
    assert rows[-1]["success"] is True
    assert rows[0]["action"] == FORWARD["actions"]
    assert len(rows[0]["state"]) == 5  # every state the model saw, in one list


def test_scenes_that_cannot_share_a_run_are_refused(benchmark_class):
    scenes = [scene_entry(make_kitchen_scene()), scene_entry(make_kitchen_scene(split="target"))]
    with pytest.raises(ReplayError, match="one kitchen split"):
        benchmark_class(scenes=scenes)
    with pytest.raises(ReplayError, match="which kitchen"):
        benchmark_class(scenes=[scene_entry(make_scene())])


# --- config ----------------------------------------------------------------------------------------------------------


def test_config_runs_robocasa_in_its_own_image():
    config = eval_config([benchmark_entry("robocasa365_pick_place", 80, first_episode=20)])
    assert config["docker"]["image"] == ROBOCASA_IMAGE
    (entry,) = config["benchmarks"]
    assert (entry["benchmark"], entry["action_dim"]) == (ROBOCASA_CLASS, 12)
    assert entry["params"]["tasks"] == ROBOCASA_SUITES["robocasa365_pick_place"]
    assert set(entry["params"]["tasks"]) < set(ROBOCASA_SUITES["robocasa365_atomic"])
    assert (entry["params"]["first_episode"], entry["params"]["split"], entry["params"]["seed"]) == (20, "pretrain", 0)
    assert "tasks" not in benchmark_entry("robocasa365", 50)["params"]  # all 50
    assert eval_config([benchmark_entry("libero_goal", 1)])["docker"]["image"] == LIBERO_IMAGE
    own = {"docker": {"image": "example.org/mine"}}
    assert eval_config([entry], own)["docker"]["image"] == "example.org/mine"
    with pytest.raises(ValueError, match="there are robocasa365, "):
        benchmark_entry("robocasa365_cooking", 1)


def test_scenes_are_sorted_by_kitchen_split():
    scenes = [make_kitchen_scene(), make_kitchen_scene(split="target"), make_kitchen_scene()]
    entries = scenes_config(scenes, 5)["benchmarks"]
    assert (
        [(e["subname"], e["params"]["split"], len(e["params"]["scenes"])) for e in entries]
        == [("robocasa365", "pretrain", 2), ("robocasa365_target", "target", 1)]
    )
    with pytest.raises(ValueError, match="cannot share"):
        scenes_config([make_kitchen_scene(), make_scene()], 5)


# --- running and reading back ----------------------------------------------------------------------------------------


def test_scene_rates_and_a_bad_scene(make_eval_fn, tmp_path):  # noqa: F811
    good, bad = make_kitchen_scene(), make_kitchen_scene(xy=(1.0, -0.9))
    eval_fn = make_eval_fn(shards=2)
    eval_fn.announce([good, bad, make_scene()])  # LIBERO's needs another container, and waits
    assert eval_fn(good, "strong", 4) == 1.0
    with pytest.raises(InvalidSceneError, match="did not stay"):
        eval_fn(bad, "strong", 4)
    assert runs_started(tmp_path) == 1
    assert eval_fn(good, "weak", 4) == 0.0


def test_results_of_the_harness_own_benchmark_can_be_read(tmp_path):
    entry = benchmark_entry("robocasa365_pick_place", 2)
    entry["benchmark"] = "vla_eval.benchmarks.robocasa365.benchmark:RoboCasa365Benchmark"
    entry["params"]["tasks"] = [TASK]
    episodes = run_harness([entry], "ws://strong", tmp_path, docker=False, command=COMMAND)
    assert [(e.task_name, e.episode, e.success, e.start_scene) for e in episodes] == [
        (f"robocasa365/{TASK}", 0, True, {}),
        (f"robocasa365/{TASK}", 1, True, {}),
    ]


# --- command line ----------------------------------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_whole_loop_then_scenes_out_and_results_back_in(tmp_path, vla_eval_on_path, capsys):  # noqa: F811
    store = tmp_path / "mem"
    options = ["--models", "strong=ws://strong,lost=ws://lost", "--harness-no-docker", "--gate-trials", "20"]
    options += ["--suite", "robocasa365_pick_place"]
    assert main(["--memory-dir", str(store), "run", "--real-eval", "harness", *options]) == 0
    printed = capsys.readouterr().out
    assert " promoted" in printed and " 0 promoted" not in printed

    memory = EvalMemory(str(store / "eval.db"), str(store / "traces"))  # noqa: F811
    traces = memory.query("SELECT DISTINCT benchmark, task_id FROM traces")
    assert (
        {(t["benchmark"], t["task_id"]) for t in traces}
        == {(ROBOCASA, f"{ROBOCASA}/{task}") for task in ROBOCASA_SUITES["robocasa365_pick_place"]}
    )
    promoted = memory.query("SELECT * FROM tasks WHERE promotion_status = 'promoted'")
    assert all(row["instruction"].startswith("Pick the ") for row in promoted)
    assert all(KITCHEN_KEY in json.loads(row["scene_config"]) for row in promoted)
    libero = make_scene()
    memory.record_candidate_task(libero)
    memory.update_task_promotion_status(libero.task_id, "promoted")
    memory.close()

    out = str(tmp_path / "scenes.yaml")
    export = ["--memory-dir", str(store), "export-scenes", "--output", out, "--episodes", "2"]
    assert main(export) == 1
    assert "--benchmark robocasa365" in capsys.readouterr().err
    assert main([*export, "--benchmark", "robocasa365"]) == 0
    benchmarks = yaml.safe_load(Path(out).read_text())["benchmarks"]
    assert len(benchmarks[0]["params"]["scenes"]) == len(promoted)
    run_harness(benchmarks, "ws://weak", tmp_path / "x", docker=False)
    (aggregate,) = tmp_path.glob("x/*/export/*_aggregate.json")
    assert main(["--memory-dir", str(store), "import-harness", str(aggregate), "--model", "other-policy"]) == 0
    assert f"of {2 * len(promoted)} runs succeeded, over {len(promoted)} task(s)" in capsys.readouterr().out
