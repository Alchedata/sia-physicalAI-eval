"""SEPA-Eval on top of vla-evaluation-harness, against tests/fake_vla_eval.py.

tests/test_harness_real.py runs the real harness.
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
from sepa_eval.harness.config import BENCHMARK_CLASS, benchmark_entry, eval_config, scene_entry, scenes_config
from sepa_eval.harness.results import read_aggregate
from sepa_eval.harness.runner import HarnessError, HarnessEvalFn, run_harness
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import CandidateTask
from sepa_eval.mutation.pose_perturbation import PosePerturbation
from sepa_eval.replay import InvalidSceneError, ReplayError, capture_scene_config
from tests.fake_libero import resting_env

COMMAND = (sys.executable, str(Path(fake.__file__)))
SERVERS = {"strong": "ws://strong:8000", "weak": "ws://weak:8000"}
BOWL, COOKIES = fake.TASKS


def make_scene(bowl_xy=(0.2, -0.05), instruction=BOWL, **extra) -> CandidateTask:
    """The usual scene with the bowl somewhere else."""
    config = {**capture_scene_config(resting_env()), "libero_task_id": 0, **extra}
    config["akita_black_bowl_1_pos"] = [*bowl_xy, config["akita_black_bowl_1_pos"][2]]
    return CandidateTask.new("seed", "libero_spatial", instruction, config, "PosePerturbation", {})


@pytest.fixture
def memory(tmp_path):
    memory = EvalMemory(str(tmp_path / "eval.db"), str(tmp_path / "traces"))
    yield memory
    memory.close()


@pytest.fixture
def make_eval_fn(tmp_path):
    def make(memory=None, **options):
        options = {"work_dir": tmp_path / "harness", "docker": False, "command": COMMAND, **options}
        return HarnessEvalFn(SERVERS, suite="libero_spatial", memory=memory, **options)

    return make


def runs_started(tmp_path) -> int:
    return len(list((tmp_path / "harness").iterdir()))


# --- the benchmark class, as the harness drives it -------------------------------------------------------------------


@pytest.fixture
def benchmark_class(monkeypatch):
    for name, module in fake.modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "sepa_eval.harness.benchmark", raising=False)
    module, _, name = BENCHMARK_CLASS.partition(":")
    yield getattr(importlib.import_module(module), name)
    sys.modules.pop(module, None)


def test_without_scenes_it_is_the_harness_benchmark(benchmark_class):
    ours, theirs = benchmark_class(suite="libero_spatial"), fake.LIBEROBenchmark(suite="libero_spatial")
    assert [t["name"] for t in ours.get_tasks()] == [t["name"] for t in theirs.get_tasks()] == fake.TASKS
    task = {**ours.get_tasks()[1], "episode_idx": 3}
    ours.reset(task)
    theirs.reset({**theirs.get_tasks()[1], "episode_idx": 3})
    assert ours._env.state.tolist() == theirs._env.state.tolist()
    result = ours.get_step_result(ours.step({"actions": [1.0] + [0.0] * 6}))
    assert result["success"] is True
    assert result["sepa_start_scene"]["libero_task_id"] == 1
    assert result["sepa_start_scene"]["plate_1_pos"] == pytest.approx([0.05, 0.02, 0.90])


def test_scene_moves_the_object_and_keeps_the_rest_of_the_start_state(benchmark_class):
    benchmark = benchmark_class(scenes=[scene_entry(make_scene())], first_episode=20)
    (task,) = benchmark.get_tasks()
    obs = benchmark.reset({**task, "episode_idx": 2})
    assert obs["akita_black_bowl_1_pos"] == pytest.approx([0.2, -0.05, 0.97])
    assert obs["plate_1_pos"] == pytest.approx([0.05, 0.02, 0.90])
    assert benchmark._env.state[1] == pytest.approx(0.022)  # start state 22
    assert benchmark.make_obs(obs, task)["task_description"] == BOWL
    # the suite reads its own start states again afterwards
    assert benchmark._task_suite.get_task_init_states(0).shape[0] == 50


def test_scenes_of_one_task_get_different_names(benchmark_class):
    scenes = [scene_entry(make_scene()), scene_entry(make_scene())]
    tasks = benchmark_class(scenes=scenes).get_tasks()
    assert len({t["name"] for t in tasks}) == 2
    assert [t["scene_id"] for t in tasks] == [s["scene_id"] for s in scenes]


def test_scene_finds_its_task_by_number_or_by_instruction(benchmark_class):
    reworded = scene_entry(make_scene(instruction="place the bowl onto the plate"))
    (task,) = benchmark_class(scenes=[reworded]).get_tasks()
    assert (task["task_id"], task["instruction"]) == (0, "place the bowl onto the plate")

    del reworded["scene_config"]["libero_task_id"]
    with pytest.raises(ReplayError, match="fits 0 tasks"):
        benchmark_class(scenes=[reworded]).get_tasks()
    by_name = scene_entry(make_scene(instruction=COOKIES))
    del by_name["scene_config"]["libero_task_id"]
    assert benchmark_class(scenes=[by_name]).get_tasks()[0]["task_id"] == 1


def test_scene_that_falls_apart_ends_at_once_and_says_so(benchmark_class):
    benchmark = benchmark_class(scenes=[scene_entry(make_scene(bowl_xy=(0.9, 0.0)))])
    benchmark.reset(benchmark.get_tasks()[0])
    step = benchmark.step({"actions": [1.0] + [0.0] * 6})
    assert benchmark.check_done(step)
    result = benchmark.get_step_result(step)
    assert result["success"] is False
    assert "akita_black_bowl_1" in result["sepa_invalid_scene"]


def test_scene_is_refused_if_the_harness_stops_reading_start_states_as_expected(benchmark_class, monkeypatch):
    monkeypatch.setattr(fake.LIBEROBenchmark, "reset", lambda self, task: {})
    benchmark = benchmark_class(scenes=[scene_entry(make_scene())])
    with pytest.raises(ReplayError, match="no longer reads start states"):
        benchmark.reset(benchmark.get_tasks()[0])


# --- config ----------------------------------------------------------------------------------------------------------


def test_config_mounts_the_package_and_keeps_your_settings():
    base = {"render": "cpu", "docker": {"gpus": "0", "env": ["A=1"]}, "benchmarks": [{"benchmark": "x"}]}
    config = eval_config([benchmark_entry("libero_goal", 20)], base)
    assert config["render"] == "cpu"
    assert config["docker"]["gpus"] == "0"
    assert config["docker"]["env"] == ["A=1", "PYTHONPATH=/opt/sepa_eval"]
    (volume,) = config["docker"]["volumes"]
    package, target, mode = volume.split(":")
    assert (Path(package) / "harness" / "benchmark.py").is_file()
    assert (target, mode) == ("/opt/sepa_eval/sepa_eval", "ro")
    assert [b["params"]["suite"] for b in config["benchmarks"]] == ["libero_goal"]
    assert base["docker"] == {"gpus": "0", "env": ["A=1"]}


def test_config_refuses_more_runs_than_libero_has_start_states():
    benchmark_entry("libero_goal", 30, first_episode=20)
    with pytest.raises(ValueError, match="50 start states"):
        benchmark_entry("libero_goal", 31, first_episode=20)


def test_scenes_of_two_suites_become_two_benchmarks():
    other = make_scene()
    other.benchmark = "libero_goal"
    entries = scenes_config([make_scene(), other, make_scene()], episodes=5)["benchmarks"]
    assert [(e["subname"], len(e["params"]["scenes"])) for e in entries] == [("libero_spatial", 2), ("libero_goal", 1)]


# --- running and reading back ----------------------------------------------------------------------------------------


def test_base_suite_is_recorded_as_traces_that_can_be_mutated(make_eval_fn, memory):
    eval_fn = make_eval_fn(memory)
    assert eval_fn(model_id="strong", n_trials=4) == 1.0
    rows = memory.query("SELECT * FROM traces")
    assert len(rows) == 8
    trace = memory.load_trace_file(memory.resolve_trace_path(rows[0]))
    assert trace.identity.task_instruction in fake.TASKS
    assert trace.rollout.success and trace.rollout.episode_length == len(trace.rollout.actions) == 1
    assert len(trace.rollout.observations[0]["robot_state"]) == 8
    candidates = PosePerturbation().generate(
        trace.scene.scene_config, trace.identity.task_instruction, trace.identity.trace_id, trace.identity.benchmark
    )
    assert candidates
    rates = memory.query("SELECT task_id, success_rate, n_trials FROM model_task_results ORDER BY task_id")
    assert [tuple(dict(r).values()) for r in rates] == [("libero_spatial/0", 1.0, 4), ("libero_spatial/1", 1.0, 4)]


def test_scene_rates_come_from_the_harness_and_runs_are_reused(make_eval_fn, tmp_path):
    eval_fn, scene = make_eval_fn(), make_scene()
    assert eval_fn(scene, "strong", 4) == 1.0
    assert eval_fn(scene, "weak", 4) == 0.0
    assert runs_started(tmp_path) == 2
    assert eval_fn(scene, "weak", 4) == 0.0
    assert runs_started(tmp_path) == 2
    assert eval_fn(scene, "weak", 3, first_trial=4) == 0.0
    assert runs_started(tmp_path) == 3
    newest = max((tmp_path / "harness").iterdir(), key=lambda p: p.stat().st_mtime_ns)
    (entry,) = yaml.safe_load((newest / "config.yaml").read_text())["benchmarks"]
    assert (entry["episodes_per_task"], entry["params"]["first_episode"]) == (3, 4)


def test_announced_scenes_run_together_and_a_bad_one_only_rejects_itself(make_eval_fn, tmp_path):
    good, bad, unsupported = make_scene(), make_scene(bowl_xy=(0.9, 0.0)), make_scene(distractors=[{"id": 0}])
    eval_fn = make_eval_fn(shards=2)
    eval_fn.announce([bad, good, unsupported])
    with pytest.raises(InvalidSceneError, match="did not stay"):
        eval_fn(bad, "strong", 4)
    assert eval_fn(good, "strong", 4) == 1.0
    with pytest.raises(ReplayError, match="DistractorAdd"):
        eval_fn(unsupported, "strong", 4)
    with pytest.raises(InvalidSceneError):
        eval_fn(bad, "weak", 4)
    assert runs_started(tmp_path) == 1


def test_a_scene_that_breaks_the_batch_does_not_take_the_others_down(make_eval_fn):
    good, unknown = make_scene(), make_scene(libero_task_id=99)
    eval_fn = make_eval_fn()
    eval_fn.announce([good, unknown])
    assert eval_fn(good, "strong", 3) == 1.0
    with pytest.raises(HarnessError, match="fits 0 tasks"):
        eval_fn(unknown, "strong", 3)


def test_crashed_episodes_are_not_failures_of_the_model(make_eval_fn, memory, tmp_path):
    scene = make_scene()
    scene.scene_config["ghost_pos"] = [0.0, 0.0, 0.9]
    with pytest.raises(HarnessError, match=r"0 of 2 episodes finished; env_start: .*ghost_pos: no such object"):
        make_eval_fn(memory)(scene, "strong", 2)
    assert memory.query("SELECT * FROM model_task_results") == []
    (aggregate,) = tmp_path.glob("harness/*/export/*_aggregate.json")
    assert json.loads(aggregate.read_text())["tasks"][0]["mean_success"] == 0  # what the harness itself reports


def test_harness_that_fails_or_is_missing_is_reported(make_eval_fn):
    with pytest.raises(HarnessError, match="Docker image not found"):
        make_eval_fn(docker=True)(make_scene(), "strong", 1)
    with pytest.raises(HarnessError, match=r"sepa-eval\[harness\]"):
        make_eval_fn(command=("no-such-vla-eval",))(make_scene(), "strong", 1)
    with pytest.raises(HarnessError, match="No model server"):
        make_eval_fn()(make_scene(), "other", 1)


def test_incomplete_or_foreign_results_are_refused(tmp_path):
    path = tmp_path / "x_aggregate.json"
    body = {"benchmark": "x", "harness_version": "0.11.0", "tasks": [], "config": {}}
    path.write_text(json.dumps({**body, "partial": True}))
    with pytest.raises(ValueError, match="incomplete"):
        read_aggregate(path)
    path.write_text(json.dumps({"tasks": []}))
    with pytest.raises(ValueError, match="not an aggregate result"):
        read_aggregate(path)
    path.write_text(json.dumps({**body, "tasks": [{"task": "t", "episodes": [{"episode_id": 0, "metrics": {}}]}]}))
    with pytest.raises(ValueError, match="LIBERO and RoboCasa365 can be read"):
        read_aggregate(path)


# --- command line ----------------------------------------------------------------------------------------------------


@pytest.fixture
def vla_eval_on_path(tmp_path, monkeypatch):
    script = tmp_path / "bin" / "vla-eval"
    script.parent.mkdir()
    script.write_text(f'#!/bin/sh\nexec "{COMMAND[0]}" "{COMMAND[1]}" "$@"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_whole_loop_then_scenes_out_and_results_back_in(tmp_path, vla_eval_on_path, capsys):
    store = str(tmp_path / "mem")
    models = ",".join(f"{m}={url}" for m, url in SERVERS.items())
    (tmp_path / "mem").mkdir()
    memory = EvalMemory(os.path.join(store, "eval.db"), os.path.join(store, "traces"))
    moved = make_scene()
    memory.record_candidate_task(moved)
    memory.close()

    options = ["--real-eval", "harness", "--models", models, "--harness-no-docker", "--gate-trials", "20"]
    assert main(["--memory-dir", store, "promote", *options]) == 0
    assert "promoted: 1" in capsys.readouterr().out

    out = str(tmp_path / "scenes.yaml")
    assert main(["--memory-dir", store, "export-scenes", "--output", out, "--episodes", "5"]) == 0
    benchmarks = yaml.safe_load(Path(out).read_text())["benchmarks"]
    episodes = run_harness(benchmarks, SERVERS["weak"], tmp_path / "x", docker=False)
    assert [e.scene_id for e in episodes] == [moved.task_id] * 5

    (aggregate,) = tmp_path.glob("x/*/export/*_aggregate.json")
    assert main(["--memory-dir", store, "import-harness", str(aggregate), "--model", "other-policy"]) == 0
    assert "0 of 5 runs succeeded" in capsys.readouterr().out
    assert main(["--memory-dir", store, "report", "--output", str(tmp_path / "r.md")]) == 0
    assert "other-policy" in (tmp_path / "r.md").read_text()


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_undecided_scene_goes_on_with_the_next_start_state(tmp_path, vla_eval_on_path, capsys):
    store = tmp_path / "mem"
    store.mkdir()
    memory = EvalMemory(str(store / "eval.db"), str(store / "traces"))
    memory.record_candidate_task(make_scene())
    memory.close()
    options = ["--real-eval", "harness", "--harness-no-docker"]
    options += ["--models", ",".join(f"{m}={url}" for m, url in SERVERS.items())]

    assert main(["--memory-dir", str(store), "promote", *options, "--gate-trials", "3"]) == 0
    assert "undecided: 1" in capsys.readouterr().out
    seen = set((store / "harness").iterdir())
    again = ["--status", "undecided", "--gate-trials", "20"]
    assert main(["--memory-dir", str(store), "promote", *options, *again]) == 0
    assert "promoted: 1" in capsys.readouterr().out
    for run in set((store / "harness").iterdir()) - seen:
        (entry,) = yaml.safe_load((run / "config.yaml").read_text())["benchmarks"]
        assert (entry["params"]["first_episode"], entry["episodes_per_task"]) == (3, 17)


@pytest.mark.skipif(os.name == "nt", reason="uses a shell script")
def test_run_mines_and_mutates_what_the_harness_recorded(tmp_path, vla_eval_on_path, capsys):
    store = str(tmp_path / "mem")
    options = ["--models", "strong=ws://strong,lost=ws://lost", "--harness-no-docker", "--gate-trials", "20"]
    options += ["--suite", "libero_spatial"]
    assert main(["--memory-dir", store, "run", "--real-eval", "harness", *options]) == 0
    printed = capsys.readouterr().out
    # nine moved scenes; distractor and material scenes cannot be loaded and are deferred
    assert "15 generated, 9 promoted" in printed
    assert runs_started(tmp_path / "mem") == 4  # base suite and one batch of scenes, for each model


def test_models_need_a_server_each(tmp_path):
    with pytest.raises(SystemExit, match="one server per model"):
        main(["--memory-dir", str(tmp_path / "m"), "promote", "--real-eval", "harness", "--models", "a=ws://x,b"])
