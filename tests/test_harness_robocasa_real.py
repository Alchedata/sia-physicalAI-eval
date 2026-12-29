"""RoboCasa365 scenes on the real vla-evaluation-harness 0.11.0, with its real RoboCasa365 benchmark class.

RoboCasa and the policies are stand-ins (tests/fake_robocasa_package, tests/fake_robocasa.py): no kitchen is simulated.
Skipped unless the harness is installed, see tests/test_harness_real.py.
"""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

pytest.importorskip("vla_eval")

from sepa_eval.harness.config import benchmark_entry, scenes_config
from sepa_eval.harness.runner import HarnessError, HarnessEvalFn, run_harness
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.replay import KITCHEN_KEY, InvalidSceneError
from tests.test_harness import runs_started
from tests.test_harness_real import VLA_EVAL, model_servers
from tests.test_harness_robocasa import INSTRUCTION, TASK, make_kitchen_scene

FAKES = Path(__file__).resolve().parent / "fake_robocasa_package"


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    with model_servers(FAKES / "model_server.py", ("strong", "weak"), tmp_path_factory.mktemp("servers")) as urls:
        yield urls


@pytest.fixture
def make_eval_fn(servers, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(FAKES))

    def make(memory=None, **options):
        options = {"work_dir": tmp_path / "harness", "docker": False, "command": (VLA_EVAL,), **options}
        return HarnessEvalFn(servers, memory=memory, **options)

    return make


def test_suite_is_recorded_with_kitchens_instructions_and_steps(make_eval_fn, tmp_path):
    memory = EvalMemory(str(tmp_path / "eval.db"), str(tmp_path / "traces"))
    assert make_eval_fn(memory)(model_id="weak", n_trials=2) == 1.0
    rows = memory.query("SELECT * FROM traces WHERE task_id = ?", (f"robocasa365/{TASK}",))
    traces = [memory.load_trace_file(memory.resolve_trace_path(row)) for row in rows]
    assert len(memory.query("SELECT * FROM traces")) == 12
    memory.close()
    assert sorted(t.scene.scene_config[KITCHEN_KEY]["seed"] for t in traces) == [0, 1]
    for trace in traces:
        kitchen = trace.scene.scene_config[KITCHEN_KEY]
        assert f"Pick the {kitchen['objects']['obj'].split('/')[1]} " in trace.identity.task_instruction
        assert trace.rollout.episode_length == len(trace.rollout.actions) == 16  # the first check for success
        assert trace.rollout.actions[0] == [1.0] + [0.0] * 11
        assert len(trace.rollout.observations[-1]["robot_state"]) == 16


def test_moved_scene_tells_the_policies_apart(make_eval_fn, tmp_path):
    good, bad = make_kitchen_scene(), make_kitchen_scene(xy=(1.0, -0.9))
    eval_fn = make_eval_fn(shards=2)
    eval_fn.announce([good, bad])
    assert eval_fn(good, "strong", 4) == 1.0
    with pytest.raises(InvalidSceneError, match="did not stay"):
        eval_fn(bad, "strong", 4)
    assert runs_started(tmp_path) == 1
    assert eval_fn(good, "weak", 2) == 0.0
    assert eval_fn(good, "weak", 1, first_trial=2) == 0.0


def test_results_look_the_same_as_from_the_harness_own_benchmark(servers, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(FAKES))
    results = []
    for benchmark in (None, "vla_eval.benchmarks.robocasa365.benchmark:RoboCasa365Benchmark"):
        entry = benchmark_entry("robocasa365", 2)
        entry["benchmark"] = benchmark or entry["benchmark"]
        episodes = run_harness([entry], servers["weak"], tmp_path, docker=False, command=(VLA_EVAL,))
        results.append([(e.task_name, e.episode, e.success) for e in episodes])
    assert results[0] == results[1]
    assert len(results[0]) == 16


def test_other_kitchen_than_recorded_is_reported_and_not_scored(make_eval_fn):
    scene = make_kitchen_scene()
    scene.scene_config[KITCHEN_KEY]["layout"] += 1
    with pytest.raises(HarnessError, match=r"0 of 1 episodes finished; env_start: .*builds another kitchen"):
        make_eval_fn()(scene, "strong", 1)


def test_exported_config_is_valid_for_the_harness(tmp_path):
    from vla_eval.cli.config_loader import load_config
    from vla_eval.config import EvalConfig

    path = tmp_path / "scenes.yaml"
    scene = make_kitchen_scene()
    path.write_text(yaml.safe_dump(scenes_config([scene], 5)))
    entry = EvalConfig.from_dict(load_config(str(path))["benchmarks"][0])
    assert entry.episodes_per_task == 5
    (written,) = entry.params["scenes"]
    assert written["instruction"] == INSTRUCTION
    assert written["scene_config"] == scene.scene_config


def test_check_script_for_the_real_robocasa_runs_through(tmp_path):
    """docs_analysis/scripts/robocasa_check.py, which is meant for RoboCasa itself, on the stand-in."""
    root = Path(__file__).resolve().parents[1]
    script = root / "docs_analysis" / "scripts" / "robocasa_check.py"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(FAKES)])}
    command = [sys.executable, str(script), "--out", str(tmp_path), "--kitchens", "1"]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    kitchens = json.loads((tmp_path / "result.json").read_text())["kitchens"]
    assert len(kitchens) == 6
    for kitchen in kitchens:
        assert "error" not in kitchen
        for reload in (kitchen["reload"], kitchen["other_process"]):
            assert (reload["shift"], reload["turn_deg"]) == pytest.approx((0, 0), abs=1e-4)
        assert kitchen["robot_same_again"] == 0 < kitchen["robot_moved_by"]
        assert any("drift" in move for move in kitchen["moves"])
        assert kitchen["benchmark_class"]["instruction_kept"]
        assert (tmp_path / f"{kitchen['task']}.png").is_file()
    assert len(zipfile.ZipFile(tmp_path / "results.zip").namelist()) == 8
    assert "ERROR" not in (tmp_path / "summary.txt").read_text()
