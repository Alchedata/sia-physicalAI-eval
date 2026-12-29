"""SEPA-Eval against the real vla-evaluation-harness 0.11.0: its command line, orchestrator, model server, recording,
and export.  LIBERO, the policies, and Docker are stand-ins (tests/fake_libero_package).  RoboCasa365 has its own file,
tests/test_harness_robocasa_real.py.

Skipped unless the harness is installed: ``pip install -e ".[dev,harness]"``, Python 3.11 or newer.
"""

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
import yaml

pytest.importorskip("vla_eval")

import sepa_eval
from sepa_eval.__main__ import main
from sepa_eval.harness.config import benchmark_entry, scene_entry
from sepa_eval.harness.results import read_aggregate
from sepa_eval.harness.runner import HarnessError, HarnessEvalFn, run_harness
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.replay import InvalidSceneError
from tests.test_harness import make_scene, runs_started

FAKES = Path(__file__).resolve().parent / "fake_libero_package"
VLA_EVAL = str(Path(sys.executable).with_name("vla-eval"))


@contextlib.contextmanager
def model_servers(script: Path, kinds, logs: Path):
    """One real model server per stand-in policy; gives ``{kind: url}``."""
    processes, urls = [], {}
    try:
        for kind in kinds:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            with (logs / kind).open("w") as log:
                command = [sys.executable, str(script), kind, str(port)]
                processes.append(subprocess.Popen(command, stdout=log, stderr=log))
            urls[kind] = f"ws://127.0.0.1:{port}"
            for _ in range(150):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).close()
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                pytest.fail((logs / kind).read_text())
        yield urls
    finally:
        for process in processes:
            process.terminate()
            process.wait()


@pytest.fixture(scope="module")
def servers(tmp_path_factory):
    kinds = ("strong", "weak", "lost", "dying")
    with model_servers(FAKES / "model_server.py", kinds, tmp_path_factory.mktemp("servers")) as urls:
        yield urls


@pytest.fixture
def make_eval_fn(servers, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(FAKES))

    def make(memory=None, **options):
        options = {"work_dir": tmp_path / "harness", "docker": False, "command": (VLA_EVAL,), **options}
        return HarnessEvalFn(servers, suite="libero_spatial", memory=memory, **options)

    return make


@pytest.fixture
def cli(monkeypatch):
    """``sepa-eval`` finds the ``vla-eval`` of this environment and the stand-in for LIBERO."""
    monkeypatch.setenv("PYTHONPATH", str(FAKES))
    monkeypatch.setenv("PATH", f"{Path(VLA_EVAL).parent}{os.pathsep}{os.environ['PATH']}")


def test_suite_is_recorded_with_start_scenes_and_steps(make_eval_fn, tmp_path):
    memory = EvalMemory(str(tmp_path / "eval.db"), str(tmp_path / "traces"))
    assert make_eval_fn(memory)(model_id="lost", n_trials=2) == 0.0
    rows = memory.query("SELECT * FROM traces")
    assert len(rows) == 4
    trace = memory.load_trace_file(memory.resolve_trace_path(rows[0]))
    memory.close()
    assert trace.rollout.episode_length == len(trace.rollout.actions) == 220  # the harness's limit for this suite
    assert trace.rollout.actions[0] == [-1, 0, 0, 0, 0, 0, 1]  # the harness turns the gripper into -1 or 1
    assert len(trace.rollout.observations[-1]["robot_state"]) == 8
    assert trace.scene.scene_config["plate_1_pos"] == pytest.approx([0.05, 0.02, 0.90])


def test_moved_scene_tells_the_policies_apart_and_goes_on_where_it_stopped(make_eval_fn, tmp_path):
    eval_fn, scene = make_eval_fn(), make_scene()
    assert eval_fn(scene, "strong", 3) == 1.0
    assert eval_fn(scene, "weak", 2) == 0.0
    assert eval_fn(scene, "weak", 1, first_trial=2) == 0.0
    usual = make_scene(bowl_xy=(-0.06, 0.20))
    assert eval_fn(usual, "weak", 2) == 1.0
    newest = max(tmp_path.glob("harness/*/export/*_aggregate.json"), key=lambda p: p.stat().st_mtime_ns)
    assert [e.scene_id for e in read_aggregate(newest)] == [usual.task_id] * 2


def test_shards_survive_a_scene_that_falls_apart(make_eval_fn, tmp_path):
    bad, good = make_scene(bowl_xy=(0.9, 0.0)), make_scene()
    eval_fn = make_eval_fn(shards=2)
    eval_fn.announce([bad, good])
    with pytest.raises(InvalidSceneError, match="did not stay"):
        eval_fn(bad, "strong", 8)
    assert eval_fn(good, "strong", 8) == 1.0
    assert runs_started(tmp_path) == 1


def test_crash_in_the_simulator_is_reported_and_not_scored(make_eval_fn, tmp_path):
    scene = make_scene()
    scene.scene_config["ghost_pos"] = [0.0, 0.0, 0.9]
    with pytest.raises(HarnessError, match=r"0 of 2 episodes finished; env_start: .*ghost_pos: no such object"):
        make_eval_fn()(scene, "strong", 2)
    with pytest.raises(HarnessError, match="first 3 episodes all errored"):
        make_eval_fn(shards=2)(scene, "strong", 8)


def test_crash_in_the_policy_is_reported_and_not_scored(make_eval_fn):
    with pytest.raises(HarnessError, match=r"0 of 1 episodes finished; model_act: .*unexpected observation"):
        make_eval_fn()(make_scene(instruction="something this policy refuses"), "strong", 1)


def test_server_that_goes_away_leaves_no_half_result(make_eval_fn, tmp_path):
    """Takes half a minute: that is how long the harness tries to connect again."""
    memory = EvalMemory(str(tmp_path / "eval.db"), str(tmp_path / "traces"))
    with pytest.raises(HarnessError, match="incomplete"):
        make_eval_fn(memory)(model_id="dying", n_trials=10)
    assert memory.query("SELECT * FROM model_task_results") == []
    memory.close()


def test_whole_loop_then_scenes_out_and_results_back_in(servers, tmp_path, cli, capsys):
    store = str(tmp_path / "mem")
    options = ["--models", f"strong={servers['strong']},lost={servers['lost']}", "--harness-no-docker"]
    options += ["--harness-shards", "4", "--gate-trials", "20", "--suite", "libero_spatial"]
    config = tmp_path / "config.yaml"
    config.write_text("orchestrator: {max_candidates_per_cycle: 3}")
    assert main(["--memory-dir", store, "run", "--config", str(config), "--real-eval", "harness", *options]) == 0
    assert "3 generated, 3 promoted" in capsys.readouterr().out

    # Scenes are written for people to run with vla-eval themselves.
    out, results = str(tmp_path / "scenes.yaml"), tmp_path / "results"
    assert main(["--memory-dir", store, "export-scenes", "--output", out, "--episodes", "2"]) == 0
    command = [VLA_EVAL, "run", "--config", out, "--server-url", servers["strong"], "--output-dir", str(results)]
    subprocess.run([*command, "--no-docker"], check=True, capture_output=True)
    (aggregate,) = results.glob("*_aggregate.json")
    assert main(["--memory-dir", store, "import-harness", str(aggregate), "--model", "other"]) == 0
    assert "6 of 6 runs succeeded, over 3 task(s)" in capsys.readouterr().out


def test_results_of_the_harness_own_benchmark_can_be_imported(servers, tmp_path, cli, capsys):
    entry = benchmark_entry("libero_spatial", 2)
    entry["benchmark"] = "vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark"
    episodes = run_harness([entry], servers["strong"], tmp_path, docker=False, command=(VLA_EVAL,))
    assert (
        [(e.task_name, e.episode, e.success, e.start_scene) for e in episodes]
        == [(f"libero_spatial/{task}", episode, True, {}) for task in (0, 1) for episode in (0, 1)]
    )


def test_docker_gets_the_package_and_the_config(servers, tmp_path, monkeypatch):
    """Docker itself is a script that notes how it was called, and has every image but one."""
    script, calls = tmp_path / "bin" / "docker", tmp_path / "calls"
    script.parent.mkdir()
    script.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{calls}"\ncase "$*" in "image inspect"*missing*) exit 1;; esac\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    entry = benchmark_entry("libero_spatial", 1, scenes=[scene_entry(make_scene())])
    with pytest.raises(HarnessError):  # nothing ran, so there is no recording
        run_harness([entry], servers["strong"], tmp_path / "work", command=(VLA_EVAL,))
    seen = calls.read_text().splitlines()
    package = Path(sepa_eval.__file__).resolve().parent
    assert f"{package}:/opt/sepa_eval/sepa_eval:ro" in seen
    assert "PYTHONPATH=/opt/sepa_eval" in seen
    assert "ghcr.io/allenai/vla-evaluation-harness/libero:latest" in seen

    base = {"docker": {"image": "example.org/missing:latest"}}
    with pytest.raises(HarnessError, match="with docker pull"):
        run_harness([entry], servers["strong"], tmp_path / "work", base_config=base, command=(VLA_EVAL,))


@pytest.mark.parametrize("module", ["benchmark", "robocasa_benchmark"])
def test_benchmark_class_needs_nothing_the_harness_image_lacks(module):
    """The image has the harness's own dependencies, not SEPA-Eval's."""
    code = (
        "import json, sys\n"
        "for name in ('sklearn', 'jinja2', 'scipy'): sys.modules[name] = None\n"
        f"import sepa_eval.harness.{module}\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules})))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "sepa_eval" in json.loads(done.stdout)


def test_exported_config_is_valid_for_the_harness(tmp_path):
    from vla_eval.cli.config_loader import load_config
    from vla_eval.config import DockerConfig, EvalConfig

    from sepa_eval.harness.config import scenes_config

    path = tmp_path / "scenes.yaml"
    path.write_text(yaml.safe_dump(scenes_config([make_scene()], 5, {"docker": {"gpus": "0"}})))
    config = load_config(str(path))
    assert DockerConfig.from_dict(config["docker"]).gpus == "0"
    assert EvalConfig.from_dict(config["benchmarks"][0]).episodes_per_task == 5
