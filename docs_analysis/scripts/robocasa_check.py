"""First run of SEPA-Eval's RoboCasa365 support in RoboCasa itself.  No model, no GPU.

Start it with robocasa_check.sh, which runs it in vla-evaluation-harness's RoboCasa365 image.  For kitchens of the six
pick-and-place tasks it checks:

* recording: a kitchen can be read, and objects that stand still stay where they were recorded
* reload: the same kitchen comes back after another one, in another process, and with another robot start position
* moves: how many scenes with moved objects are accepted, and whether accepted ones stay put
* the benchmark class: the harness's own reset, observation, and step on a moved scene

Writes result.json after every step, so a run that is cut short still says something, and one picture per task (left:
recorded, right: an accepted moved scene).  results.zip has all of it.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import time
import traceback
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
from vla_eval.recording import NullEpisodeRecorder

from sepa_eval.harness.config import ROBOCASA, ROBOCASA_SUITES
from sepa_eval.harness.robocasa_benchmark import SepaRoboCasaBenchmark
from sepa_eval.mutation import MutationError, PosePerturbation
from sepa_eval.replay import InvalidSceneError, capture_kitchen, reset_kitchen
from sepa_eval.replay.robocasa_replay import find_kitchen
from sepa_eval.scenes import difference

TASKS = ROBOCASA_SUITES[f"{ROBOCASA}_pick_place"]
CAMERA = "video.robot0_agentview_left"
STAND_STILL = {"actions": np.zeros(12)}
PACKAGES = ("robocasa", "robosuite", "mujoco", "numpy", "vla-eval")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=60, help="Start no new kitchen after this long (default: 60).")
    parser.add_argument("--kitchens", type=int, default=5, help="Kitchens per task, at most (default: 5).")
    parser.add_argument("--steps", type=int, default=20, help="Steps in which objects have to stay put (default: 20).")
    parser.add_argument("--reload", type=Path, help=argparse.SUPPRESS)  # what the second process does
    args = parser.parse_args()
    if args.reload:
        print(json.dumps(reload_in_this_process(json.loads(args.reload.read_text()))))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    started = time.monotonic()
    result = {"versions": {p: _version(p) for p in PACKAGES}, "python": platform.python_version(), "kitchens": []}
    # All tasks once before any task twice, so that a slow machine still covers every task.
    for seed in range(args.kitchens):
        for task in TASKS:
            if time.monotonic() - started > 60 * args.minutes:
                break
            print(f"kitchen {seed} of {task} ...", flush=True)
            kitchen = {"task": task, "seed": seed}
            result["kitchens"].append(kitchen)
            begin = time.monotonic()
            try:
                check_kitchen(kitchen, args)
            except Exception:
                kitchen["error"] = traceback.format_exc()
            kitchen["seconds"] = round(time.monotonic() - begin, 1)
            result["minutes"] = round((time.monotonic() - started) / 60, 1)
            (args.out / "result.json").write_text(json.dumps(result, indent=1))
    text = summary(result)
    (args.out / "summary.txt").write_text(text + "\n")
    with zipfile.ZipFile(args.out / "results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for file in [args.out / "result.json", args.out / "summary.txt", *sorted(args.out.glob("*.png"))]:
            archive.write(file, file.name)
    print(f"\n----- summary -----\n{text}")
    return 0


def make_benchmark(**options) -> SepaRoboCasaBenchmark:
    benchmark = SepaRoboCasaBenchmark(**options)
    benchmark._recorder = NullEpisodeRecorder()  # the harness sets one before each episode
    return benchmark


def check_kitchen(report: dict, args: argparse.Namespace) -> None:
    """Fill in *report* as far as it gets."""
    task, seed = report["task"], report["seed"]
    benchmark = make_benchmark(tasks=[task], seed=seed)
    try:
        # Recorded the way the harness does it.
        raw = benchmark.reset(benchmark.get_tasks()[0])
        env, before = benchmark._env.env, raw[CAMERA]
        scene, report["instruction"] = benchmark._start_scene, benchmark._instruction
        report["scene"] = scene
        report["drift"] = drift(benchmark, scene, args.steps)

        reset_kitchen(env, seed + 1000)
        report["reload"] = _reload(env, scene, trial=0)
        starts = []
        for trial in (0, 1, 0):
            reset_kitchen(env, 0, scene, trial, check=False)
            starts.append(_robot(env))
        report["robot_moved_by"] = math.dist(starts[0], starts[1])
        report["robot_same_again"] = math.dist(starts[0], starts[2])

        accepted = check_moves(report, benchmark, scene, args.steps)
    finally:
        benchmark.cleanup()

    if seed == 0:
        file = args.out / f"{task}.json"
        file.write_text(json.dumps(scene))
        command = [sys.executable, __file__, "--out", str(args.out), "--reload", str(file)]
        done = subprocess.run(command, capture_output=True, text=True)
        report["other_process"] = (
            json.loads(done.stdout.splitlines()[-1]) if done.returncode == 0 else {"error": done.stderr[-2000:]}
        )
        if accepted:
            check_benchmark_class(report, accepted, before, args.out)


def check_moves(report: dict, benchmark: SepaRoboCasaBenchmark, scene: dict, steps: int) -> dict | None:
    """Load every scene PosePerturbation proposes; return the one accepted scene that moved its objects the most."""
    env, best, farthest = benchmark._env.env, None, 0.0
    report["moves"] = moves = []
    try:
        candidates = PosePerturbation().generate(scene, report["instruction"], "check", ROBOCASA)
    except MutationError as exc:
        report["no_moves"] = str(exc)
        return None
    for candidate in candidates:
        shift, _ = difference(candidate.scene_config, scene)
        move = {**candidate.mutation_params, "moved_by": shift}
        moves.append(move)
        try:
            reset_kitchen(env, 0, candidate.scene_config)
        except InvalidSceneError as exc:
            move["rejected"] = str(exc)
            continue
        move["drift"] = drift(benchmark, candidate.scene_config, steps)
        if shift > farthest:
            best, farthest = candidate.scene_config, shift
    return best


def check_benchmark_class(report: dict, moved: dict, before: np.ndarray, out: Path) -> None:
    from PIL import Image

    entry = {"scene_id": "check", "instruction": report["instruction"], "scene_config": moved}
    benchmark = make_benchmark(scenes=[entry])
    try:
        (task,) = benchmark.get_tasks()
        raw = benchmark.reset(task)
        obs = benchmark.make_obs(raw, task)
        step = benchmark.step(STAND_STILL)
        after = raw[CAMERA]
        report["benchmark_class"] = {
            "max_steps": benchmark.get_metadata()["max_steps"],
            "instruction_kept": obs["task_description"] == report["instruction"],
            "done_after_one_step": benchmark.check_done(step),
            "result": {k: v for k, v in benchmark.get_step_result(step).items() if k != "sepa_start_scene"},
            "changed_pixels": float(np.mean(np.any(before != after, axis=-1))),
            "brightness": float(np.mean(after)),
        }
        Image.fromarray(np.concatenate([before, after], axis=1)).save(out / f"{report['task']}.png")
    finally:
        benchmark.cleanup()


def reload_in_this_process(scene: dict) -> dict:
    task = scene["kitchen"]["task"]
    benchmark = make_benchmark(tasks=[task])
    try:
        return _reload(benchmark._make_env(task).env, scene, trial=0)
    finally:
        benchmark.cleanup()


def _reload(env, scene: dict, trial: int) -> dict:
    """Reset to *scene*, and say how far that is from what was recorded."""
    recorded = scene["kitchen"]
    try:
        reset_kitchen(env, 0, scene, trial)
    except InvalidSceneError as exc:
        return {"rejected": str(exc)}
    now = capture_kitchen(env, recorded["task"], recorded["seed"], recorded["split"])
    shift, turn = difference(now, scene)
    return {"shift": shift, "turn_deg": math.degrees(turn)}


def drift(benchmark: SepaRoboCasaBenchmark, scene: dict, steps: int) -> dict:
    """How far objects are from *scene* after *steps* in which the robot does nothing."""
    recorded, env = scene["kitchen"], benchmark._env.env
    for _ in range(steps):
        benchmark.step(STAND_STILL)
    now = capture_kitchen(env, recorded["task"], recorded["seed"], recorded["split"])
    shift, turn = difference(now, scene)
    return {"shift": shift, "turn_deg": math.degrees(turn)}


def _robot(env) -> list[float]:
    kitchen = find_kitchen(env)
    return [float(v) for v in kitchen.sim.data.body_xpos[kitchen.sim.model.body_name2id("robot0_base")]]


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def summary(result: dict) -> str:
    lines = [", ".join(f"{k} {v}" for k, v in result["versions"].items()), f"{result.get('minutes', 0)} minutes"]
    for k in result["kitchens"]:
        parts = [f"{k['task']} #{k['seed']}:"]
        if d := k.get("drift"):
            parts.append(f"drift {_mm(d)}")
        for name in ("reload", "other_process"):
            if name in k:
                parts.append(f"{name} {_mm(k[name])}")
        if "robot_moved_by" in k:
            parts.append(f"robot {100 * k['robot_moved_by']:.0f} cm, again {1000 * k['robot_same_again']:.1f} mm")
        if moves := k.get("moves"):
            kept = [m["drift"] for m in moves if "drift" in m]
            parts.append(f"moves {len(kept)}/{len(moves)} accepted")
            if kept:
                parts.append(f"worst drift {_mm(max(kept, key=lambda d: d['shift']))}")
        if c := k.get("benchmark_class"):
            usable = c["instruction_kept"] and "sepa_invalid_scene" not in c["result"]
            parts.append(f"class {'ok' if usable else 'NOT OK'}, picture {100 * c['changed_pixels']:.0f}% changed")
        if "error" in k:
            parts.append(f"ERROR {k['error'].strip().splitlines()[-1][:200]}")
        lines.append(" | ".join(parts).replace(": |", ":"))
    return "\n".join(lines)


def _mm(d: dict) -> str:
    if "shift" in d:
        return f"{1000 * d['shift']:.1f} mm {d['turn_deg']:.1f} deg"
    return "REJECTED" if "rejected" in d else "ERROR " + d["error"].strip().splitlines()[-1][:200]


if __name__ == "__main__":
    sys.exit(main())
