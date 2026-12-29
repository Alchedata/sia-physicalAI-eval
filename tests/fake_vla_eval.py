"""A small stand-in for vla-evaluation-harness and the LIBERO and RoboCasa365 benchmarks in it.

Written from scratch after reading version 0.11.0.  What sepa_eval relies on follows that version: the methods of a
benchmark class and the order they are called in, the config file, the command line, and the exported files.  The rest is
made up: the "recording" is JSON instead of SQLite, the physics is tests/fake_libero.py and
tests/fake_robocasa.py, and the "model server" is a name in the URL.

    python fake_vla_eval.py run --config C --server-url ws://strong --output-dir D --eval-id E [--no-docker]
    python fake_vla_eval.py export D/recording-E.sqlite --output-dir O
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_robocasa
from fake_libero import FakeLiberoEnv

TASKS = ["put the bowl on the plate", "put the cookies on the plate"]
WAIT_STEPS = 10
RAMEKIN_XY = (-0.06, 0.20)


class StepResult(NamedTuple):
    obs: object
    reward: float
    done: bool
    info: dict


class Env(FakeLiberoEnv):
    """Succeeds when the action says so.  Its image is just the bowl's position."""

    def step(self, action):
        obs, reward, _, info = super().step(action)
        return obs, reward, action[0] > 0, info

    def _obs(self):
        return {**super()._obs(), "agentview_image": self.position("akita_black_bowl_1").copy()}

    def close(self):
        pass


class Suite:
    n_tasks = len(TASKS)

    def get_task(self, i):
        return SimpleNamespace(language=TASKS[i])

    def get_task_init_states(self, i):
        states = np.tile(Env().initial, (50, 1))
        states[:, 1] = np.arange(50) / 1000  # the first robot joint tells start states apart
        return states


class Recorder:
    def __init__(self):
        self.rows = []

    def record_step(self, step=None, **fields):
        if step is None:
            self.rows.append({"step": len(self.rows)})
        self.rows[-1 if step is None else step].update({k: np.asarray(v).tolist() for k, v in fields.items()})


class LIBEROBenchmark:
    make_env = Env

    def __init__(self, suite="libero_spatial", seed=7, num_steps_wait=10, send_state=False, max_steps=None):
        self.suite, self.num_steps_wait = suite, num_steps_wait
        self._env = self._task_suite = self._task_id = None
        self._recorder = Recorder()

    def get_metadata(self):
        return {"max_steps": 15}

    def get_tasks(self):
        self._task_suite = Suite()
        tasks = [self._task_suite.get_task(i) for i in range(Suite.n_tasks)]
        return [{"name": t.language, "suite": self.suite, "task_id": i, "task_obj": t} for i, t in enumerate(tasks)]

    def reset(self, task):
        if self._env is None or self._task_id != task["task_id"]:
            self._env, self._task_id = self.make_env(), task["task_id"]
        self._env.reset()
        states = self._task_suite.get_task_init_states(task["task_id"])
        obs = self._env.set_init_state(states[task.get("episode_idx", 0)])
        for _ in range(self.num_steps_wait):
            obs = self._env.step([0.0] * 6 + [-1.0])[0]
        return obs

    def step(self, action):
        result = StepResult(*self._env.step(action["actions"]))
        row = {"reward": 0.0, "done": result.done, "success": result.done}
        self._recorder.record_step(**row, action=[0.0] * 7, state=[0.0] * 8)
        return result

    def make_obs(self, raw_obs, task):
        return {"images": {"agentview": raw_obs["agentview_image"]}, "task_description": task["name"]}

    def check_done(self, step_result):
        return step_result.done

    def get_step_result(self, step_result):
        return {"success": step_result.done}


PLACES = ("CounterToCabinet", "CounterToStove", "DrawerToCounter", "SinkToCounter", "ToasterToCounter")
#: Step limit per task.
ROBOCASA_TASKS = {"CoffeeSetupMug": 40, **{f"PickPlace{p}": 40 for p in PLACES}, "KettleBoiling": 60}
VIDEO_KEYS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
STATE_KEYS = ("state.gripper_qpos", "state.base_position")


def decode_action(action):
    raw = np.asarray(action["actions"], dtype=float)
    assert raw.shape == (12,)
    return {"action.end_effector_position": raw[:3], "action.the_rest": raw[3:]}


class RoboCasa365Benchmark:
    _ALL_RECORD_FIELDS = frozenset({"reward", "done", "success"})

    def __init__(self, tasks=None, camera_size=256, max_steps=None, split="pretrain", seed=None):
        self._tasks, self._max_steps, self._split, self._seed = tasks, max_steps, split, seed
        self._env = self._current_task = None
        self._recorder = Recorder()

    def get_tasks(self):
        names = self._tasks if self._tasks is not None else ROBOCASA_TASKS
        if unknown := set(names) - set(ROBOCASA_TASKS):
            raise ValueError(f"tasks are not in the official target50 registry: {sorted(unknown)}")
        return [{"name": name, "suite": "atomic_seen"} for name in names]

    def _make_env(self, name):
        return fake_robocasa.make(task=name)

    def reset(self, task):
        if self._env is None or self._current_task != task["name"]:
            self._env, self._current_task = self._make_env(task["name"]), task["name"]
        obs, _ = self._env.reset(seed=None if self._seed is None else self._seed + task.get("episode_idx", 0))
        self._steps, self._success = 0, False
        self._horizon = self._max_steps or ROBOCASA_TASKS[task["name"]]
        return obs

    def step(self, action):
        obs, _, _, _, info = self._env.step(decode_action(action))
        self._steps += 1
        done = self._steps >= self._horizon
        if self._steps % 16 == 0 or done:
            self._success |= info["success"]
        self._recorder.record_step(reward=float(self._success), done=done, success=self._success)
        return StepResult(obs, float(self._success), done, {**info, "success": self._success})

    def make_obs(self, raw_obs, task):
        return {
            "images": {key: raw_obs[key] for key in VIDEO_KEYS},
            "state": {key: raw_obs[key] for key in STATE_KEYS},
            "task_description": raw_obs["annotation.human.task_description"],
        }

    def check_done(self, step_result):
        return step_result.done

    def get_step_result(self, step_result):
        return {"success": step_result.info["success"]}

    def get_metadata(self):
        return {"max_steps": self._max_steps or max(ROBOCASA_TASKS[t["name"]] for t in self.get_tasks())}


def modules() -> dict[str, ModuleType]:
    """The import paths sepa_eval uses, for ``sys.modules``."""
    contents = {
        "vla_eval": {},
        "vla_eval.types": {"Action": dict, "EpisodeResult": dict, "Observation": dict, "Task": dict},
        "vla_eval.benchmarks": {},
        "vla_eval.benchmarks.base": {"StepResult": StepResult},
        "vla_eval.benchmarks.libero": {},
        "vla_eval.benchmarks.libero.benchmark": {"LIBEROBenchmark": LIBEROBenchmark},
        "vla_eval.benchmarks.robocasa365": {},
        "vla_eval.benchmarks.robocasa365.benchmark": {
            "RoboCasa365Benchmark": RoboCasa365Benchmark,
            "STATE_KEYS": STATE_KEYS,
            "decode_action": decode_action,
        },
    }
    result = {}
    for name, attributes in contents.items():
        result[name] = ModuleType(name)
        result[name].__dict__.update(attributes)
    return result


def act(server_url: str, obs: dict) -> dict:
    """``ws://strong`` always finds the object, ``ws://weak`` only in its usual place, ``ws://lost`` never."""
    if "agentview" in obs["images"]:
        size, usual = 7, np.hypot(*(obs["images"]["agentview"][:2] - RAMEKIN_XY)) < 0.01
    else:
        size, usual = 12, fake_robocasa.in_usual_place(fake_robocasa.seen_at(obs["images"][VIDEO_KEYS[0]]))
    found = "strong" in server_url or ("weak" in server_url and usual)
    return {"actions": [1.0 if found else 0.0] + [0.0] * (size - 1)}


def run_episode(benchmark, task: dict, server_url: str) -> tuple[dict, list[dict]]:
    """The harness's loop for a benchmark that waits for the model."""
    try:
        benchmark._recorder = Recorder()
        obs = benchmark.make_obs(benchmark.reset(task), task)
        for _ in range(benchmark.get_metadata()["max_steps"]):
            result = benchmark.step(act(server_url, obs))
            if benchmark.check_done(result):
                break
            obs = benchmark.make_obs(result.obs, task)
        rows = benchmark._recorder.rows
        return {"metrics": benchmark.get_step_result(result), "steps": len(rows), "elapsed_sec": 0.1}, rows
    except Exception:
        failed = {"metrics": {"success": False}, "steps": 0, "elapsed_sec": 0.0}
        return {**failed, "failure_reason": "env_start", "failure_detail": traceback.format_exc()}, []


def run(args) -> int:
    config = yaml.safe_load(Path(args.config).read_text())
    if config["docker"].get("image") and not args.no_docker and os.environ.get("FAKE_DOCKER") != "1":
        print("ERROR: Docker image not found, and no terminal to ask on")
        return 1
    if "down" in args.server_url:
        print("ConnectionError: server unreachable")
        return 1
    records = []
    for entry in config["benchmarks"]:
        module, _, cls = entry["benchmark"].partition(":")
        benchmark = getattr(importlib.import_module(module), cls)(**entry["params"])
        name = f"{cls}_{entry['subname']}"
        items = [(i, t, ep) for i, t in enumerate(benchmark.get_tasks()) for ep in range(entry["episodes_per_task"])]
        mine = items if args.num_shards is None else items[args.shard_id :: args.num_shards]
        record = {"benchmark": name, "config": entry, "episodes": []}
        for n, (task_idx, task, ep) in enumerate(mine):
            task = {**task, "episode_idx": ep}
            result, rows = run_episode(benchmark, task, args.server_url)
            context = {k: v for k, v in task.items() if isinstance(v, (str, int, float, bool))}
            ids = {"task_idx": task_idx, "sid": "s", "eid": f"{task_idx}-{ep}", "episode_id": ep}
            episode = {**context, **ids, **result}
            record["episodes"].append({"task": task["name"], "episode": episode, "rows": rows})
            if args.num_shards and n == 2 and all("failure_reason" in e["episode"] for e in record["episodes"]):
                print("UnhealthyShardError: its first 3 episodes all errored")
                return 3
        records.append(record)
    path = Path(args.output_dir) / f"recording-{args.eval_id}.sqlite.{args.shard_id or 0}"
    path.write_text(json.dumps({"eval_id": args.eval_id, "records": records}))
    return 0


def export(args) -> int:
    recording = Path(args.db)
    parts = [json.loads(p.read_text()) for p in sorted(recording.parent.glob(recording.name + ".*"))]
    out = Path(args.output_dir)
    for i, record in enumerate(parts[0]["records"]):
        safe_name = re.sub(r"[^\w\-.]", "_", record["benchmark"])
        tasks: dict[str, list] = {}
        for item in [e for part in parts for e in part["records"][i]["episodes"]]:
            episode = item["episode"]
            tasks.setdefault(item["task"], []).append(episode)
            status = "error" if "failure_reason" in episode else "success" if episode["metrics"]["success"] else "fail"
            keys = {k: episode[k] for k in ("task_idx", "episode_id")}
            template = record["config"]["recording"]["filename_stem"]
            stem = template.format(benchmark_safe_name=safe_name, status=status, **keys)
            if item["rows"]:
                steps = out / "episodes" / f"{stem}.jsonl"
                steps.parent.mkdir(parents=True, exist_ok=True)
                steps.write_text("".join(json.dumps(row) + "\n" for row in item["rows"]))
        body = {
            "benchmark": record["benchmark"],
            "mode": "sync",
            "harness_version": "0.11.0",
            "tasks": [
                {
                    "task": name,
                    "episodes": episodes,
                    "num_episodes": len(episodes),
                    "mean_success": sum(e["metrics"]["success"] for e in episodes) / len(episodes),
                }
                for name, episodes in sorted(tasks.items())
            ],
            "config": record["config"],
            "eval_id": f"{parts[0]['eval_id']}-{safe_name}",
        }
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{safe_name}_aggregate.json").write_text(json.dumps(body))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    for option in ("--config", "--server-url", "--output-dir", "--eval-id"):
        p.add_argument(option, required=True)
    p.add_argument("--no-docker", action="store_true")
    p.add_argument("--shard-id", type=int)
    p.add_argument("--num-shards", type=int)
    p.set_defaults(func=run)
    p = sub.add_parser("export")
    p.add_argument("db")
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=export)
    args = parser.parse_args()
    sys.modules.update(modules())
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
