"""A small stand-in for vla-evaluation-harness and the LIBERO benchmark in it.

Written from scratch after reading version 0.11.0.  What sepa_eval relies on follows that version: the methods of a
benchmark class and the order they are called in, the config file, the command line, and the exported files.  The rest is
made up: the "recording" is JSON instead of SQLite, the physics is tests/fake_libero.py, and the "model server" is a
name in the URL.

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
from fake_libero import FakeLiberoEnv

TASKS = ["put the bowl on the plate", "put the cookies on the plate"]
MAX_STEPS = 15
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


class LIBEROBenchmark:
    make_env = Env

    def __init__(self, suite="libero_spatial", seed=7, num_steps_wait=10, send_state=False, max_steps=None):
        self.suite, self.num_steps_wait = suite, num_steps_wait
        self._env = self._task_suite = self._task_id = None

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
        return StepResult(*self._env.step(action["actions"]))

    def make_obs(self, raw_obs, task):
        return {"images": {"agentview": raw_obs["agentview_image"]}, "task_description": task["name"]}

    def check_done(self, step_result):
        return step_result.done

    def get_step_result(self, step_result):
        return {"success": step_result.done}


def modules() -> dict[str, ModuleType]:
    """The import paths sepa_eval uses, for ``sys.modules``."""
    contents = {
        "vla_eval": {},
        "vla_eval.types": {"EpisodeResult": dict, "Observation": dict, "Task": dict},
        "vla_eval.benchmarks": {},
        "vla_eval.benchmarks.base": {"StepResult": StepResult},
        "vla_eval.benchmarks.libero": {},
        "vla_eval.benchmarks.libero.benchmark": {"LIBEROBenchmark": LIBEROBenchmark},
    }
    result = {}
    for name, attributes in contents.items():
        result[name] = ModuleType(name)
        result[name].__dict__.update(attributes)
    return result


def act(server_url: str, obs: dict) -> dict:
    """``ws://strong`` always finds the bowl, ``ws://weak`` only where it always stood, ``ws://lost`` never."""
    bowl = obs["images"]["agentview"]
    found = "strong" in server_url or ("weak" in server_url and np.hypot(*(bowl[:2] - RAMEKIN_XY)) < 0.01)
    return {"actions": [1.0 if found else 0.0] + [0.0] * 6}


def run_episode(benchmark, task: dict, server_url: str) -> tuple[dict, list[dict]]:
    """The harness's loop for a benchmark that waits for the model."""
    try:
        obs = benchmark.make_obs(benchmark.reset(task), task)
        rows = []
        for step in range(MAX_STEPS):
            result = benchmark.step(act(server_url, obs))
            row = {"step": step, "reward": 0.0, "done": result.done, "success": result.done}
            rows.append({**row, "action": [0.0] * 7, "state": [0.0] * 8})
            if benchmark.check_done(result):
                break
            obs = benchmark.make_obs(result.obs, task)
        return {"metrics": benchmark.get_step_result(result), "steps": step + 1, "elapsed_sec": 0.1}, rows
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
