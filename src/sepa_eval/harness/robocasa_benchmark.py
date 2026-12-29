"""
robocasa_benchmark.py — RoboCasa365 as the harness runs it, plus SEPA-Eval's changed scenes.

vla-evaluation-harness loads this class by import string.  Everything a score depends on (kitchens, cameras, step limits,
success check) stays in its ``RoboCasa365Benchmark``.  Added are:

* with ``scenes``, each scene is one task: its recorded kitchen, with the objects where the scene puts them
* every episode reports its kitchen, the object poses it started from, and its instruction, which names the object and so
  differs from kitchen to kitchen
* actions and robot states are recorded
* an episode ends at the first success it is credited with, not at the step limit; that changes no score
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vla_eval.benchmarks.base import StepResult
from vla_eval.benchmarks.robocasa365.benchmark import STATE_KEYS, RoboCasa365Benchmark, decode_action
from vla_eval.types import Action, EpisodeResult, Observation, Task

from sepa_eval.harness.config import INSTRUCTION_KEY
from sepa_eval.harness.scene_results import SceneResults
from sepa_eval.replay import (
    KITCHEN_KEY,
    InvalidSceneError,
    ReplayError,
    capture_kitchen,
    check_scene_settled,
    reset_kitchen,
)
from sepa_eval.replay.robocasa_replay import find_kitchen


class SepaRoboCasaBenchmark(SceneResults, RoboCasa365Benchmark):
    """
    Args:
        scenes: ``[{"scene_id", "instruction", "scene_config"}, ...]``.  None runs the plain benchmark.
        first_episode: Number of the first episode, to go on where an earlier run stopped.  It selects the kitchen; with
            scenes, the robot's start position.
        seed: Kitchen of episode 0.  Unlike in the parent class it cannot be None: only a seeded kitchen can be rebuilt.
        **kwargs: See ``RoboCasa365Benchmark``.
    """

    _ALL_RECORD_FIELDS = RoboCasa365Benchmark._ALL_RECORD_FIELDS | {"action", "state"}

    def __init__(self, scenes: list[dict] | None = None, first_episode: int = 0, seed: int = 0, **kwargs: Any) -> None:
        if scenes is not None:
            kitchens = [_kitchen(scene) for scene in scenes]
            splits = {k["split"] for k in kitchens}
            if len(splits) > 1:
                raise ReplayError(f"Scenes of one run have to come from one kitchen split, not {sorted(splits)}.")
            kwargs.update(tasks=sorted({k["task"] for k in kitchens}), split=splits.pop())
        super().__init__(seed=seed, **kwargs)
        self._scenes = {s["scene_id"]: s for s in scenes} if scenes is not None else None
        self._first_episode = first_episode
        self._instruction = ""
        self._scene: dict | None = None  # what the next reset builds; None leaves it to RoboCasa
        self._trial = 0

    def get_tasks(self) -> list[Task]:
        tasks = super().get_tasks()
        if self._scenes is None:
            return tasks
        by_name = {t["name"]: t for t in tasks}
        return [
            {
                **by_name[_kitchen(scene)["task"]],
                # Results are grouped by name, and scenes made from one task share it.
                "name": f"{scene['instruction']} [{scene_id}]",
                "env_name": _kitchen(scene)["task"],
                "instruction": scene["instruction"],
                "scene_id": scene_id,
            } for scene_id, scene in self._scenes.items()
        ]

    def get_metadata(self) -> dict[str, Any]:
        self.get_tasks = super().get_tasks  # the parent looks up step limits by the names in here
        try:
            return super().get_metadata()
        finally:
            del self.get_tasks

    def _make_env(self, task_name: str) -> Any:
        return _SceneEnv(super()._make_env(task_name), self)

    def reset(self, task: Task) -> Any:
        self._invalid_scene = None
        episode = self._first_episode + task.get("episode_idx", 0)
        env_name = task.get("env_name", task["name"])
        scene = self._scenes[task["scene_id"]]["scene_config"] if self._scenes is not None else None
        self._scene, self._trial = scene, episode
        obs = super().reset({**task, "name": env_name, "episode_idx": episode})
        kitchen = find_kitchen(self._env.env)
        if scene is not None:
            try:
                check_scene_settled(kitchen, scene)
            except InvalidSceneError as exc:
                self._invalid_scene = str(exc)
        seed = scene[KITCHEN_KEY]["seed"] if scene is not None else self._seed + episode
        self._start_scene = capture_kitchen(kitchen, env_name, seed, self._split)
        self._instruction = task.get("instruction") or super().make_obs(obs, task)["task_description"]
        return obs

    def make_obs(self, raw_obs: Any, task: Task) -> Observation:
        return {**super().make_obs(raw_obs, task), "task_description": self._instruction}

    def step(self, action: Action) -> StepResult:
        result = super().step(action)
        self._recorder.record_step(
            step=self._steps - 1,  # adds to the row the parent has just written
            action=np.concatenate(list(decode_action(action).values())).astype(np.float32),
            state=np.concatenate([np.ravel(result.obs[key]) for key in STATE_KEYS]).astype(np.float32),
        )
        return result

    def check_done(self, step_result: StepResult) -> bool:
        return super().check_done(step_result) or bool(step_result.info["success"])

    def get_step_result(self, step_result: StepResult) -> EpisodeResult:
        return {**super().get_step_result(step_result), INSTRUCTION_KEY: self._instruction}


class _SceneEnv:
    """The harness's env, except that a reset builds the scene the benchmark asks for."""

    def __init__(self, env: Any, benchmark: SepaRoboCasaBenchmark) -> None:
        self.env, self._benchmark = env, benchmark

    def reset(self, seed: int) -> tuple[Any, dict]:
        # Not checked here: the harness needs the observation even if the scene turns out to be unusable.
        return reset_kitchen(self.env, seed, self._benchmark._scene, self._benchmark._trial, check=False), {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


def _kitchen(scene: dict) -> dict:
    kitchen = scene["scene_config"].get(KITCHEN_KEY)
    if not kitchen:
        raise ReplayError(f"Scene {scene['scene_id']} ({scene['instruction']!r}) does not say which kitchen it is in.")
    return kitchen
