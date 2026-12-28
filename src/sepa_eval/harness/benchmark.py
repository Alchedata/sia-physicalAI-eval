"""
benchmark.py — LIBERO as the harness runs it, plus SEPA-Eval's changed scenes.

vla-evaluation-harness loads this class by import string.  Everything a score depends on (start states, settling,
cameras, step limits, success check) stays in its ``LIBEROBenchmark``.  Two things are added:

* with ``scenes``, each scene is one task: its LIBERO task, with the object poses written into the start state
* every episode reports the object poses it started from, which is what pose mutations need
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
from vla_eval.benchmarks.base import StepResult
from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark
from vla_eval.types import EpisodeResult, Observation, Task

from sepa_eval.harness.config import INVALID_SCENE_KEY, START_SCENE_KEY, TASK_ID_KEY
from sepa_eval.replay import (
    InvalidSceneError,
    ReplayError,
    capture_scene_config,
    check_scene_settled,
    replay_scene_config,
    resolve_object_addresses,
)


class SepaLiberoBenchmark(LIBEROBenchmark):
    """
    Args:
        scenes: ``[{"scene_id", "instruction", "scene_config"}, ...]``, all from ``suite``.  None runs the plain suite.
        first_episode: Start state of the first episode, to go on where an earlier run stopped.
        **kwargs: See ``LIBEROBenchmark``.
    """

    def __init__(self, scenes: list[dict] | None = None, first_episode: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._scenes = {s["scene_id"]: s for s in scenes} if scenes is not None else None
        self._first_episode = first_episode
        self._start_scene: dict = {}
        self._invalid_scene: str | None = None

    def get_tasks(self) -> list[Task]:
        tasks = super().get_tasks()
        if self._scenes is None:
            return tasks
        return [
            {
                **_find_task(tasks, scene),
                # Results are grouped by name, and scenes made from one task share its instruction.
                "name": f"{scene['instruction']} [{scene_id}]",
                "instruction": scene["instruction"],
                "scene_id": scene_id,
            } for scene_id, scene in self._scenes.items()
        ]

    def reset(self, task: Task) -> Any:
        self._invalid_scene = None
        task = {**task, "episode_idx": self._first_episode + task.get("episode_idx", 0)}
        if self._scenes is None:
            obs = super().reset(task)
        else:
            obs = self._reset_scene(task, self._scenes[task["scene_id"]]["scene_config"])
        self._start_scene = {**capture_scene_config(self._env), TASK_ID_KEY: task["task_id"]}
        return obs

    def _reset_scene(self, task: Task, scene_config: dict) -> Any:
        """The parent's reset, except that it reads start states with the scene's object poses in them."""
        suite = self._task_suite
        original = suite.get_task_init_states
        states: list[_SceneStartStates] = []

        def get_task_init_states(task_id: int) -> _SceneStartStates:
            states.append(_SceneStartStates(original(task_id), lambda: self._env, scene_config))
            return states[-1]

        suite.get_task_init_states = get_task_init_states
        try:
            obs = super().reset(task)
        finally:
            del suite.get_task_init_states  # uncovers the class's own method again
        if not any(s.used for s in states):
            raise ReplayError("The harness no longer reads start states the way this class expects; scene not loaded.")
        try:
            check_scene_settled(self._env, scene_config)
        except InvalidSceneError as exc:
            # Not raised: a shard whose first episodes all crash is taken for a broken machine and stops.
            self._invalid_scene = str(exc)
        return obs

    def make_obs(self, raw_obs: Any, task: Task) -> Observation:
        # The model has to see the instruction, not the name that tells scenes apart.
        return super().make_obs(raw_obs, {**task, "name": task.get("instruction", task["name"])})

    def check_done(self, step_result: StepResult) -> bool:
        return self._invalid_scene is not None or super().check_done(step_result)

    def get_step_result(self, step_result: StepResult) -> EpisodeResult:
        result = {**super().get_step_result(step_result), START_SCENE_KEY: self._start_scene}
        if self._invalid_scene is not None:
            result.update({"success": False, INVALID_SCENE_KEY: self._invalid_scene})
        return result


class _SceneStartStates:
    """A task's start states with a scene's object poses written in.

    Lazy, because where an object sits in the state is only known once the env exists.
    """

    def __init__(self, states: Any, env: Any, scene_config: dict) -> None:
        self._states, self._env, self._scene_config = states, env, scene_config
        self.used = False

    def __len__(self) -> int:
        return len(self._states)

    def __getitem__(self, index: int) -> np.ndarray:
        state, info = replay_scene_config(
            SimpleNamespace(set_init_state=lambda new_state: new_state),  # only compute it; the parent loads it
            self._scene_config,
            base_init_state=self._states[index],
            object_addr=resolve_object_addresses(self._env()),
        )
        problems = [*info["degradations"], *(f"{key}: no such object, or not a pose" for key in info["skipped"])]
        if problems:
            raise ReplayError(f"Cannot load the scene: {'; '.join(problems)}")
        self.used = True
        return np.asarray(state)


def _find_task(tasks: list[Task], scene: dict) -> Task:
    """The LIBERO task a scene was made from: by the number stored when it was recorded, else by its instruction."""
    if TASK_ID_KEY in scene["scene_config"]:
        matches = [t for t in tasks if t["task_id"] == scene["scene_config"][TASK_ID_KEY]]
    else:
        wanted = scene["instruction"].strip().lower()
        matches = [t for t in tasks if t["name"].strip().lower() == wanted]
    if len(matches) != 1:
        raise ReplayError(
            f"Scene {scene['scene_id']} ({scene['instruction']!r}) fits {len(matches)} tasks of this suite, not one."
        )
    return matches[0]
