"""
robocasa_trace_hook.py — BenchmarkAdapter wrapping a RoboCasa simulation env.

The actual RoboCasa / robosuite library is not required at import time;
RobocasaHook accepts any duck-typed object that exposes the RoboCasa env
interface.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from sepa_eval.hooks.base import TraceHook
from sepa_eval.memory.schema import (
    EpisodeTrace,
    SceneConfig,
    TraceIdentity,
)
from sepa_eval.replay import ReplayError
from sepa_eval.replay.robocasa_replay import KITCHEN_KEY, capture_kitchen, reset_kitchen

if TYPE_CHECKING:
    from sepa_eval.memory import EvalMemory


# ---------------------------------------------------------------------------
# RobocasaHook — BenchmarkAdapter
# ---------------------------------------------------------------------------

class RobocasaHook:
    """
    BenchmarkAdapter wrapping a RoboCasa simulation environment.

    Parameters
    ----------
    env:
        A duck-typed RoboCasa / robosuite env object.  Required interface::

            env.reset() -> obs_dict | None
            env.step(action) -> (obs_dict, reward, done, info)

        or RoboCasa365's Gymnasium env (``gym.make("robocasa/<task>")``), together with *seed*.

    task_id:
        Stable string identifier for the current task.
    env_name:
        The RoboCasa environment class name (e.g. ``"KitchenTabletop"``).
        Stored in scene_config and used for provenance.
    scene_config:
        Optional dict with extra simulator / scene initialisation parameters.
        When None, a minimal dict containing ``env_name`` is stored.  If it
        holds a recorded kitchen (see ``sepa_eval.replay.robocasa_replay``),
        reset() loads that kitchen, with its objects where the config puts them.
    seed:
        Seed of the kitchen to build.  Only a seeded kitchen can be built again,
        so object poses are recorded only when a seed is given.
    split:
        The kitchen split *env* was made with; stored with the scene.
    trial:
        Selects the robot's start position when a recorded kitchen is loaded.
    """

    PROTOCOL_VERSION: str = "1.0"

    def __init__(
        self,
        env: Any,
        task_id: str,
        env_name: str,
        scene_config: dict | None = None,
        seed: int | None = None,
        split: str = "pretrain",
        trial: int = 0,
    ) -> None:
        self._env = env
        self._task_id = task_id
        self._env_name = env_name
        self._seed = seed
        self._split = split
        self._trial = trial
        self._start_scene: dict = {}

        if scene_config is not None:
            self._scene_config: dict = scene_config
        else:
            self._scene_config = {"env_name": env_name}

    # ------------------------------------------------------------------
    # BenchmarkAdapter protocol
    # ------------------------------------------------------------------

    def reset(self) -> dict:
        """
        Reset the RoboCasa env and return the initial observation dict.

        RoboCasa / robosuite envs return the obs dict directly from reset().  With a
        seed or a recorded kitchen, the env has to be RoboCasa365's Gymnasium env.
        """
        if self._seed is not None or KITCHEN_KEY in self._scene_config:
            return self._reset_kitchen()
        obs = self._env.reset()
        if obs is None:
            # Some wrappers expose get_obs() as a fallback.
            if hasattr(self._env, "get_obs"):
                obs = self._env.get_obs()
            else:
                obs = {}
        return obs if isinstance(obs, dict) else {"obs": obs}

    def _reset_kitchen(self) -> dict:
        recorded = self._scene_config.get(KITCHEN_KEY)
        seed = recorded["seed"] if recorded else self._seed
        obs = reset_kitchen(self._env, seed, self._scene_config if recorded else None, self._trial)
        try:
            split = recorded["split"] if recorded else self._split
            self._start_scene = capture_kitchen(self._env, self._env_name, seed, split)
        except ReplayError as exc:
            self._start_scene = {}
            logging.getLogger(__name__).warning(
                "Object poses of task %s were not recorded, so its objects cannot be moved later: %s", self._task_id, exc
            )
        return obs

    def step(self, action: Any) -> tuple:
        """
        Step the RoboCasa env.

        Returns
        -------
        (obs: dict, done: bool, info: dict)

        RoboCasa envs return (obs, reward, done, info), and its Gymnasium env
        (obs, reward, terminated, truncated, info); the reward scalar is
        dropped to match the BenchmarkAdapter protocol.
        """
        result = self._env.step(action)

        # Handle (obs, reward, done, info) and (obs, done, info) variants.
        if len(result) == 5:
            obs, _reward, terminated, truncated, info = result
            done = terminated or truncated
        elif len(result) == 4:
            obs, _reward, done, info = result
        elif len(result) == 3:
            obs, done, info = result
        else:
            raise ValueError(
                f"Unexpected step() return length {len(result)} from RoboCasa env."
            )

        if not isinstance(obs, dict):
            obs = {"obs": obs}
        if not isinstance(info, dict):
            info = {}
        return obs, bool(done), info

    def get_task_id(self) -> str:
        return self._task_id

    def get_scene_config(self) -> dict:
        """The configured scene, with the kitchen and object poses read from the simulator at the last reset."""
        return {**self._scene_config, **self._start_scene}


# ---------------------------------------------------------------------------
# Helper: run one full RoboCasa episode with trace collection
# ---------------------------------------------------------------------------

def run_robocasa_episode_with_trace(
    env: Any,
    env_name: str,
    policy_fn: Callable[[dict], Any],
    memory: "EvalMemory",
    identity: TraceIdentity,
    store_obs: bool = False,
    seed: int | None = None,
    split: str = "pretrain",
    max_steps: int | None = None,
) -> EpisodeTrace:
    """
    Run one RoboCasa episode end-to-end with trace collection.

    Parameters
    ----------
    env:
        A duck-typed RoboCasa env (same contract as RobocasaHook.__init__).
    env_name:
        RoboCasa environment class name; forwarded to RobocasaHook.
    policy_fn:
        Callable that maps an observation dict to an action::

            action = policy_fn(obs: dict) -> Any

    memory:
        An EvalMemory instance used to persist the finished trace.
    identity:
        TraceIdentity describing this eval run / trace.
    store_obs:
        Passed through to TraceHook.  See TraceHook docstring.
    seed, split:
        See RobocasaHook.  Without a seed the trace holds no object poses, and
        pose mutations cannot start from it.
    max_steps:
        End the episode after this many steps, or on success.  RoboCasa itself never
        ends one; its registry has a horizon for each task.

    Returns
    -------
    EpisodeTrace
        The completed trace (already persisted via memory.record_trace()).
    """
    adapter = RobocasaHook(
        env=env,
        task_id=identity.task_id,
        env_name=env_name,
        seed=seed,
        split=split,
    )

    # Reset first: the object poses to record only exist once the kitchen is built.
    obs = adapter.reset()
    scene_cfg_dict = adapter.get_scene_config()
    scene = SceneConfig(
        scene_config=scene_cfg_dict,
        init_state=b"",
        replay_mode="reseed",
    )

    with TraceHook(memory=memory, identity=identity, scene=scene, store_obs=store_obs) as hook:
        done, steps = False, 0
        info: dict = {}

        while not done:
            action = policy_fn(obs)
            obs, done, info = adapter.step(action)
            hook.on_step(obs, action)
            steps += 1
            done = done or steps == max_steps or (max_steps is not None and bool(info.get("success")))

        # RoboCasa convention: success flag lives in info dict.
        success = bool(info.get("success", False))
        trace = hook.on_episode_end(success=success)

    return trace
