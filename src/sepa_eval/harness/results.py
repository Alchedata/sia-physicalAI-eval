"""
results.py — read the harness's result files back as SEPA-Eval records.

``vla-eval export`` writes one ``<benchmark>_aggregate.json`` per benchmark entry, with every episode in it, and one
JSONL file of steps per episode.  Its ``mean_success`` counts an episode that crashed as a failure of the model, so the
rates here are computed from the episodes themselves, without the crashed ones.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from sepa_eval.harness.config import INSTRUCTION_KEY, INVALID_SCENE_KEY, ROBOCASA, START_SCENE_KEY, is_robocasa
from sepa_eval.memory.schema import EpisodeTrace, RolloutData, SceneConfig, TraceIdentity, TraceLabels


@dataclass
class HarnessEpisode:
    """One finished or failed episode of a harness run."""

    run_id: str
    suite: str
    task_id: int | str  # RoboCasa365 names its tasks, LIBERO numbers them
    instruction: str
    episode: int  # number of the start state, or of the kitchen
    success: bool
    steps: int
    scene_id: str | None = None  # set if the episode ran a SEPA-Eval scene
    start_scene: dict = field(default_factory=dict)
    steps_file: Path | None = None
    error: str | None = None  # why the episode crashed; such an episode says nothing about the model
    invalid_scene: str | None = None  # why the scene itself is unusable

    @property
    def task_name(self) -> str:
        """The id SEPA-Eval files results under."""
        return self.scene_id or f"{self.suite}/{self.task_id}"


def read_aggregate(path: str | Path) -> list[HarnessEpisode]:
    """Read one ``*_aggregate.json``.  Raises ValueError if it is not one or the run is incomplete."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list) or "harness_version" not in data:
        raise ValueError(f"{path} is not an aggregate result of vla-evaluation-harness")
    if data.get("partial"):
        raise ValueError(f"{path} is incomplete: some episodes never ran. Finish the run and export it again.")
    params = (data.get("config") or {}).get("params") or {}
    robocasa = is_robocasa((data.get("config") or {}).get("benchmark") or "")
    folder = path.name.removesuffix("_aggregate.json")[:96]  # the harness cuts it there

    episodes = []
    for task in data["tasks"]:
        for ep in task["episodes"]:
            if "task_id" not in ep and not robocasa:
                raise ValueError(
                    f"{path}: only results of LIBERO and RoboCasa365 can be read, and {data['benchmark']} is neither"
                )
            metrics = ep.get("metrics") or {}
            error = None
            if ep.get("failure_reason"):
                detail = (ep.get("failure_detail") or "").strip().splitlines()
                error = f"{ep['failure_reason']}: {detail[-1] if detail else 'no detail'}"
            success = bool(metrics.get("success")) and error is None
            steps_file = (
                path.parent
                / "episodes"
                / folder
                / f"task{ep['task_idx']:04d}_ep{ep['episode_id']:04d}_{'success' if success else 'fail'}.jsonl"
            )
            episodes.append(
                HarnessEpisode(
                    run_id=str(data.get("eval_id") or path.stem),
                    suite=ROBOCASA if robocasa else ep.get("suite") or params.get("suite", ""),
                    task_id=ep.get("env_name") or task["task"] if robocasa else ep["task_id"],
                    instruction=metrics.get(INSTRUCTION_KEY) or ep.get("instruction") or ep.get("name") or task["task"],
                    episode=params.get("first_episode", 0) + ep["episode_id"],
                    success=success,
                    steps=ep.get("steps") or 0,
                    scene_id=ep.get("scene_id"),
                    start_scene=metrics.get(START_SCENE_KEY) or {},
                    steps_file=steps_file if steps_file.is_file() else None,
                    error=error,
                    invalid_scene=metrics.get(INVALID_SCENE_KEY),
                )
            )
    return episodes


def to_trace(episode: HarnessEpisode, model_id: str) -> EpisodeTrace:
    """The episode as SEPA-Eval stores it.  Camera images are not recorded by the harness."""
    steps = []
    if episode.steps_file is not None:
        steps = [json.loads(line) for line in episode.steps_file.read_text(encoding="utf-8").splitlines()]
    observations = [{"robot_state": s["state"]} for s in steps if "state" in s]
    return EpisodeTrace(
        identity=TraceIdentity(
            # The same episode gets the same id, so importing a file twice changes nothing.
            trace_id=str(
                uuid.uuid5(uuid.NAMESPACE_OID, f"{episode.run_id}/{model_id}/{episode.task_name}/{episode.episode}")
            ),
            eval_run_id=episode.run_id,
            benchmark=episode.suite,
            task_id=episode.task_name,
            task_instruction=episode.instruction,
            model_id=model_id,
            model_version="",
        ),
        scene=SceneConfig(scene_config=episode.start_scene, init_state=b"", replay_mode="reseed"),
        rollout=RolloutData(
            observations=observations[-10:],  # as TraceHook does
            actions=[s["action"] for s in steps if "action" in s],
            episode_length=episode.steps,
            success=episode.success,
            failure_step=None if episode.success else max(0, episode.steps - 10),
        ),
        # An episode ends on success or at the step limit, never on a detected mistake.
        labels=TraceLabels(failure_type=None if episode.success else "timeout"),
    )


def record(memory, episodes: list[HarnessEpisode], model_id: str) -> dict[str, tuple[int, int]]:
    """Store traces and per-task success rates in *memory*; return ``{task: (successes, runs)}``.

    Crashed episodes and unusable scenes are left out.  Episodes of SEPA-Eval scenes count toward the scene's rate but
    are not stored as traces, so that mutations always start from original tasks.
    """
    by_task: dict[str, list[HarnessEpisode]] = defaultdict(list)
    for episode in episodes:
        if episode.error is None and episode.invalid_scene is None:
            by_task[episode.task_name].append(episode)
    counts = {}
    for name, runs in by_task.items():
        for episode in runs:
            if episode.scene_id is None:
                memory.record_trace(to_trace(episode, model_id))
        counts[name] = sum(e.success for e in runs), len(runs)
        memory.record_model_task_result(
            model_id=model_id,
            task_id=name,
            benchmark=runs[0].suite,
            success_rate=counts[name][0] / len(runs),
            n_trials=len(runs),
            avg_episode_length=sum(e.steps for e in runs) / len(runs),
        )
    return counts
