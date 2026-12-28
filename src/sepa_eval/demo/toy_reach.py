"""
toy_reach.py — a tiny 2D reaching task that drives the real SEPA-Eval loop.

This is a toy, not a robot simulator: a point gripper moves over a flat table
and has to close on a cup.  Nothing here is scripted to succeed or fail, though.
Every episode is rolled out, and the failures, clusters, mutations, and gate
decisions come from the same code paths a real benchmark uses.

Two hand-written policies stand in for models:

  * ``reactive``  — goes to where the cup is
  * ``memorized`` — mostly goes to where the cup was during "training", the way
    an overfit policy scores well on a fixed benchmark

It is also the shortest example of plugging your own environment into SEPA-Eval:
implement the four ``BenchmarkAdapter`` methods and an ``eval_fn``.
"""

from __future__ import annotations

import math
import random
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sepa_eval.critics import RobustnessCritic, SafetyCritic
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import EpisodeTrace, RolloutData, SceneConfig, TraceIdentity
from sepa_eval.mining import FailureClassifier, FailureClusterer, SeedExtractor
from sepa_eval.mutation import DistractorAdd, PosePerturbation
from sepa_eval.orchestrator import EvolutionCycleResult, EvolutionLoopOrchestrator
from sepa_eval.promotion import (
    DiscriminativePowerGate,
    HumanReviewGate,
    PromotionPipeline,
    RedundancyGate,
    ReproducibilityGate,
    SolvabilityGate,
)
from sepa_eval.reporting import ReportGenerator

BENCHMARK = "toy_reach"
TASK_ID = "reach_cup"
INSTRUCTION = "close the gripper on the cup"

NOMINAL_CUP = (0.30, 0.25)  # metres; where the cup sat during "training"
ARM_REACH = 0.50  # the gripper cannot leave this radius around the base at (0, 0)
GRASP_TOLERANCE = 0.025
CUP_JITTER = 0.045  # each trial shifts the cup by up to this much per axis
DISTRACTOR_RING = 0.08  # distractors sit on a circle this far from the cup
STEP_SIZE = 0.05
MAX_STEPS = 40


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class ToyReachEnv:
    """BenchmarkAdapter for the toy table.  An action is ``[dx, dy, close]``: a move in [-1, 1] and 1 to close."""

    PROTOCOL_VERSION: str = "1.0"

    def __init__(self, scene_config: dict) -> None:
        self._scene = dict(scene_config)
        self._cup = tuple(self._scene["cup_pos"])
        n = len(self._scene.get("distractors", []))
        self._distractors = [
            (
                self._cup[0] + DISTRACTOR_RING * math.cos(2 * math.pi * i / n),
                self._cup[1] + DISTRACTOR_RING * math.sin(2 * math.pi * i / n),
            )
            for i in range(n)
        ]
        self.reset()

    def reset(self) -> dict:
        self._pos = [0.0, 0.0]
        self._closed = 0.0
        self._t = 0
        return self._obs()

    def step(self, action: Any) -> tuple[dict, bool, dict]:
        dx, dy, close = (max(-1.0, min(1.0, float(a))) for a in action)
        x, y = self._pos[0] + dx * STEP_SIZE, self._pos[1] + dy * STEP_SIZE
        radius = math.hypot(x, y)
        if radius > ARM_REACH:
            x, y = x * ARM_REACH / radius, y * ARM_REACH / radius
        self._pos = [x, y]
        self._closed = 1.0 if close > 0 else 0.0
        self._t += 1
        success = bool(self._closed) and math.dist(self._pos, self._cup) <= GRASP_TOLERANCE
        return self._obs(), success or self._t >= MAX_STEPS, {"success": success}

    def get_task_id(self) -> str:
        return TASK_ID

    def get_scene_config(self) -> dict:
        return dict(self._scene)

    def _obs(self) -> dict:
        return {
            "gripper_pos": list(self._pos),
            "gripper_state": [self._closed],
            "cup_pos": list(self._cup),
            "object_positions": [list(self._cup), *(list(d) for d in self._distractors)],
            "num_distractors": len(self._distractors),
        }


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


def _reactive_target(obs: dict) -> tuple[float, float]:
    return tuple(obs["cup_pos"])


def _memorized_target(obs: dict) -> tuple[float, float]:
    # Looks at whichever object is nearest the remembered spot, and only corrects 30% of the way to it.
    seen = min(obs["object_positions"], key=lambda p: math.dist(p, NOMINAL_CUP))
    return tuple(n + 0.3 * (s - n) for n, s in zip(NOMINAL_CUP, seen, strict=True))


POLICIES: dict[str, Callable[[dict], tuple[float, float]]] = {
    "reactive": _reactive_target,
    "memorized": _memorized_target,
}


def _act(obs: dict, model_id: str) -> list[float]:
    """Move to the policy's target, then close; reopen and retry after a miss."""
    target = POLICIES[model_id](obs)
    dx, dy = (t - p for t, p in zip(target, obs["gripper_pos"], strict=True))
    distance = math.hypot(dx, dy)
    if distance > 0.005:
        scale = min(1.0, distance / STEP_SIZE) / distance
        return [dx * scale, dy * scale, 0.0]
    return [0.0, 0.0, 0.0 if obs["gripper_state"][0] else 1.0]


# ---------------------------------------------------------------------------
# eval_fn: the one callable the orchestrator and the promotion gates need
# ---------------------------------------------------------------------------


def make_eval_fn(memory: EvalMemory, rng: random.Random, run_id: str) -> Callable[..., float]:
    """Return ``eval_fn(candidate, model_id, n_trials) -> success rate``.

    Without a candidate it evaluates the base task and records every episode,
    which is what the DIAGNOSE step mines.  With one it evaluates the mutated scene.
    """
    classifier = FailureClassifier()
    totals: dict[tuple[str, str], list[int]] = {}  # (task, model) -> successes, runs, steps over all calls

    def eval_fn(candidate: Any = None, model_id: str = "reactive", n_trials: int = 1, **_: Any) -> float:
        base_scene = candidate.scene_config if candidate is not None else {"cup_pos": list(NOMINAL_CUP)}
        task_id = candidate.task_id if candidate is not None else TASK_ID
        steps = successes = 0
        for _trial in range(n_trials):
            scene = {
                **base_scene,
                "cup_pos": [c + rng.uniform(-CUP_JITTER, CUP_JITTER) for c in base_scene["cup_pos"]],
            }
            rollout = _rollout(ToyReachEnv(scene), model_id)
            successes += rollout.success
            steps += rollout.episode_length
            if candidate is None:
                trace = EpisodeTrace(
                    identity=TraceIdentity(
                        trace_id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
                        eval_run_id=run_id,
                        benchmark=BENCHMARK,
                        task_id=TASK_ID,
                        task_instruction=INSTRUCTION,
                        model_id=model_id,
                        model_version="toy",
                    ),
                    scene=SceneConfig(scene_config=scene, init_state=b""),
                    rollout=rollout,
                )
                if not rollout.success:
                    classifier.classify_and_update(trace)
                memory.record_trace(trace)
        total = totals.setdefault((task_id, model_id), [0, 0, 0])
        for i, value in enumerate((successes, n_trials, steps)):
            total[i] += value
        memory.record_model_task_result(
            model_id=model_id,
            task_id=task_id,
            benchmark=BENCHMARK,
            success_rate=total[0] / total[1],
            n_trials=total[1],
            avg_episode_length=total[2] / total[1],
        )
        return successes / n_trials

    return eval_fn


def _rollout(env: ToyReachEnv, model_id: str) -> RolloutData:
    obs, done, info = env.reset(), False, {}
    observations, actions = [], []
    while not done:
        action = _act(obs, model_id)
        obs, done, info = env.step(action)
        observations.append(obs)
        actions.append(action)
    return RolloutData(
        observations=observations,
        actions=actions,
        episode_length=len(actions),
        success=info["success"],
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


@dataclass
class DemoResult:
    cycle: EvolutionCycleResult
    base_success: dict[str, float]
    base_runs: dict[str, int]
    failure_types: dict[str, int]
    #: One row per candidate: mutation operator, final status, and per-model success rate and number of runs.
    candidates: list[dict]
    report_path: Path


def run_demo(output_dir: str | Path, seed: int = 0, n_trials: int = 40) -> DemoResult:
    """Run one evolution cycle on the toy task and write everything under *output_dir*."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed)  # the mutation operators draw from the global generator
    memory = EvalMemory(db_path=str(out / "eval.db"), memory_dir=str(out / "traces"))
    try:
        models = list(POLICIES)
        for model_id in models:
            memory.register_model(model_id, framework="toy", checkpoint="", benchmarks=[BENCHMARK])

        orchestrator = EvolutionLoopOrchestrator(
            memory=memory,
            clusterer=FailureClusterer(),
            seed_extractor=SeedExtractor(memory=memory),
            mutation_engine=[PosePerturbation(), DistractorAdd()],
            promotion_pipeline=PromotionPipeline(
                gates=[
                    SolvabilityGate(),
                    ReproducibilityGate(),
                    RedundancyGate(),
                    DiscriminativePowerGate(),
                    HumanReviewGate(queue_path=str(out / "human_review_queue.jsonl")),
                ],
                run_inline=True,
            ),
            report_generator=ReportGenerator(memory=memory),
            config={"orchestrator": {"n_trials_per_task": n_trials}, "gate_kwargs": {"promoted_embeddings": []}},
            log_path=str(out / "evolution_loop_log.jsonl"),
            metrics_path=str(out / "sepa_eval_metrics.json"),
            critics={"safety": SafetyCritic(), "robustness": RobustnessCritic()},
        )
        cycle = orchestrator.run_cycle(
            eval_fn=make_eval_fn(memory, random.Random(seed), run_id=f"demo-seed{seed}"), model_ids=models
        )

        rates: dict[str, dict[str, float]] = {}
        runs: dict[str, dict[str, int]] = {}
        for row in memory.query("SELECT task_id, model_id, success_rate, n_trials FROM model_task_results"):
            rates.setdefault(row["task_id"], {})[row["model_id"]] = row["success_rate"]
            runs.setdefault(row["task_id"], {})[row["model_id"]] = row["n_trials"]
        candidates = [
            {
                "task_id": row["task_id"],
                "mutation": row["mutation_lineage"],
                "status": row["promotion_status"],
                "success_rate": rates.get(row["task_id"], {}),
                "runs": runs.get(row["task_id"], {}),
            }
            for row in memory.query("SELECT * FROM tasks ORDER BY created_at")
        ]
        failure_types = Counter(row["failure_type"] or "unclassified" for row in memory.get_failures())
        return DemoResult(
            cycle=cycle,
            base_success=rates.get(TASK_ID, {}),
            base_runs=runs.get(TASK_ID, {}),
            failure_types=dict(failure_types),
            candidates=candidates,
            report_path=out / f"report_{cycle.cycle_id}.md",
        )
    finally:
        memory.close()
