"""config.py — eval configs for vla-evaluation-harness (the YAML that ``vla-eval run --config`` takes)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import sepa_eval

BENCHMARK_CLASS = "sepa_eval.harness.benchmark:SepaLiberoBenchmark"
LIBERO_IMAGE = "ghcr.io/allenai/vla-evaluation-harness/libero:latest"
#: LIBERO stores this many start states per task, and the harness fails episodes beyond them.
START_STATES = 50

#: Episode metric that carries the object poses an episode started from.
START_SCENE_KEY = "sepa_start_scene"
#: Episode metric that says why a scene is unusable; its episodes end at once and count for no model.
INVALID_SCENE_KEY = "sepa_invalid_scene"
#: Scene-config key with the number of the LIBERO task in its suite; instructions repeat within libero_90.
TASK_ID_KEY = "libero_task_id"

_CONTAINER_PATH = "/opt/sepa_eval"


def scene_entry(candidate: Any) -> dict:
    """What the benchmark class needs to know about a CandidateTask (or any object with its fields)."""
    return {
        "scene_id": candidate.task_id,
        "instruction": candidate.instruction,
        "scene_config": candidate.scene_config,
    }


def benchmark_entry(
    suite: str, episodes: int, first_episode: int = 0, scenes: list[dict] | None = None, seed: int = 7
) -> dict:
    """One entry of the config's ``benchmarks`` list.  Seed and settling follow the harness's own LIBERO configs."""
    if first_episode + episodes > START_STATES:
        raise ValueError(
            f"{first_episode + episodes} runs per task were asked for, but LIBERO has {START_STATES} start states."
        )
    params: dict[str, Any] = {"suite": suite, "seed": seed, "num_steps_wait": 10}
    if first_episode:
        params["first_episode"] = first_episode
    if scenes is not None:
        params["scenes"] = scenes
    return {
        "benchmark": BENCHMARK_CLASS,
        "subname": f"{suite}_from{first_episode}" if first_episode else suite,
        "episodes_per_task": episodes,
        "params": params,
        # Spelled out because results.py looks for these files; the same as the harness's default.
        "recording": {"filename_stem": "{benchmark_safe_name}/task{task_idx:04d}_ep{episode_id:04d}_{status}"},
    }


def eval_config(benchmarks: list[dict], base: dict | None = None) -> dict:
    """A complete eval config.

    *base* is a config of your own, for example one with ``docker.gpus`` or ``render: cpu``; its ``benchmarks`` are
    replaced.  The harness's image does not contain SEPA-Eval, so this package is mounted into the container.
    """
    config = copy.deepcopy(base or {})
    config.setdefault("server", {"url": "ws://localhost:8000"})
    docker = config["docker"] = dict(config.get("docker") or {})
    if not docker.get("build"):
        docker.setdefault("image", LIBERO_IMAGE)
    package = Path(sepa_eval.__file__).resolve().parent
    docker["volumes"] = [*(docker.get("volumes") or []), f"{package}:{_CONTAINER_PATH}/{package.name}:ro"]
    docker["env"] = [*(docker.get("env") or []), f"PYTHONPATH={_CONTAINER_PATH}"]
    config["benchmarks"] = benchmarks
    return config


def scenes_config(candidates: list[Any], episodes: int = START_STATES, base: dict | None = None) -> dict:
    """Eval config that runs *candidates* as a benchmark, one entry per LIBERO suite."""
    by_suite: dict[str, list[dict]] = {}
    for candidate in candidates:
        by_suite.setdefault(candidate.benchmark, []).append(scene_entry(candidate))
    return eval_config([benchmark_entry(suite, episodes, scenes=s) for suite, s in by_suite.items()], base)
