"""config.py — eval configs for vla-evaluation-harness (the YAML that ``vla-eval run --config`` takes)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import sepa_eval
from sepa_eval.replay import KITCHEN_KEY

BENCHMARK_CLASS = "sepa_eval.harness.benchmark:SepaLiberoBenchmark"
LIBERO_IMAGE = "ghcr.io/allenai/vla-evaluation-harness/libero:latest"
ROBOCASA_CLASS = "sepa_eval.harness.robocasa_benchmark:SepaRoboCasaBenchmark"
ROBOCASA_IMAGE = "ghcr.io/allenai/vla-evaluation-harness/robocasa365:latest"
#: The name results of RoboCasa365 are filed under, whichever of its tasks ran.
ROBOCASA = "robocasa365"
#: What ``--suite`` accepts for RoboCasa365: its 50 evaluation tasks (None), or some of them.
ROBOCASA_SUITES: dict[str, list[str] | None] = {
    ROBOCASA: None,
    # The benchmark's "Atomic-Seen" set: one skill each.
    f"{ROBOCASA}_atomic": [
        "CloseBlenderLid",
        "CloseFridge",
        "CloseToasterOvenDoor",
        "CoffeeSetupMug",
        "NavigateKitchen",
        "OpenCabinet",
        "OpenDrawer",
        "OpenStandMixerHead",
        "PickPlaceCounterToCabinet",
        "PickPlaceCounterToStove",
        "PickPlaceDrawerToCounter",
        "PickPlaceSinkToCounter",
        "PickPlaceToasterToCounter",
        "SlideDishwasherRack",
        "TurnOffStove",
        "TurnOnElectricKettle",
        "TurnOnMicrowave",
        "TurnOnSinkFaucet",
    ],
    # Those of them that are about a loose object, so that moving it changes the task.
    f"{ROBOCASA}_pick_place": [
        "CoffeeSetupMug",
        "PickPlaceCounterToCabinet",
        "PickPlaceCounterToStove",
        "PickPlaceDrawerToCounter",
        "PickPlaceSinkToCounter",
        "PickPlaceToasterToCounter",
    ],
}
#: LIBERO stores this many start states per task, and the harness fails episodes beyond them.
START_STATES = 50

#: Episode metric that carries the object poses an episode started from.
START_SCENE_KEY = "sepa_start_scene"
#: Episode metric that says why a scene is unusable; its episodes end at once and count for no model.
INVALID_SCENE_KEY = "sepa_invalid_scene"
#: Scene-config key with the number of the LIBERO task in its suite; instructions repeat within libero_90.
TASK_ID_KEY = "libero_task_id"
#: Episode metric with the instruction the model was given, where it differs from episode to episode.
INSTRUCTION_KEY = "sepa_instruction"

DEFAULT_SUITE = f"{ROBOCASA}_pick_place"

_CONTAINER_PATH = "/opt/sepa_eval"


def is_robocasa(benchmark: str) -> bool:
    """Whether a suite name, or the import string of a benchmark class, belongs to RoboCasa365 (else: LIBERO)."""
    return benchmark.startswith(ROBOCASA) or benchmark == ROBOCASA_CLASS or ".robocasa365." in benchmark


def scene_entry(candidate: Any) -> dict:
    """What the benchmark class needs to know about a CandidateTask (or any object with its fields)."""
    return {
        "scene_id": candidate.task_id,
        "instruction": candidate.instruction,
        "scene_config": candidate.scene_config,
    }


def benchmark_entry(
    suite: str, episodes: int, first_episode: int = 0, scenes: list[dict] | None = None, seed: int | None = None
) -> dict:
    """One entry of the config's ``benchmarks`` list.  Seeds default to those of the harness's own configs.

    *scenes* of RoboCasa365 have to come from one kitchen split; :func:`scene_entries` sorts them.
    """
    if is_robocasa(suite):
        return _robocasa_entry(suite, episodes, first_episode, scenes, seed or 0)
    if first_episode + episodes > START_STATES:
        raise ValueError(
            f"{first_episode + episodes} runs per task were asked for, but LIBERO has {START_STATES} start states."
        )
    params: dict[str, Any] = {"suite": suite, "seed": 7 if seed is None else seed, "num_steps_wait": 10}
    if first_episode:
        params["first_episode"] = first_episode
    if scenes is not None:
        params["scenes"] = scenes
    return _entry(BENCHMARK_CLASS, suite, episodes, params)


def _robocasa_entry(suite: str, episodes: int, first_episode: int, scenes: list[dict] | None, seed: int) -> dict:
    params: dict[str, Any] = {"split": "pretrain", "seed": seed}
    if first_episode:
        params["first_episode"] = first_episode
    if scenes is not None:
        params |= {"split": _split(scenes[0]["scene_config"]), "scenes": scenes}
        if params["split"] != "pretrain":
            suite += f"_{params['split']}"  # entries of one config need different names
    elif suite not in ROBOCASA_SUITES:
        raise ValueError(f"Unknown suite {suite!r}; for RoboCasa365 there are {', '.join(ROBOCASA_SUITES)}.")
    elif tasks := ROBOCASA_SUITES[suite]:
        params["tasks"] = list(tasks)
    return {**_entry(ROBOCASA_CLASS, suite, episodes, params), "action_dim": 12}


def _entry(benchmark_class: str, name: str, episodes: int, params: dict) -> dict:
    first_episode = params.get("first_episode")
    return {
        "benchmark": benchmark_class,
        "subname": f"{name}_from{first_episode}" if first_episode else name,
        "episodes_per_task": episodes,
        "params": params,
        # Spelled out because results.py looks for these files; the same as the harness's default.
        "recording": {"filename_stem": "{benchmark_safe_name}/task{task_idx:04d}_ep{episode_id:04d}_{status}"},
    }


def eval_config(benchmarks: list[dict], base: dict | None = None) -> dict:
    """A complete eval config.

    *base* is a config of your own, for example one with ``docker.gpus`` or ``render: cpu``; its ``benchmarks`` are
    replaced.  The harness's image does not contain SEPA-Eval, so this package is mounted into the container.

    Raises ValueError for LIBERO together with RoboCasa365: a config has one image, and each has its own.
    """
    robocasa = {is_robocasa(b["benchmark"]) for b in benchmarks}
    if len(robocasa) > 1:
        raise ValueError("LIBERO and RoboCasa365 cannot share an eval config: each has its own Docker image.")
    config = copy.deepcopy(base or {})
    config.setdefault("server", {"url": "ws://localhost:8000"})
    docker = config["docker"] = dict(config.get("docker") or {})
    if not docker.get("build"):
        docker.setdefault("image", ROBOCASA_IMAGE if True in robocasa else LIBERO_IMAGE)
    package = Path(sepa_eval.__file__).resolve().parent
    docker["volumes"] = [*(docker.get("volumes") or []), f"{package}:{_CONTAINER_PATH}/{package.name}:ro"]
    docker["env"] = [*(docker.get("env") or []), f"PYTHONPATH={_CONTAINER_PATH}"]
    config["benchmarks"] = benchmarks
    return config


def scene_entries(candidates: Iterable[Any], episodes: int, first_episode: int = 0) -> list[dict]:
    """``benchmarks`` entries that run *candidates*: one per LIBERO suite, and one per kitchen split of RoboCasa365."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for candidate in candidates:
        key = candidate.benchmark, _split(candidate.scene_config)
        groups.setdefault(key, []).append(scene_entry(candidate))
    return [benchmark_entry(suite, episodes, first_episode, scenes) for (suite, _), scenes in groups.items()]


def _split(scene_config: dict) -> str:
    return scene_config.get(KITCHEN_KEY, {}).get("split", "pretrain")


def scenes_config(candidates: Iterable[Any], episodes: int = START_STATES, base: dict | None = None) -> dict:
    """Eval config that runs *candidates* as a benchmark."""
    return eval_config(scene_entries(candidates, episodes), base)
