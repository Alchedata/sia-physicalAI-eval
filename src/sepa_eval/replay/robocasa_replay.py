"""
robocasa_replay.py — record where the objects of a RoboCasa365 kitchen stand, and start the same kitchen with them moved.

RoboCasa has no stored start states.  Every episode builds a kitchen from a seed: layout, style, furniture, objects, and
poses all come from the env's random generator.  So a scene is recorded as the seed plus the resting pose of every
object, and it is rebuilt by resetting with that seed and putting the recorded (or mutated) poses in place of the drawn
ones.

The poses are swapped in during RoboCasa's own reset, right before it writes them into the simulator.  Everything after
that is RoboCasa's: placing the robot, letting objects settle, and reading the first observation.  The robot's start
position is drawn by RoboCasa's rule too, from a second seed, ``trial``, so runs of one scene are not copies of each
other.

Written against RoboCasa 1.0.1 and robosuite 1.5.2 by reading their code, and tested on a stand-in
(tests/fake_robocasa.py).  It has **not** been run in RoboCasa yet.  RoboCasa is not needed to import this module.
"""

from __future__ import annotations

from typing import Any

from sepa_eval.replay.libero_replay import (
    InvalidSceneError,
    ReplayError,
    capture_scene_config,
    check_scene_settled,
    unsupported_changes,
)
from sepa_eval.scenes import PLACEMENT_LIMITS_KEY, orientations, positions, split_pose_key

#: scene_config key that says which kitchen the objects are in: how to build it, and what has to come out.
KITCHEN_KEY = "kitchen"

#: The method of RoboCasa's Kitchen that runs last before object poses are written and the robot is placed.
_LAST_STEP_BEFORE_PLACING = "_update_sliding_fxtr_obj_placement"


def find_kitchen(env: Any) -> Any:
    """The robosuite env inside *env*, which may be wrapped by Gymnasium and by RoboCasa's own wrapper."""
    seen = []
    while env is not None and all(env is not e for e in seen):
        # RoboCasa's Gymnasium wrapper forwards unknown attributes, so ask each object only for what it holds itself.
        if "object_placements" in getattr(env, "__dict__", {}):
            return env
        seen.append(env)
        env = getattr(env, "__dict__", {}).get("env")
    raise ReplayError("This is not a RoboCasa kitchen env: nothing in it has `object_placements`.")


def reset_kitchen(env: Any, seed: int, scene_config: dict | None = None, trial: int = 0, check: bool = True) -> Any:
    """Reset RoboCasa's Gymnasium env to the kitchen of *seed* and return the first observation.

    With a *scene_config*, that scene's kitchen is built instead (*seed* is ignored) and its objects stand where the
    config puts them.  *trial* then selects the robot's start position.

    Raises ``InvalidSceneError`` if the objects do not stay there, and ``ReplayError`` if the scene cannot be loaded, for
    example because this version of RoboCasa builds another kitchen from the seed.  With *check* off, the first is left
    to the caller, who then still gets the observation.
    """
    if scene_config is None:
        return env.reset(seed=seed)[0]

    import numpy as np

    recorded = scene_config.get(KITCHEN_KEY)
    if not recorded:
        raise ReplayError(f"The scene does not say which kitchen it belongs to (no `{KITCHEN_KEY}` entry).")
    if problems := unsupported_changes(scene_config):
        raise ReplayError(f"Cannot load the scene: {'; '.join(problems)}")
    kitchen = find_kitchen(env)
    original = getattr(kitchen, _LAST_STEP_BEFORE_PLACING, None)
    if original is None:
        raise ReplayError(f"This version of RoboCasa has no `{_LAST_STEP_BEFORE_PLACING}`; scenes cannot be loaded.")
    placed = False

    def put_objects() -> None:
        nonlocal placed
        original()
        _check_same_kitchen(recorded, describe_kitchen(kitchen))
        _replace_placements(kitchen.object_placements, scene_config)
        kitchen.rng = np.random.default_rng([recorded["seed"], trial])
        placed = True

    setattr(kitchen, _LAST_STEP_BEFORE_PLACING, put_objects)
    try:
        obs = env.reset(seed=recorded["seed"])[0]
    finally:
        delattr(kitchen, _LAST_STEP_BEFORE_PLACING)  # uncovers the class's own method again
    if not placed:
        raise ReplayError("RoboCasa no longer places objects the way this module expects; scene not loaded.")
    if check:
        check_scene_settled(kitchen, scene_config)
    return obs


def capture_kitchen(env: Any, task: str, seed: int, split: str = "pretrain") -> dict:
    """The scene *env* is in, right after a reset with *seed*, as a scene config that :func:`reset_kitchen` can load.

    Holds ``<object>_pos`` and ``<object>_quat`` (w, x, y, z) for every object, their sizes, and the kitchen.  The sizes
    are what keeps moved objects apart (see ``PosePerturbation``).
    """
    kitchen = find_kitchen(env)
    objects = kitchen.object_placements
    config = {}
    for key, value in capture_scene_config(kitchen).items():
        parsed = split_pose_key(key)
        if parsed is None or parsed[0] in objects:  # furniture may have loose parts, which are not ours to place
            config[key] = value
    if radius := config.get(PLACEMENT_LIMITS_KEY, {}).get("radius"):
        # Without LIBERO's limit on the distance to the robot's base: this robot drives, and starts somewhere else in
        # every run.  Whether a scene can be solved is for the runs to show.
        config[PLACEMENT_LIMITS_KEY] = {"radius": {name: r for name, r in radius.items() if name in objects}}
    config[KITCHEN_KEY] = {"task": task, "split": split, "seed": int(seed), **describe_kitchen(kitchen)}
    return config


def describe_kitchen(kitchen: Any) -> dict:
    """What tells one kitchen from another: layout, style, and the model file of every object."""
    objects = {}
    for cfg in kitchen.object_cfgs:
        # The part of the path that does not depend on where RoboCasa is installed.
        objects[cfg["name"]] = cfg["info"]["mjcf_path"].replace("\\", "/").split("/objects/")[-1]
    return {"layout": int(kitchen.layout_id), "style": int(kitchen.style_id), "objects": objects}


def _check_same_kitchen(recorded: dict, built: dict) -> None:
    differences = [key for key, value in built.items() if recorded.get(key) != value]
    if differences:
        raise ReplayError(
            f"Seed {recorded['seed']} of {recorded.get('task')} builds another kitchen here than when the scene was "
            f"recorded (different: {', '.join(differences)}). Use the RoboCasa version and assets it was recorded with."
        )


def _replace_placements(placements: dict, scene_config: dict) -> None:
    """Overwrite the poses in RoboCasa's ``{name: (position, quaternion, object)}``."""
    pos, quat = positions(scene_config), orientations(scene_config)
    if unknown := sorted((set(pos) | set(quat)) - set(placements)):
        raise ReplayError(f"Cannot load the scene: the kitchen has no object named {', '.join(unknown)}.")
    if missing := sorted(set(placements) - set(pos)):
        raise ReplayError(f"Cannot load the scene: it does not say where {', '.join(missing)} stands.")
    for name, (_, old_quat, obj) in placements.items():
        placements[name] = (tuple(pos[name]), tuple(quat.get(name, old_quat)), obj)


__all__ = [
    "KITCHEN_KEY",
    "InvalidSceneError",
    "ReplayError",
    "capture_kitchen",
    "describe_kitchen",
    "find_kitchen",
    "reset_kitchen",
]
