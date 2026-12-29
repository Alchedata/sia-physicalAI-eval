"""
scenes.py — how a scene config names object poses, and how much two scenes differ.

Any benchmark can use this: a scene config is a dict in which ``<object>_pos`` / ``<object>_pose`` hold a position in
metres, ``<object>_quat`` a (w, x, y, z) quaternion, and ``<object>_rot`` Euler angles in radians.  Everything else in it
is up to the benchmark.

Two scenes can be compared if they only differ in where their objects are: same benchmark, same instruction, same
objects, and nothing else changed (distractors, materials, ...).  :func:`setting` returns a key that is equal for such
scenes, and :func:`difference` then says how far apart they are.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from numbers import Real
from typing import Any

#: scene_config key holding object sizes and the robot base, for mutation operators that move objects.
PLACEMENT_LIMITS_KEY = "placement_limits"

_POSE_SUFFIXES = ("_pos", "_pose")
_QUAT_SUFFIX = "_quat"
_ROT_SUFFIX = "_rot"
_LENGTHS = {"pos": (2, 3), "quat": (4,), "rot": (3,)}


def euler_to_quat(euler: Sequence[float]) -> list[float]:
    """Convert XYZ-order euler angles (radians) to a (w, x, y, z) quaternion."""
    roll, pitch, yaw = float(euler[0]), float(euler[1]), float(euler[2])
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def split_pose_key(key: str) -> tuple[str, str] | None:
    """Return (object_name, kind) for a recognised pose key, else None."""
    for suffix in _POSE_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], "pos"
    if key.endswith(_QUAT_SUFFIX):
        return key[: -len(_QUAT_SUFFIX)], "quat"
    if key.endswith(_ROT_SUFFIX):
        return key[: -len(_ROT_SUFFIX)], "rot"
    return None


def _pose_key(key: str, value: Any) -> tuple[str, str] | None:
    """(object, "pos" | "quat" | "rot") if the entry is a pose, else None."""
    parsed = split_pose_key(key)
    if parsed is None or not hasattr(value, "__len__") or len(value) not in _LENGTHS[parsed[1]]:
        return None
    return parsed if all(isinstance(v, Real) and math.isfinite(v) for v in value) else None


def setting(scene: Any) -> str:
    """Everything about a scene except its object poses, as a string that is equal for comparable scenes.

    *scene* has ``benchmark``, ``instruction``, and ``scene_config``, such as a CandidateTask.
    """
    objects, rest = [], {}
    for key, value in scene.scene_config.items():
        if _pose_key(key, value):
            objects.append((key, len(value)))
        elif key != PLACEMENT_LIMITS_KEY:  # sizes measured from the scene, not a choice
            rest[key] = value
    instruction = " ".join(scene.instruction.lower().split())
    return json.dumps([scene.benchmark, instruction, sorted(objects), rest], sort_keys=True, default=str)


def positions(scene_config: dict) -> dict[str, list[float]]:
    """``{object: [x, y(, z)]}``"""
    keys = {key: _pose_key(key, value) for key, value in scene_config.items()}
    return {parsed[0]: list(scene_config[key]) for key, parsed in keys.items() if parsed and parsed[1] == "pos"}


def orientations(scene_config: dict) -> dict[str, list[float]]:
    """``{object: [w, x, y, z]}``"""
    result = {}
    for key, value in scene_config.items():
        if (parsed := _pose_key(key, value)) and parsed[1] != "pos":
            result[parsed[0]] = euler_to_quat(value) if parsed[1] == "rot" else list(value)
    return result


def difference(a: dict, b: dict) -> tuple[float, float]:
    """Largest shift (metres) and largest turn (radians) of any object between two scene configs of one setting."""
    pos_a, pos_b, quat_a, quat_b = positions(a), positions(b), orientations(a), orientations(b)
    shift = max((math.dist(pos_a[obj], pos_b[obj]) for obj in pos_a), default=0.0)
    turn = max((_angle(quat_a[obj], quat_b[obj]) for obj in quat_a), default=0.0)
    return shift, turn


def _angle(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle between two orientations; q and -q are the same one."""
    dot = abs(sum(x * y for x, y in zip(a, b, strict=True))) / (math.hypot(*a) * math.hypot(*b) or 1.0)
    return 2 * math.acos(min(1.0, dot))
