"""
Pose Perturbation mutation operator.

Generates scene variants by sliding objects over their support surface and
turning them about the vertical axis.
"""

from __future__ import annotations

import copy
import logging
import math
import random
from itertools import combinations, product
from typing import Any, Iterable

from sepa_eval.mutation.base_operator import MutationError, MutationOperator
from sepa_eval.scenes import PLACEMENT_LIMITS_KEY, split_pose_key

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 1000


class PosePerturbation(MutationOperator):
    """Move and turn objects by configurable delta steps.

    For each combination of ``delta_pos`` x ``delta_rot_deg``, one candidate is
    produced in which every object is shifted by ``Uniform(-delta, +delta)`` in x
    and in y, and turned by ``Uniform(-delta_rot, +delta_rot)`` about the vertical
    axis.  Heights are kept, so objects stay on the surface they stood on.

    Scene config keys
    -----------------
    - ``<object>_pos`` / ``<object>_pose`` → x and y shifted
    - ``<object>_quat`` (w, x, y, z) / ``<object>_rot`` (euler) → turned about z
    - ``placement_limits`` (optional; recordings have it) → object radii and, if
      the robot cannot drive (LIBERO), its base.  When present, objects stacked on
      each other move together, no two objects are moved into each other, and none
      is moved beyond ``max_reach`` metres from the base.  Furniture is not
      covered: the loaded scene is checked for that.
    """

    name = "PosePerturbation"

    def __init__(
        self,
        delta_pos: list[float] = (0.02, 0.05, 0.10),
        delta_rot_deg: list[float] = (5.0, 15.0, 30.0),
        max_reach: float = 0.80,
    ) -> None:
        self.delta_pos = list(delta_pos)
        self.delta_rot_deg = list(delta_rot_deg)
        #: The Franka Panda's 0.855 m, less what a grasp from above costs.
        self.max_reach = max_reach

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        seed_scene_config: dict,
        seed_instruction: str,
        parent_task_id: str = "unknown",
        benchmark: str = "unknown",
        **kwargs: Any,
    ) -> list:
        """Generate one candidate per (delta_pos, delta_rot_deg) combination.

        Parameters
        ----------
        seed_scene_config:
            Source scene config dict, with the pose keys described above.
        seed_instruction:
            Task instruction string (unchanged across variants).
        parent_task_id:
            ID of the seed trace this mutation originates from.
        benchmark:
            Benchmark name (e.g. ``"libero_spatial"``).

        Returns
        -------
        list[CandidateTask]
            Fewer than one per combination if some leave no room for the objects.

        Raises
        ------
        MutationError
            If the seed holds no object positions, holds malformed ones, or leaves
            no room to move anything.
        """
        return self._candidates(
            self._moved_scenes(seed_scene_config, product(self.delta_pos, self.delta_rot_deg)),
            instruction=seed_instruction,
            parent_task_id=parent_task_id,
            benchmark=benchmark,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _candidates(self, moved_scenes: list[tuple[dict, dict]], **seed: str) -> list:
        return [self._make_candidate(scene_config=scene, mutation_params=move, **seed) for scene, move in moved_scenes]

    def _moved_scenes(
        self, seed_scene_config: dict, moves: Iterable[tuple[float, float]], retry: bool = True
    ) -> list[tuple[dict, dict]]:
        """``[(moved scene, {"delta_pos": ..., "delta_rot_deg": ...})]``, one for each of *moves* that found room.

        Without *retry*, a move that found no room is not tried again if it comes up again.
        """
        if not any((split_pose_key(key) or ("", ""))[1] == "pos" for key in seed_scene_config):
            raise MutationError(
                "the seed scene has no object positions (no `<object>_pos` keys), so there is nothing to move. "
                "Traces recorded before object poses were stored have to be recorded again."
            )

        scenes, no_room = [], set()
        for dp, dr in moves:
            if not retry and (dp, dr) in no_room:
                continue
            try:
                moved = self._perturb(seed_scene_config, dp, dr)
            except (TypeError, ValueError, KeyError) as exc:
                raise MutationError(f"{self.name} failed (delta_pos={dp}, delta_rot_deg={dr}): {exc}") from exc
            if moved is None:
                logger.warning("No free, reachable placement for delta_pos=%s, delta_rot_deg=%s; skipped.", dp, dr)
                no_room.add((dp, dr))
            else:
                scenes.append((moved, {"delta_pos": dp, "delta_rot_deg": dr}))
        if not scenes:
            raise MutationError("no free, reachable placement was found for the objects of this scene")
        return scenes

    def _perturb(self, config: dict, delta_pos: float, delta_rot_deg: float) -> dict | None:
        """Return a copy of *config* with its objects moved, or None if no allowed placement was found."""
        poses: dict[str, dict[str, tuple[str, list[float]]]] = {}  # object -> kind -> (key, value)
        for key, value in config.items():
            parsed = split_pose_key(key)
            if parsed is not None:
                obj, kind = parsed
                poses.setdefault(obj, {})[kind] = (key, [float(v) for v in value])

        before = {obj: pose["pos"][1] for obj, pose in poses.items() if "pos" in pose}
        limits = config.get(PLACEMENT_LIMITS_KEY) or {}
        stacks = _stacks(before, limits.get("radius", {}))
        stacks += [[obj] for obj in poses if obj not in before]  # orientation only

        for _ in range(_MAX_ATTEMPTS):
            moved: dict[str, list[float]] = {}
            for stack in stacks:
                moved.update(_move_stack(stack, poses, delta_pos, math.radians(delta_rot_deg)))
            after = {obj: moved[poses[obj]["pos"][0]] for obj in before}
            if self._allowed(before, after, limits):
                return {**copy.deepcopy(config), **moved}
        return None

    def _allowed(self, before: dict, after: dict, limits: dict) -> bool:
        """Objects may not come closer than touching, or leave the robot's reach, unless they already had."""
        slack = 1e-9
        radius = limits.get("radius", {})
        for a, b in combinations([obj for obj in after if obj in radius], 2):
            gap = min(radius[a] + radius[b], math.dist(before[a][:2], before[b][:2]))
            if math.dist(after[a][:2], after[b][:2]) < gap - slack:
                return False
        if base := limits.get("robot_base"):
            for obj, pos in after.items():
                if math.dist(pos[:2], base) > max(self.max_reach, math.dist(before[obj][:2], base)) + slack:
                    return False
        return True


def _stacks(positions: dict[str, list[float]], radius: dict[str, float]) -> list[list[str]]:
    """Group objects that stand on or in one another; each group is ordered bottom first."""
    stacks: list[list[str]] = []
    for obj in sorted(positions, key=lambda o: positions[o][2:3]):
        for stack in stacks:
            below = stack[0]
            # Side by side, their centres would be at least a radius apart.
            if math.dist(positions[obj][:2], positions[below][:2]) < min(radius.get(obj, 0.0), radius.get(below, 0.0)):
                stack.append(obj)
                break
        else:
            stacks.append([obj])
    return stacks


def _move_stack(stack: list[str], poses: dict, delta_pos: float, delta_rot: float) -> dict[str, list[float]]:
    """Shift a stack and turn it about its bottom object; return the new value of every pose key."""
    moved = {}
    if any("pos" in poses[obj] for obj in stack):
        x0, y0 = poses[stack[0]]["pos"][1][:2]
        dx, dy = random.uniform(-delta_pos, delta_pos), random.uniform(-delta_pos, delta_pos)
    turns = any(kind != "pos" for obj in stack for kind in poses[obj])
    yaw = random.uniform(-delta_rot, delta_rot) if turns else 0.0
    cos, sin = math.cos(yaw), math.sin(yaw)

    for obj in stack:
        for kind, (key, value) in poses[obj].items():
            if kind == "pos":
                x, y = value[0] - x0, value[1] - y0
                moved[key] = [x0 + dx + cos * x - sin * y, y0 + dy + sin * x + cos * y, *value[2:]]
            elif kind == "rot" and len(value) == 3:
                moved[key] = [*value[:2], value[2] + yaw]
            else:
                moved[key] = _turn_quat(value, yaw)
    return moved


def _turn_quat(quat: list[float], yaw: float) -> list[float]:
    """Turn a (w, x, y, z) quaternion by *yaw* about the world's vertical axis."""
    w, x, y, z = quat
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
