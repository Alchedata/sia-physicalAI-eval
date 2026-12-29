"""
libero_replay.py — turn SEPA-Eval mutated ``scene_config`` dicts into LIBERO init states.

Background
----------
LIBERO evaluation restores episodes with ``env.set_init_state(state)`` where
``state`` is a *flattened MuJoCo sim state*: ``[time(1), qpos(nq), qvel(nv)]``
(see ``LIBERO/libero/libero/envs/env_wrapper.py`` — ``get_sim_state`` /
``regenerate_obs_from_state``).  Every movable LIBERO object owns a free joint
whose qpos slice is 7 numbers: ``(x, y, z, qw, qx, qy, qz)``.

:func:`capture_scene_config` reads those poses out of a live env when an episode is
recorded.  SEPA-Eval mutation operators (``PosePerturbation``) then emit *absolute* perturbed
values under keys named ``<object>_pos`` / ``<object>_pose`` (len-3 position),
``<object>_quat`` (len-4 quaternion) and ``<object>_rot`` (len-3 euler, radians).
This module writes those values into the flattened init-state vector so the
mutated scene can be replayed deterministically.  :func:`check_scene_settled`
confirms, after a few simulator steps, that the objects are still there.

DistractorAdd caveat
--------------------
A compiled MuJoCo model cannot grow new bodies at ``set_init_state`` time, so
``DistractorAdd`` entries **cannot** be realised via the init-state vector.
Instead we generate a mutated BDDL problem file (textual injection of extra
same-category objects + placement regions) and the caller must rebuild the env
from the new BDDL file.  When BDDL regeneration is not possible the replay
*degrades gracefully*: the pose portion is still applied, the distractor
portion is skipped, and the degradation is recorded in the returned info dict
and via ``logging`` so downstream reporting can flag partially-replayed scenes.

LIBERO itself is **not** required at import time; only the env-building helper
``make_env_with_distractors`` needs it and raises a clear ``RuntimeError``
when the library is missing.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import re
from typing import Any, Iterable, Sequence

from sepa_eval.scenes import PLACEMENT_LIMITS_KEY, euler_to_quat, split_pose_key

logger = logging.getLogger(__name__)

#: number of leading elements in a flattened MuJoCo state before qpos (time).
MUJOCO_TIME_DIM = 1
#: free-joint qpos layout: 3 position + 4 quaternion (w, x, y, z).
FREE_JOINT_QPOS_DIM = 7

#: how far (metres) an object may drift from its configured position while the scene settles.
SETTLE_TOLERANCE = 0.01
#: how far (degrees) it may lean over meanwhile; turning about the vertical axis does not count.
LEAN_TOLERANCE_DEG = 10.0
#: LIBERO's start states hold objects several cm above their resting place.  Like AlphaBrain and AI2's harness,
#: wait this many steps with this action for them to drop before the policy takes over.
SETTLE_STEPS = 10
IDLE_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
#: MaterialSwap output; nothing here can apply it to a compiled model yet.
_MATERIAL_KEYS = ("material", "texture", "friction_coeff")


class ReplayError(RuntimeError):
    """Raised when a scene config cannot be replayed into a LIBERO env."""


class InvalidSceneError(ReplayError):
    """Raised when a scene loads but physics does not leave its objects where the config puts them."""


def _libero_available() -> bool:
    return importlib.util.find_spec("libero") is not None


# ---------------------------------------------------------------------------
# Pure state-vector math (no LIBERO / MuJoCo dependency)
# ---------------------------------------------------------------------------


def apply_scene_config_to_init_state(
    init_state: Sequence[float],
    scene_config: dict,
    object_addr: dict[str, int],
    time_dim: int = MUJOCO_TIME_DIM,
) -> tuple[list[float], dict]:
    """Write pose values from ``scene_config`` into a flattened init-state vector.

    Parameters
    ----------
    init_state:
        Flattened MuJoCo state ``[time..., qpos..., qvel...]`` (list or ndarray).
    scene_config:
        Mutated scene config.  Keys ``<obj>_pos``/``<obj>_pose`` (len 3),
        ``<obj>_quat`` (len 4, wxyz) and ``<obj>_rot`` (len 3 euler radians)
        are applied; all other keys are ignored.
    object_addr:
        Maps object name -> index *within the flattened state vector* where the
        object's 7-dim free-joint qpos slice starts (i.e. already offset by
        ``time_dim``).  Use :func:`resolve_object_addresses` to build this from
        a live env, or supply it directly in tests.
    time_dim:
        Kept for callers that pass qpos-relative addresses; when an address is
        smaller than ``time_dim`` it is treated as qpos-relative and shifted.

    Returns
    -------
    (new_state, info)
        ``new_state`` is a plain ``list[float]`` copy with poses applied.
        ``info`` records ``applied`` and ``skipped`` key lists.
    """
    state = [float(v) for v in init_state]
    applied: list[str] = []
    skipped: list[str] = []

    for key, value in scene_config.items():
        parsed = split_pose_key(key)
        if parsed is None:
            continue
        obj_name, kind = parsed
        if obj_name not in object_addr:
            skipped.append(key)
            continue
        try:
            value = [float(v) for v in value]
        except (TypeError, ValueError):
            skipped.append(key)
            continue

        addr = object_addr[obj_name]
        if addr + FREE_JOINT_QPOS_DIM > len(state):
            raise ReplayError(f"Object '{obj_name}' qpos address {addr} out of bounds for state of length {len(state)}.")

        if kind == "pos":
            if len(value) < 3:
                skipped.append(key)
                continue
            state[addr : addr + 3] = value[:3]
        elif kind == "quat":
            if len(value) != 4:
                skipped.append(key)
                continue
            state[addr + 3 : addr + 7] = _normalize_quat(value)
        else:  # rot (euler radians)
            if len(value) != 3:
                skipped.append(key)
                continue
            state[addr + 3 : addr + 7] = euler_to_quat(value)
        applied.append(key)

    return state, {"applied": applied, "skipped": skipped}


def _normalize_quat(quat: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in quat))
    if norm < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return [float(v) / norm for v in quat]


# ---------------------------------------------------------------------------
# Live-env helpers (duck-typed; require a mujoco-backed LIBERO env)
# ---------------------------------------------------------------------------


def resolve_object_addresses(env: Any, time_dim: int = MUJOCO_TIME_DIM) -> dict[str, int]:
    """Map object names to their free-joint qpos start index in the *flattened* state.

    Works with any duck-typed LIBERO ``ControlEnv``/``OffScreenRenderEnv``-like
    object exposing ``env.sim.model`` with ``joint_names``,
    ``get_joint_qpos_addr(name)`` and free-joint naming ``<object_name>_joint0``
    (LIBERO convention).  Raises ``ReplayError`` when the env does not expose a
    MuJoCo sim (e.g. LIBERO not installed / dummy env).
    """
    sim = getattr(env, "sim", None)
    model = getattr(sim, "model", None)
    if model is None:
        raise ReplayError(
            "Cannot resolve object addresses: env does not expose `sim.model`. "
            "Is LIBERO installed and is this a real simulator env?"
        )

    addresses: dict[str, int] = {}
    for joint_name in getattr(model, "joint_names", []):
        match = re.match(r"^(.+?)_joint\d*$", joint_name or "")  # robosuite lists an unnamed joint as None
        if match is None:
            continue
        obj_name = match.group(1)
        addr = model.get_joint_qpos_addr(joint_name)
        if isinstance(addr, tuple):  # (start, end) for multi-dof joints
            start, end = addr
            if end - start != FREE_JOINT_QPOS_DIM:
                continue  # not a free joint
            addresses[obj_name] = int(start) + time_dim
        else:
            continue  # scalar addr => hinge/slide joint, not an object root
    return addresses


def capture_scene_config(env: Any) -> dict:
    """Read every movable object's current pose from a live env, in the form the replay functions take.

    Returns ``<obj>_pos`` (x, y, z) and ``<obj>_quat`` (w, x, y, z, MuJoCo order) for each
    object with a free joint, plus :data:`PLACEMENT_LIMITS_KEY`.  Raises ``ReplayError``
    when the env exposes no simulator or no movable objects.
    """
    addresses = resolve_object_addresses(env)
    if not addresses:
        raise ReplayError("Cannot record object poses: the env has no free joints named `<object>_joint0`.")
    # Episode-limit wrappers often forward `sim` but not `get_sim_state`.
    state = env.get_sim_state() if hasattr(env, "get_sim_state") else env.sim.get_state().flatten()

    config: dict[str, Any] = {}
    for name, addr in addresses.items():
        config[f"{name}_pos"] = [float(v) for v in state[addr : addr + 3]]
        config[f"{name}_quat"] = [float(v) for v in state[addr + 3 : addr + FREE_JOINT_QPOS_DIM]]
    config[PLACEMENT_LIMITS_KEY] = _placement_limits(env, addresses)
    return config


def _placement_limits(env: Any, names: Iterable[str]) -> dict:
    """Return ``{"radius": {object: metres}, "robot_base": [x, y]}``, or ``{}`` if the sim hides its geometry."""
    try:
        model, data = env.sim.model, env.sim.data
        root_of_geom = [int(model.body_rootid[body]) for body in model.geom_bodyid]
        radius = {}
        for name in names:
            root = int(model.jnt_bodyid[model.joint_name2id(f"{name}_joint0")])
            centre = data.body_xpos[root]
            # Bounding spheres seen from above: generous for flat or long objects, never too small.
            radius[name] = max(
                math.dist(data.geom_xpos[geom][:2], centre[:2]) + float(model.geom_rbound[geom])
                for geom, geom_root in enumerate(root_of_geom)
                if geom_root == root
            )
        base = data.body_xpos[model.body_name2id("robot0_base")]
        return {"radius": radius, "robot_base": [float(base[0]), float(base[1])]}
    except (AttributeError, ValueError) as exc:
        logger.warning("Object sizes are not available (%s); moved objects are only checked at replay time.", exc)
        return {}


def check_scene_settled(env: Any, scene_config: dict, tolerance: float = SETTLE_TOLERANCE) -> None:
    """Raise ``InvalidSceneError`` if an object is no longer where *scene_config* put it, or has tipped over.

    Call this after a few idle steps.  An object placed inside another one gets pushed
    out, one placed past an edge falls, and one placed on an edge leans.  *scene_config* has
    to hold resting poses, as recordings do: an object that starts in mid-air counts as fallen.
    """
    current = capture_scene_config(env)
    drifted = []
    for key, value in scene_config.items():
        parsed = split_pose_key(key)
        if parsed is None:
            continue
        obj, kind = parsed
        if kind == "pos":
            drift = math.dist(value[:3], current[f"{obj}_pos"])
            if drift > tolerance:
                drifted.append(f"{obj} by {drift * 100:.1f} cm")
        else:
            quat = _normalize_quat(value) if kind == "quat" else euler_to_quat(value)
            lean = _lean_deg(quat, current[f"{obj}_quat"])
            if lean > LEAN_TOLERANCE_DEG:
                drifted.append(f"{obj} leaning {lean:.0f} degrees")
    if drifted:
        raise InvalidSceneError(
            f"Objects did not stay where the scene puts them (moved while settling: {', '.join(drifted)}). "
            "They overlap something, have nothing under them, or were recorded before they had come to rest."
        )


def _lean_deg(quat_a: Sequence[float], quat_b: Sequence[float]) -> float:
    """Angle between the vertical axes of two (w, x, y, z) orientations."""

    def up(q: Sequence[float]) -> tuple[float, float, float]:
        w, x, y, z = q
        return 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)

    cosine = sum(a * b for a, b in zip(up(quat_a), up(quat_b), strict=True))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def unsupported_changes(scene_config: dict) -> list[str]:
    """Describe the changes in *scene_config* that nothing here can load into LIBERO yet; empty if there are none."""
    problems: list[str] = []
    distractors = scene_config.get("distractors") or []
    if distractors:
        # A compiled MuJoCo model cannot grow bodies; distractors need a BDDL
        # rebuild (see generate_distractor_bddl / make_env_with_distractors).
        problems.append(
            f"DistractorAdd: {len(distractors)} distractor(s) cannot be injected via set_init_state; "
            "rebuild the env from a mutated BDDL (make_env_with_distractors) to realise them. "
            "Replaying pose changes only."
        )
    if any(key in scene_config for key in _MATERIAL_KEYS):
        problems.append("MaterialSwap: material, texture, and friction changes are not applied to the simulator.")
    if "horizon_extension_factor" in scene_config:
        problems.append("HorizonExtension: the task itself is not extended; LIBERO still checks the original goal.")
    return problems


def replay_scene_config(
    env: Any,
    scene_config: dict,
    base_init_state: Sequence[float] | None = None,
    object_addr: dict[str, int] | None = None,
) -> tuple[Any, dict]:
    """Apply a mutated scene config to a live LIBERO env via ``set_init_state``.

    Parameters
    ----------
    env:
        Duck-typed LIBERO env with ``set_init_state(state)`` and (optionally)
        ``get_sim_state()`` / ``sim.model`` for address resolution.
    scene_config:
        Mutated scene config from a SEPA-Eval mutation operator.
    base_init_state:
        Flattened state to start from.  Defaults to ``env.get_sim_state()``.
    object_addr:
        Optional precomputed address map (see
        :func:`apply_scene_config_to_init_state`).  Resolved from the env when
        omitted.

    Returns
    -------
    (obs, info)
        ``obs`` is whatever ``env.set_init_state`` returns.  ``info`` contains
        ``applied``, ``skipped`` and ``distractors_applied`` /
        ``degradations`` bookkeeping.
    """
    if base_init_state is None:
        if not hasattr(env, "get_sim_state"):
            raise ReplayError("replay_scene_config needs `base_init_state` or an env exposing `get_sim_state()`.")
        base_init_state = env.get_sim_state()

    if object_addr is None:
        object_addr = resolve_object_addresses(env)

    new_state, info = apply_scene_config_to_init_state(base_init_state, scene_config, object_addr)

    distractors = scene_config.get("distractors") or []
    degradations = unsupported_changes(scene_config)
    for msg in degradations:
        logger.warning(msg)

    info["distractors_applied"] = False if distractors else None
    info["degradations"] = degradations

    if not hasattr(env, "set_init_state"):
        raise ReplayError("env does not expose `set_init_state`; cannot replay scene config.")
    obs = env.set_init_state(new_state)
    return obs, info


# ---------------------------------------------------------------------------
# DistractorAdd: BDDL regeneration (pure-text; LIBERO only needed to build env)
# ---------------------------------------------------------------------------


def generate_distractor_bddl(
    bddl_text: str,
    distractors: Sequence[dict],
    region_origin: tuple[float, float] = (0.20, 0.20),
    region_half: float = 0.025,
    spacing: float = 0.07,
) -> str:
    """Return BDDL text with same-category distractor objects injected.

    Each distractor duplicates the category of the first entry in
    ``(:objects ...)`` (matching DistractorAdd's ``{"category": "same"}``
    contract), adds a small floor placement region per distractor, declares the
    new object and an ``(On ...)`` init predicate.  Goal and obj_of_interest
    are left untouched so task semantics are preserved.

    Raises
    ------
    ReplayError
        If the BDDL text cannot be parsed well enough to inject objects.
    """
    obj_match = re.search(r"\(:objects\s*\n(.*?)\n\s*\)", bddl_text, re.DOTALL)
    if obj_match is None:
        raise ReplayError("generate_distractor_bddl: no (:objects ...) block found in BDDL text.")
    obj_lines = [ln.strip() for ln in obj_match.group(1).splitlines() if ln.strip()]
    first = re.match(r"^(\S+)\s+-\s+(\S+)$", obj_lines[0]) if obj_lines else None
    if first is None:
        raise ReplayError("generate_distractor_bddl: could not parse first object declaration.")
    category = first.group(2)

    fixtures_match = re.search(r"\(:fixtures\s*\n\s*(\S+)\s+-\s+\S+", bddl_text)
    surface = fixtures_match.group(1) if fixtures_match else "floor"

    existing_names = {re.match(r"^(\S+)", ln).group(1) for ln in obj_lines}
    new_objects, new_regions, new_inits = [], [], []
    idx = 0
    for i, _d in enumerate(distractors):
        while True:
            name = f"{category}_distractor_{idx + 1}"
            idx += 1
            if name not in existing_names:
                break
        x = region_origin[0] + spacing * i
        y = region_origin[1]
        region = f"sepa_distractor_region_{i}"
        new_objects.append(f"    {name} - {category}")
        new_regions.append(
            f"      ({region}\n"
            f"          (:target {surface})\n"
            f"          (:ranges (\n"
            f"              ({x - region_half} {y - region_half} {x + region_half} {y + region_half})\n"
            f"            )\n"
            f"          )\n"
            f"      )"
        )
        new_inits.append(f"    (On {name} {surface}_{region})")

    text = bddl_text
    # objects: append before the closing paren of the :objects block.
    text = text.replace(obj_match.group(0), obj_match.group(0)[:-1].rstrip() + "\n" + "\n".join(new_objects) + "\n  )")

    regions_match = re.search(r"\(:regions\s*\n", text)
    if regions_match is None:
        raise ReplayError("generate_distractor_bddl: no (:regions ...) block found in BDDL text.")
    insert_at = regions_match.end()
    text = text[:insert_at] + "\n".join(new_regions) + "\n" + text[insert_at:]

    init_match = re.search(r"\(:init\s*\n(.*?)\n(\s*\))", text, re.DOTALL)
    if init_match is None:
        raise ReplayError("generate_distractor_bddl: no (:init ...) block found in BDDL text.")
    text = text[: init_match.end(1)] + "\n" + "\n".join(new_inits) + text[init_match.end(1) :]
    return text


def make_env_with_distractors(
    bddl_file: str,
    scene_config: dict,
    out_bddl_file: str | None = None,
    env_kwargs: dict | None = None,
) -> Any:
    """Build an ``OffScreenRenderEnv`` from a distractor-augmented BDDL file.

    Requires the LIBERO library.  Raises ``RuntimeError`` with a clear message
    when LIBERO is not installed so callers can degrade to pose-only replay.
    """
    if not _libero_available():
        raise RuntimeError(
            "LIBERO is not installed: cannot build a distractor-augmented env. "
            "Install LIBERO (pip install -e LIBERO/) or fall back to pose-only "
            "replay via replay_scene_config()."
        )

    with open(bddl_file, encoding="utf-8") as f:
        bddl_text = f.read()
    mutated = generate_distractor_bddl(bddl_text, scene_config.get("distractors") or [])

    if out_bddl_file is None:
        out_bddl_file = bddl_file.replace(".bddl", "_sepa_distractors.bddl")
    with open(out_bddl_file, "w", encoding="utf-8") as f:
        f.write(mutated)

    from libero.libero.envs import OffScreenRenderEnv

    kwargs = {"bddl_file_name": out_bddl_file}
    kwargs.update(env_kwargs or {})
    return OffScreenRenderEnv(**kwargs)
