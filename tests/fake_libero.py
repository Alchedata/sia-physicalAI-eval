"""A small stand-in for a LIBERO env: the MuJoCo state layout and joint API are real, the physics is not.

The layout follows what was logged from a real ``libero_spatial`` env in docs_analysis/REAL_E2E_SETUP.md:
``[time, 9 robot qpos, 7 per object, qvel]``, with one free joint named ``<object>_joint0`` per object.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from sepa_eval.replay.libero_replay import IDLE_ACTION, SETTLE_STEPS

ROBOT_DOF = 9
ROBOT_BASE = (-0.66, 0.0, 0.91)
TABLE_HALF = 0.40  # an object whose centre leaves this square falls
FALL_PER_STEP = 0.05
HOVER = 0.07  # LIBERO's start states hold objects about this far above their resting place

#: name -> resting (x, y, z), radius.  The cookies box sits on its own; the bowl stands on the ramekin.
OBJECTS = {
    "akita_black_bowl_1": ((-0.06, 0.20, 0.97), 0.06),
    "plate_1": ((0.05, 0.02, 0.90), 0.08),
    "cookies_1": ((0.10, -0.20, 0.90), 0.05),
    "ramekin_1": ((-0.06, 0.20, 0.92), 0.05),
}


class _Model:
    def __init__(self, names):
        self._addr = {f"{n}_joint0": (ROBOT_DOF + 7 * i, ROBOT_DOF + 7 * i + 7) for i, n in enumerate(names)}
        self.joint_names = [*(f"robot0_joint{i}" for i in range(1, 8)), "gripper0_finger_joint1", *self._addr]
        self.body_names = ["world", "robot0_base", *(f"{n}_main" for n in names)]
        # The world, robot, and object bodies are all roots here; each object has one geom.
        self.jnt_bodyid = [1] * 8 + [2 + i for i in range(len(names))]
        self.body_rootid = list(range(len(self.body_names)))
        self.geom_bodyid = [2 + i for i in range(len(names))]
        self.geom_rbound = [OBJECTS[n][1] for n in names]

    def get_joint_qpos_addr(self, name):
        return self._addr.get(name, 0)  # hinge joints answer with a scalar

    def joint_name2id(self, name):
        return self.joint_names.index(name)

    def body_name2id(self, name):
        return self.body_names.index(name)


class FakeLiberoEnv:
    """Only what sepa_eval touches.  ``blocked`` is an (x, y, radius) fixture that pushes objects out."""

    def __init__(self, names=tuple(OBJECTS), blocked=None, succeed_at=None):
        self.names = list(names)
        self.blocked = blocked
        self.succeed_at = succeed_at
        self.model = _Model(self.names)
        self.sim = SimpleNamespace(model=self.model, data=SimpleNamespace())
        nq = ROBOT_DOF + 7 * len(self.names)
        self.initial = np.zeros(1 + nq + nq - len(self.names))
        for i, name in enumerate(self.names):
            at = 1 + ROBOT_DOF + 7 * i
            self.initial[at : at + 3] = OBJECTS[name][0]
            self.initial[at + 2] += HOVER
            self.initial[at + 3] = 1.0
        self.started_at = []  # object positions at the first policy step of every episode
        self._set(self.initial)

    def _set(self, state):
        self.state = np.array(state, dtype=float)
        self.t = 0
        self._forward()

    def _forward(self):
        positions = [list(self.position(n)) for n in self.names]
        self.sim.data.body_xpos = np.array([[0.0, 0.0, 0.0], ROBOT_BASE, *positions])
        self.sim.data.geom_xpos = np.array(positions)

    def _at(self, name):
        return 1 + ROBOT_DOF + 7 * self.names.index(name)

    def position(self, name):
        return self.state[self._at(name) : self._at(name) + 3]

    def quat(self, name):
        return self.state[self._at(name) + 3 : self._at(name) + 7]

    def reset(self):
        self._set(self.initial)
        return self._obs()

    def get_sim_state(self):
        return self.state.copy()

    def set_init_state(self, state):
        self._set(state)
        return self._obs()

    def step(self, action):
        self.t += 1
        for name in self.names:
            pos = self.position(name)
            on_table = max(abs(pos[0]), abs(pos[1])) <= TABLE_HALF
            pos[2] = max(pos[2] - FALL_PER_STEP, OBJECTS[name][0][2] if on_table else -np.inf)
            if self.blocked is not None:
                x, y, radius = self.blocked
                if np.hypot(pos[0] - x, pos[1] - y) < radius:
                    pos[0] = x + radius
        self._forward()
        done = self.succeed_at is not None and self.t >= self.succeed_at
        return self._obs(), 0.0, done, {"success": done}

    def _obs(self):
        return {f"{n}_pos": self.position(n).copy() for n in self.names}


def resting_env():
    """An env whose objects have dropped onto their surfaces."""
    env = FakeLiberoEnv()
    for _ in range(SETTLE_STEPS):
        env.step(IDLE_ACTION)
    return env


class TimeLimit:
    """Ends an episode after ``max_steps``, as a recording script has to: LIBERO only stops on success."""

    def __init__(self, env, max_steps):
        self.env, self.max_steps, self.t = env, max_steps, 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self):
        self.t = 0
        return self.env.reset()

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self.t += 1
        return obs, reward, done or self.t >= self.max_steps, info
