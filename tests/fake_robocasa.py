"""A small stand-in for a RoboCasa365 kitchen env.

Written from scratch after reading RoboCasa 1.0.1 and robosuite 1.5.2.  What sepa_eval relies on follows them:

* every random choice comes from ``kitchen.rng``, which the Gymnasium env seeds
* ``reset`` builds a new kitchen, calls ``_update_sliding_fxtr_obj_placement``, writes ``object_placements`` into free
  joints named ``<object>_joint0``, places the robot with ``rng``, and lets things settle
* the Gymnasium env returns 5 values from ``step`` and never ends an episode

The physics is made up: objects off the counter fall, and a wall pushes objects out.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

ROBOT_DOF = 3
COUNTER_X, COUNTER_Y, COUNTER_Z = (0.0, 1.6), (-0.6, 0.0), 0.92
RADIUS = 0.05
SETTLE_STEPS = 10

FOODS = ["apple", "bagel", "can", "lemon"]
ASSETS = "/somewhere/robocasa/models/assets/objects"


class _Model:
    def __init__(self, names):
        free = {f"{n}_joint0": (ROBOT_DOF + 7 * i, ROBOT_DOF + 7 * i + 7) for i, n in enumerate(names)}
        self._addr = free
        self._joints = [None, None, "drawer_joint", *free]
        self._bodies = ["world", None, None, "robot0_base", *(f"{n}_main" for n in names)]
        # As robosuite does it: all unnamed parts share one None, so a place in these lists is not an id.
        self.joint_names, self.body_names = (tuple(dict.fromkeys(x)) for x in (self._joints, self._bodies))
        self.jnt_bodyid = [1, 1, 2] + [4 + i for i in range(len(names))]
        self.body_rootid = list(range(len(self._bodies)))
        self.geom_bodyid = [4 + i for i in range(len(names))]
        self.geom_rbound = [RADIUS] * len(names)

    def get_joint_qpos_addr(self, name):
        return self._addr.get(name, 0)

    def joint_name2id(self, name):
        return self._joints.index(name)

    def body_name2id(self, name):
        return self._bodies.index(name)


class FakeKitchen:
    """The robosuite env.  ``loose_part`` adds a free joint that belongs to the furniture."""

    def __init__(self, task="PickPlaceCounterToCabinet", version=0, loose_part=False):
        self.task, self.version, self.loose_part = task, version, loose_part
        self.rng = np.random.default_rng()
        self.reset()

    def reset(self):
        self._load_model()
        self._reset_internal()
        return {"robot0_base_pos": self.robot_xy.copy(), "obj_pos": self.position("obj").copy()}

    def _load_model(self):
        self.layout_id = np.int64(self.rng.integers(1, 60) + self.version)
        self.style_id = np.int64(self.rng.integers(1, 60))
        self.object_cfgs, self.object_placements = [], {}
        for name, x in (("obj", 0.4), ("distr_counter", 0.8), ("distr_drawer", 1.2)):
            food = self.rng.choice(FOODS)
            path = f"{ASSETS}/lightwheel/{food}/{food}_1/model.xml"
            self.object_cfgs.append({"name": name, "info": {"mjcf_path": path}})
            pos = (x + self.rng.uniform(-0.1, 0.1), self.rng.uniform(-0.4, -0.2), COUNTER_Z + 0.004)
            yaw = self.rng.uniform(-np.pi, np.pi)
            self.object_placements[name] = (
                pos,
                (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)),
                SimpleNamespace(name=name),
            )
        names = [*self.object_placements, *(["kettle_lid"] if self.loose_part else [])]
        self.names, self.model = names, _Model(names)

    def _reset_internal(self):
        nq = ROBOT_DOF + 7 * len(self.names)
        self.state = np.zeros(1 + nq + nq - len(self.names))
        data = SimpleNamespace()
        flat = SimpleNamespace(flatten=lambda: self.state.copy())
        self.sim = SimpleNamespace(model=self.model, data=data, get_state=lambda: flat)
        self.drawer_open = self.rng.uniform(0.2, 0.3)
        self._update_sliding_fxtr_obj_placement()
        for name, (pos, quat, _) in self.object_placements.items():
            self.position(name)[:] = pos
            self.quat(name)[:] = quat
        if self.loose_part:
            self.position("kettle_lid")[:] = (1.5, -0.1, COUNTER_Z)
            self.quat("kettle_lid")[0] = 1.0
        self.robot_xy = np.array([0.5, -1.0]) + self.rng.uniform([-0.15, -0.05], [0.15, 0.05])
        for _ in range(SETTLE_STEPS):
            self.physics()

    def _update_sliding_fxtr_obj_placement(self):
        """Objects in an open drawer go where the drawer went.  Adds up if applied to a pose that already has it."""
        (x, y, z), quat, obj = self.object_placements["distr_drawer"]
        self.object_placements["distr_drawer"] = ((x, y - self.drawer_open / 10, z), quat, obj)

    def _at(self, name):
        return 1 + ROBOT_DOF + 7 * self.names.index(name)

    def position(self, name):
        return self.state[self._at(name) : self._at(name) + 3]

    def quat(self, name):
        return self.state[self._at(name) + 3 : self._at(name) + 7]

    def physics(self):
        for name in self.names:
            pos = self.position(name)
            on_counter = COUNTER_X[0] < pos[0] < COUNTER_X[1] and COUNTER_Y[0] < pos[1]
            pos[1] = min(pos[1], COUNTER_Y[1] - RADIUS)  # the wall
            pos[2] = max(pos[2] - 0.05, COUNTER_Z) if on_counter else pos[2] - 0.05
        positions = [list(self.position(n)) for n in self.names]
        self.sim.data.body_xpos = np.array([[0.0] * 3] * 3 + [[*self.robot_xy, 0.7], *positions])
        self.sim.data.geom_xpos = np.array(positions)


def seen_at(image) -> np.ndarray:
    """Where the object is, read from a camera image."""
    return np.asarray(image)[0, 0, :2] / 255 * [1.6, -0.6]


def in_usual_place(xy) -> bool:
    """Whether the kitchen itself might have put the object there."""
    return abs(xy[0] - 0.4) < 0.11 and abs(xy[1] + 0.3) < 0.11


class FakeRoboCasaGymEnv:
    """RoboCasa's Gymnasium env.  Moving the gripper forward solves the task.

    The camera image is one color, which says where the object is, and small, whatever size is asked for.
    """

    def __init__(self, **options):
        self.env = FakeKitchen(**options)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _obs(self):
        x, y, _ = self.env.position("obj")
        color = np.clip([255 * x / 1.6, 255 * y / -0.6, 0], 0, 255).round().astype(np.uint8)
        image = np.tile(color, (8, 8, 1))
        food = self.env.object_cfgs[0]["info"]["mjcf_path"].split("/")[-3]
        return {
            "video.robot0_agentview_left": image,
            "video.robot0_agentview_right": image,
            "video.robot0_eye_in_hand": image,
            "state.end_effector_position_relative": np.zeros(3),
            "state.end_effector_rotation_relative": np.array([0.0, 0.0, 0.0, 1.0]),
            "state.gripper_qpos": np.zeros(2),
            "state.base_position": np.array([*self.env.robot_xy, 0.7]),
            "state.base_rotation": np.array([0.0, 0.0, 0.0, 1.0]),
            "annotation.human.task_description": f"Pick the {food} from the counter and place it in the cabinet.",
        }

    def reset(self, seed=None):
        if seed is not None:
            self.env.rng = np.random.default_rng(seed)
        self.env.reset()
        return self._obs(), {"success": False}

    def step(self, action):
        self.env.physics()
        solved = bool(np.ravel(action["action.end_effector_position"])[0] > 0)
        return self._obs(), float(solved), False, False, {"success": solved}


class GymWrapper:
    """What ``gym.make`` puts around an env."""

    def __init__(self, env):
        self.env = env

    @property
    def unwrapped(self):
        return self.env

    def close(self):
        pass

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        return self.env.step(action)


def make(**options) -> GymWrapper:
    return GymWrapper(FakeRoboCasaGymEnv(**options))
