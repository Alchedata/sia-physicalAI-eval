import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[3]))
from fake_libero import FakeLiberoEnv


class OffScreenRenderEnv(FakeLiberoEnv):
    """Succeeds when the action's first number is positive.

    The camera image is one color, the bowl's position, and small, whatever size is asked for: sending it is what
    takes the time here.
    """

    def __init__(self, bddl_file_name="", camera_heights=256, camera_widths=256):
        controller = SimpleNamespace(use_delta=True, ee_pos=np.zeros(3), ee_ori_mat=np.eye(3))
        self.robots = [SimpleNamespace(controller=controller)]
        super().__init__()

    def seed(self, seed):
        pass

    def close(self):
        pass

    def step(self, action):
        assert len(action) == 7
        obs, reward, _, info = super().step(action)
        return obs, reward, action[0] > 0, info

    def _obs(self):
        x, y, _ = self.position("akita_black_bowl_1")
        image = np.full((8, 8, 3), [round(255 * (x + 0.5)), round(255 * (y + 0.5)), 0], dtype=np.uint8)
        return {
            **super()._obs(),
            "agentview_image": image,
            "robot0_eye_in_hand_image": image,
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.zeros(2),
        }
