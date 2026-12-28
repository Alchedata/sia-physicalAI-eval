"""A model server on the real vla-evaluation-harness's server code: ``python model_server.py KIND PORT``.

``strong`` always finds the bowl, ``weak`` only where it always stood, ``lost`` never.  ``dying`` is like ``strong``, but
the server is gone after five steps.
"""

import os
import sys

import numpy as np
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.model_servers.serve import serve
from vla_eval.specs import GRIPPER_CLOSE_POS, IMAGE_RGB, LANGUAGE, POSITION_DELTA, ROTATION_AA, STATE_EEF_POS_AA_GRIP

INSTRUCTIONS = {"put the bowl on the plate", "put the cookies on the plate"}
USUAL_PLACE = (-0.06, 0.20)


class Policy(PredictModelServer):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.steps = 0

    def get_observation_params(self):
        return {"send_state": True, "send_wrist_image": True}

    def get_action_spec(self):
        return {"position": POSITION_DELTA, "rotation": ROTATION_AA, "gripper": GRIPPER_CLOSE_POS}

    def get_observation_spec(self):
        return {"agentview": IMAGE_RGB, "wrist": IMAGE_RGB, "state": STATE_EEF_POS_AA_GRIP, "language": LANGUAGE}

    def predict(self, obs, row):
        if obs["task_description"] not in INSTRUCTIONS or np.shape(obs["states"]) != (8,):
            raise ValueError(f"unexpected observation: {obs['task_description']!r}, state {np.shape(obs['states'])}")
        self.steps += 1
        if self.kind == "dying" and self.steps > 5:
            os._exit(1)
        bowl = np.asarray(obs["images"]["agentview"])[0, 0, :2] / 255 - 0.5
        found = self.kind in ("strong", "dying") or (self.kind == "weak" and np.hypot(*(bowl - USUAL_PLACE)) < 0.01)
        return {"actions": np.array([1.0 if found else -1.0] + [0.0] * 6, dtype=np.float32)}


if __name__ == "__main__":
    serve(Policy(sys.argv[1]), host="127.0.0.1", port=int(sys.argv[2]))
