"""A RoboCasa365 policy on the real vla-evaluation-harness's server code: ``python model_server.py KIND PORT``.

``strong`` always finds the object, ``weak`` only where RoboCasa itself would put it, ``lost`` never.
"""

import re
import sys
from pathlib import Path

import numpy as np
from vla_eval.benchmarks.robocasa365.benchmark import ACTION_DIM, STATE_KEYS, VIDEO_KEYS, RoboCasa365Benchmark
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.model_servers.serve import serve

sys.path.append(str(Path(__file__).resolve().parents[1]))
from fake_robocasa import in_usual_place, seen_at


class Policy(PredictModelServer):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def get_action_spec(self):
        return RoboCasa365Benchmark.get_action_spec(self)

    def get_observation_spec(self):
        return RoboCasa365Benchmark.get_observation_spec(self)

    def predict(self, obs, row):
        if set(obs["images"]) != set(VIDEO_KEYS) or set(obs["state"]) != set(STATE_KEYS):
            raise ValueError(f"unexpected observation: {sorted(obs['images'])}, {sorted(obs['state'])}")
        if not re.fullmatch(r"Pick the \w+ from the counter and place it in the cabinet\.", obs["task_description"]):
            raise ValueError(f"unexpected instruction: {obs['task_description']!r}")
        where = seen_at(obs["images"][VIDEO_KEYS[0]])
        found = self.kind == "strong" or (self.kind == "weak" and in_usual_place(where))
        return {"actions": np.array([float(found)] + [0.0] * (ACTION_DIM - 1), dtype=np.float32)}


if __name__ == "__main__":
    serve(Policy(sys.argv[1]), host="127.0.0.1", port=int(sys.argv[2]))
