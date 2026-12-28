from types import SimpleNamespace

import numpy as np

from libero.libero.envs import OffScreenRenderEnv

TASKS = ["put the bowl on the plate", "put the cookies on the plate"]


class LiberoSpatial:
    n_tasks = len(TASKS)

    def get_task(self, i):
        return SimpleNamespace(language=TASKS[i], problem_folder="fake", bddl_file=f"task_{i}.bddl")

    def get_task_init_states(self, i):
        states = np.tile(OffScreenRenderEnv().initial, (50, 1))
        states[:, 1] = np.arange(50) / 1000  # the first robot joint tells start states apart
        return states


def get_benchmark_dict():
    return {"libero_spatial": LiberoSpatial}
