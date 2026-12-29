"""``gym.make`` for the stand-in in tests/fake_robocasa.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import fake_robocasa


def make(env_id, *, split, enable_render, camera_widths, camera_heights, disable_env_checker):
    if "robocasa.wrappers.gym_wrapper" not in sys.modules:
        raise ValueError(f"{env_id} is not registered")
    assert split in ("pretrain", "target") and enable_render
    return fake_robocasa.make(task=env_id.removeprefix("robocasa/"))
