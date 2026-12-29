"""scene_results.py — what SEPA-Eval's benchmark classes add to the results of the harness's own."""

from __future__ import annotations

from typing import Any

from sepa_eval.harness.config import INVALID_SCENE_KEY, START_SCENE_KEY


class SceneResults:
    """Mix-in, placed before a harness benchmark class: every episode reports the scene it started from.

    An unusable scene is not raised as an error: a shard whose first episodes all crash is taken for a broken machine and
    stops.  Its episodes end after one step instead, and say why.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._start_scene: dict = {}
        self._invalid_scene: str | None = None

    def check_done(self, step_result: Any) -> bool:
        return self._invalid_scene is not None or super().check_done(step_result)

    def get_step_result(self, step_result: Any) -> dict:
        result = {**super().get_step_result(step_result), START_SCENE_KEY: self._start_scene}
        if self._invalid_scene is not None:
            result.update({"success": False, INVALID_SCENE_KEY: self._invalid_scene})
        return result
