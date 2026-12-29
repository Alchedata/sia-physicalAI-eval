"""
Directed moves: choose the next scenes from what earlier ones showed.

PosePerturbation moves objects at random.  :class:`DirectedMoves` draws many such random moves, predicts from the scenes
that were already judged which of them would tell the models apart, and proposes only those.  The promotion gates still
judge every scene on fresh runs, so a wrong prediction costs runs but does not lower the bar.

Two known ideas are combined here, in our own implementation: learning from past outcomes with decision trees and
keeping test cases far apart (FATE-VLA, https://github.com/pablovalle/FATE-VLA), and spending runs where the outcome is
informative, rather than where everything fails (RoboGate).
"""

from __future__ import annotations

import logging
import math
import random
from itertools import combinations, cycle, islice, product
from types import SimpleNamespace
from typing import Any

from sepa_eval.mutation.pose_perturbation import PosePerturbation
from sepa_eval.promotion.gates import DiscriminativePowerGate, ReproducibilityGate, SolvabilityGate
from sepa_eval.scenes import orientations, positions, setting

logger = logging.getLogger(__name__)

_STATUSES = ("candidate", "promoted", "rejected", "undecided", "deferred", "archived")


class DirectedMoves(PosePerturbation):
    """Propose the moves that look most likely to separate the models, spread out over what is not known yet.

    A random forest learns each model's success rate from the judged scenes of the same task: where every object stood,
    how far it was turned, and how far apart objects were.  Each tree then votes on every random move: would some model
    solve it, and some other one mostly fail?  Among the moves with (nearly) the most votes, those farthest from the
    original scene, from all scenes tried so far, and from each other are taken.  A distance counts more the more it
    mattered to the forest.

    With fewer than two models, or fewer than ``min_scenes`` judged scenes of the task, there is nothing to learn from
    yet.  Then distance alone decides.

    Parameters
    ----------
    memory:
        EvalMemory that holds the judged scenes.
    model_ids:
        The models that the next scenes are judged with.
    settings:
        ``settings`` of the eval_fn, if it has any.  Scenes that were run under other settings are not learned from.
    min_scenes:
        Judged scenes needed before the forest gets a say.
    pool_size:
        Random moves to choose from.
    vote_share:
        Moves with at least this share of the highest number of votes are good enough to be chosen for distance.
    """

    name = "DirectedMoves"

    def __init__(
        self,
        memory: Any,
        model_ids: list[str] | None,
        settings: dict | None = None,
        min_scenes: int = 8,
        pool_size: int = 300,
        vote_share: float = 0.75,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._memory = memory
        self._model_ids = list(dict.fromkeys(model_ids or []))
        self._settings = settings
        self.min_scenes = min_scenes
        self.pool_size = pool_size
        self.vote_share = vote_share

    def generate(
        self,
        seed_scene_config: dict,
        seed_instruction: str,
        parent_task_id: str = "unknown",
        benchmark: str = "unknown",
        **kwargs: Any,
    ) -> list:
        """Like :meth:`PosePerturbation.generate`, with as many candidates, but chosen."""
        task = SimpleNamespace(benchmark=benchmark, instruction=seed_instruction, scene_config=seed_scene_config)
        known = self._known_scenes(setting(task))
        moves = list(product(self.delta_pos, self.delta_rot_deg))
        pool = self._moved_scenes(seed_scene_config, islice(cycle(moves), self.pool_size), retry=False)
        chosen = self._choose(len(moves), seed_scene_config, [scene for scene, _ in pool], known)
        return self._candidates(
            [pool[i] for i in chosen],
            instruction=seed_instruction,
            parent_task_id=parent_task_id,
            benchmark=benchmark,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _known_scenes(self, wanted: str) -> list[tuple[dict, list[float] | None]]:
        """``[(scene config, success rate of each model)]`` for the scenes with this :func:`setting`.

        The rates are None if a model has no runs yet, as for scenes proposed earlier in the same cycle, or if the
        runs were made under other settings.
        """
        known = []
        for task in self._memory.get_tasks(*_STATUSES):
            if setting(task) != wanted:
                continue
            runs = task.promotion_evidence.get("runs", {})
            counts = [runs.get("counts", {}).get(model_id, (0, 0)) for model_id in self._model_ids]
            rates = None
            if runs.get("settings") != self._settings:
                pass
            elif any(isinstance(gate, dict) and "invalid_scene" in gate for gate in task.promotion_evidence.values()):
                rates = [0.0] * len(counts)  # as useless as a scene that nobody can solve
            elif all(n for _, n in counts):
                rates = [k / n for k, n in counts]
            known.append((task.scene_config, rates))
        return known

    def _choose(self, n: int, seed: dict, pool: list[dict], known: list[tuple[dict, list[float] | None]]) -> list[int]:
        """Indices of the *n* scenes of *pool* to run next."""
        import numpy as np

        pool_x = np.array([_features(scene, seed) for scene in pool])
        known_x = np.array([_features(scene, seed) for scene in (seed, *(scene for scene, _ in known))])
        judged = [i for i, (_, rates) in enumerate(known) if rates is not None]
        learn = len(self._model_ids) > 1 and len(judged) >= self.min_scenes
        if learn:
            votes, importance = _vote(known_x[1:][judged], np.array([known[i][1] for i in judged]), pool_x)
        else:
            votes, importance = np.ones(len(pool)), np.ones(pool_x.shape[1])

        spread = pool_x.std(axis=0)
        # What no move changes says nothing, but rounding leaves a spread, as for the gap inside a stack of objects.
        scale = np.where(spread > 1e-6, np.sqrt(importance) / np.maximum(spread, 1e-6), 0.0)
        known_x, pool_x = known_x * scale, pool_x * scale
        distance = np.min([np.linalg.norm(pool_x - x, axis=1) for x in known_x], axis=0)
        chosen: list[int] = []
        while len(chosen) < min(n, len(pool)):
            left = [i for i in range(len(pool)) if i not in chosen]
            enough = self.vote_share * max(votes[i] for i in left)
            pick = max((i for i in left if votes[i] >= enough), key=distance.__getitem__)
            chosen.append(pick)
            distance = np.minimum(distance, np.linalg.norm(pool_x - pool_x[pick], axis=1))
        if learn:
            shares = ", ".join(f"{votes[i]:.0%}" for i in chosen)
            logger.info("Learned from %d judged scenes of this task; votes for the next moves: %s", len(judged), shares)
        else:
            logger.info(
                "Spreading the moves out: learning takes 2 models and %d judged scenes of this task; there are %d, %d",
                self.min_scenes,
                len(self._model_ids),
                len(judged),
            )
        return chosen


def _vote(known_x: Any, known_rates: Any, pool_x: Any) -> tuple[Any, Any]:
    """Share of the forest's trees that expect each pool scene to separate the models; importance of each feature."""
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    forest = RandomForestRegressor(n_estimators=100, max_features=0.5, random_state=random.getrandbits(31))
    forest.fit(known_x, known_rates)
    rates = np.stack([tree.predict(pool_x) for tree in forest.estimators_])  # tree x scene x model
    best, worst = rates.max(axis=2), rates.min(axis=2)
    useful = (
        (best >= SolvabilityGate().min_sr)
        & (1 - worst >= ReproducibilityGate().min_failure_rate)
        & (best - worst >= DiscriminativePowerGate().min_spread)
    )
    importance = np.maximum(forest.feature_importances_, 0.0)  # rounding can leave -1e-17
    if not importance.any():  # all scenes went the same way, so nothing is known to matter more than the rest
        importance = np.ones_like(importance)
    return useful.mean(axis=0), importance


def _features(scene: dict, seed: dict) -> list[float]:
    """What the forest sees of a scene: place and turn of each object, and the distance between any two."""
    place = positions(scene)
    turn, reference = orientations(scene), orientations(seed)
    features = [v for obj in sorted(place) for v in place[obj][:2]]
    features += [_yaw(turn[obj], reference[obj]) for obj in sorted(turn)]
    features += [math.dist(place[a][:2], place[b][:2]) for a, b in combinations(sorted(place), 2)]
    return features


def _yaw(quat: list[float], reference: list[float]) -> float:
    """How far *quat* is turned from *reference* about the vertical axis, between -pi and pi."""
    w, x, y, z = quat
    rw, rx, ry, rz = reference
    # The turn is quat * conjugate(reference); only its w and z are needed.
    angle = 2 * math.atan2(z * rw - w * rz - x * ry + y * rx, w * rw + x * rx + y * ry + z * rz)
    return math.remainder(angle, 2 * math.pi)
