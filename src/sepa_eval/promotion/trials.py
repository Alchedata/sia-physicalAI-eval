"""
trials.py — the runs that the promotion gates judge a scene on.

All gates look at the same runs.  Every model first gets ``plan.looks[0]`` runs on the scene.  If they do not settle
it, the runs are topped up to ``plan.looks[1]``, and so on, so a clear case costs little and a close one gets more.

Two things would let chance in if they were ignored, and both are paid for here:

* **Many scenes.**  Test 50 scenes at 5% each and two or three get in by luck.  ``plan.alpha`` is therefore the budget
  for a whole batch, split evenly over its scenes (Bonferroni).
* **Looking more than once.**  Each look at a scene may use half of what is left of its budget: 1/2, 1/4, 1/8, ...
  The sum never exceeds the budget, so a scene that is still undecided can get more runs later without cheating.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class TrialPlan:
    """How many runs a scene gets and how sure a decision has to be."""

    #: Runs per model, in total, at each point where a decision is tried.  LIBERO stores 50 start states per task.
    looks: tuple[int, ...] = (20, 50)
    #: Chance that a batch lets in even one scene on which all models are equally good.
    alpha: float = 0.05
    #: Chance of rejecting one scene that does meet a gate's threshold.
    reject_alpha: float = 0.05

    def __post_init__(self) -> None:
        looks = tuple(int(n) for n in self.looks)
        if not looks or looks[0] < 1 or list(looks) != sorted(set(looks)):
            raise ValueError(f"looks must be increasing run counts, got {self.looks}")
        object.__setattr__(self, "looks", looks)


class SceneTrials:
    """Success counts of every model on one scene, collected on demand.

    Parameters
    ----------
    eval_fn:
        ``eval_fn(candidate, model_id, n_trials) -> success rate``.  Each call has to make new runs.  If it takes a
        ``first_trial`` argument it gets the number of runs already made, so it can go on with the next start state.
    n_scenes:
        Scenes in the batch this one is decided with.
    previous:
        :meth:`state` of an earlier decision on this scene.  Its runs and its spent budget carry over.
    """

    def __init__(
        self,
        candidate: Any,
        eval_fn: Callable[..., float],
        model_ids: list[str] | None = None,
        plan: TrialPlan | None = None,
        n_scenes: int = 1,
        previous: dict | None = None,
    ) -> None:
        self.plan = plan or TrialPlan()
        self.model_ids = list(dict.fromkeys(model_ids or ["default"]))
        self._candidate = candidate
        self._eval_fn = eval_fn
        self._takes_first_trial = _takes_first_trial(eval_fn)
        self._settings = getattr(eval_fn, "settings", None)

        previous = previous or {}
        self._scene_alpha = previous.get("scene_alpha", self.plan.alpha / max(1, n_scenes))
        self._looks = previous.get("looks", 0)
        counts = previous.get("counts", {})
        if set(counts) != set(self.model_ids) or previous.get("settings") != self._settings:
            counts = {}  # runs under other conditions do not add up with new ones; the budget they used stays used
        self._counts = {m: tuple(counts.get(m, (0, 0))) for m in self.model_ids}

        done = min(n for _, n in self._counts.values())
        self._target = next((n for n in self.plan.looks if n > done), done)

    def counts(self) -> dict[str, tuple[int, int]]:
        """``{model: (successes, runs)}`` at the current look; makes the runs that are still missing."""
        made_runs = False
        for model_id, (successes, runs) in self._counts.items():
            missing = self._target - runs
            if missing <= 0:
                continue
            extra = {"first_trial": runs} if self._takes_first_trial else {}
            rate = float(self._eval_fn(self._candidate, model_id, missing, **extra))
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"eval_fn returned {rate} for model {model_id}; a success rate is between 0 and 1")
            self._counts[model_id] = (successes + round(rate * missing), runs + missing)
            made_runs = True
        self._looks += made_runs
        return dict(self._counts)

    def extend(self) -> bool:
        """Move on to the plan's next look; False if there is none."""
        bigger = [n for n in self.plan.looks if n > self._target]
        if bigger:
            self._target = bigger[0]
        return bool(bigger)

    @property
    def alpha(self) -> float:
        """Chance this look has of calling two equal models different, over all pairs of models."""
        return self._scene_alpha / 2 ** max(1, self._looks)

    @property
    def reject_alpha(self) -> float:
        return self.plan.reject_alpha / 2 ** max(1, self._looks)

    def state(self) -> dict:
        """What a later decision on this scene has to know; plain JSON types."""
        return {
            "counts": {m: list(c) for m, c in self._counts.items()},
            "looks": self._looks,
            "scene_alpha": self._scene_alpha,
            "settings": self._settings,
        }


def _takes_first_trial(eval_fn: Callable) -> bool:
    try:
        return "first_trial" in inspect.signature(eval_fn).parameters
    except (TypeError, ValueError):
        return False
