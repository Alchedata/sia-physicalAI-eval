#!/usr/bin/env python3
"""Do directed moves find more scenes that separate two models than random moves, with the same number of runs?

This is not a robot simulator.  Every repeat draws a table with five objects and a rule for when the weaker model fails,
for instance "one of the objects was moved more than 4 cm in some direction" or "it came close to its neighbour".  A run
is a coin flip with the success rate that the rule gives.  Everything else is the shipped code: moves, duplicate removal,
gates, and memory.  "Clearly different" scenes are more than 2 cm apart in the object that decides (10 degrees for
"turned"); the objects that do not matter are ignored.  Each arm starts with an empty memory and stops at the same number
of runs.

    random    PosePerturbation as it is: moves of up to 2, 5, and 10 cm
    far       the same, but always up to 10 cm and 30 degrees; needs no learning
    directed  DirectedMoves with its default settings

    python docs_analysis/scripts/directed_moves.py                 # about 4 minutes on 4 cores
    python docs_analysis/scripts/directed_moves.py --repeats 10
"""

import argparse
import logging
import math
import random
import tempfile
from multiprocessing import Pool
from statistics import mean

from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.mutation import DirectedMoves, PosePerturbation
from sepa_eval.promotion import (
    DiscriminativePowerGate,
    PromotionPipeline,
    RedundancyGate,
    ReproducibilityGate,
    SolvabilityGate,
)

OBJECTS = [f"object{i}" for i in range(5)]
MODELS = ["strong", "weak"]
RULES = {
    "side": "one object moved 3 to 6 cm or more to one side",
    "corner": "one object moved 2 to 4 cm or more in two directions at once",
    "turned": "one object turned by 10 to 20 degrees or more",
    "near": "one object came 3 to 6 cm closer to its neighbour",
    "band": "like side, but 3 cm further the strong model fails too",
    "anywhere": "one object moved at all (2 cm)",
    "two rules": "side for one object, near for another",
    "equal": "no rule: both models are equally good",
}


class World:
    """A table with five objects and the true success rates of both models on it."""

    def __init__(self, rng, rule):
        self.rng, self.rule = rng, rule
        self.place = {}
        while len(self.place) < len(OBJECTS):
            spot = (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2))
            if all(math.dist(spot, other) > 0.1 for other in self.place.values()):
                self.place[OBJECTS[len(self.place)]] = spot
        self.target, self.other = rng.sample(OBJECTS, 2)
        self.angle = rng.uniform(-math.pi, math.pi)
        self.limit = rng.uniform(0.02, 0.04) if rule == "corner" else rng.uniform(0.03, 0.06)
        self.turn = math.radians(rng.uniform(10, 20))
        self.strong, self.weak, self.weak_fails = rng.uniform(0.85, 1), rng.uniform(0.7, 0.9), rng.uniform(0, 0.25)

    def failed_scene(self):
        """The start of a failed run on the original task, whose objects never stand in exactly the same place."""
        scene = {"placement_limits": {"radius": dict.fromkeys(OBJECTS, 0.04), "robot_base": [-0.6, 0.0]}}
        for obj, spot in self.place.items():
            scene[f"{obj}_pos"] = [v + self.rng.uniform(-0.01, 0.01) for v in spot] + [0.9]
            scene[f"{obj}_quat"] = [1.0, 0.0, 0.0, 0.0]
        return scene

    def _moved(self, scene, obj):
        return [now - then for now, then in zip(scene[f"{obj}_pos"][:2], self.place[obj], strict=True)]

    def _side(self, scene, obj, angle):
        dx, dy = self._moved(scene, obj)
        return dx * math.cos(angle) + dy * math.sin(angle)

    def _near(self, scene, obj):
        def gaps(place):
            return {o: math.dist(place[o], place[obj]) for o in OBJECTS if o != obj}

        nominal = gaps(self.place)
        neighbour = min(nominal, key=nominal.get)
        now = gaps({o: scene[f"{o}_pos"][:2] for o in OBJECTS})
        return now[neighbour] < nominal[neighbour] - self.limit

    def broken_rules(self, scene):
        w, _, _, z = scene[f"{self.target}_quat"]
        side = self._side(scene, self.target, self.angle)
        checks = {
            "side": side > self.limit,
            "band": side > self.limit,
            "corner": min(side, self._side(scene, self.target, self.angle + math.pi / 2)) > self.limit,
            "turned": abs(2 * math.atan2(z, w)) > self.turn,
            "near": self._near(scene, self.target),
            "anywhere": math.hypot(*self._moved(scene, self.target)) > 0.02,
            "equal": False,
        }
        if self.rule == "two rules":
            checks = {"side": checks["side"], "near": self._near(scene, self.other)}
            return {name for name, broken in checks.items() if broken}
        return {self.rule} if checks[self.rule] else set()

    def rates(self, scene):
        if self.rule == "equal":
            return {"strong": self.weak, "weak": self.weak}
        too_far = self.rule == "band" and self._side(scene, self.target, self.angle) > self.limit + 0.03
        strong = 0.05 if too_far else self.strong
        return {"strong": strong, "weak": self.weak_fails if self.broken_rules(scene) else self.weak}


def run_arm(job):
    arm, rule, repeat, budget = job
    logging.disable(logging.CRITICAL)
    random.seed(f"moves {rule} {repeat}")  # the operators draw from the global generator
    world = World(random.Random(f"world {rule} {repeat}"), rule)  # the same world for every arm
    coin = random.Random(f"runs {arm} {rule} {repeat}")
    runs, promoted = 0, []

    def eval_fn(candidate, model_id, n_trials):
        nonlocal runs
        runs += n_trials
        rate = world.rates(candidate.scene_config)[model_id]
        return sum(coin.random() < rate for _ in range(n_trials)) / n_trials

    gates = [SolvabilityGate(), ReproducibilityGate(), DiscriminativePowerGate()]
    with tempfile.TemporaryDirectory() as folder:
        memory = EvalMemory(db_path=":memory:", memory_dir=folder)
        operator = {
            "random": PosePerturbation,
            "far": lambda: PosePerturbation(delta_pos=[0.10] * 3, delta_rot_deg=[30.0] * 3),
            "directed": lambda: DirectedMoves(memory, MODELS),
        }[arm]()
        while runs < budget:
            batch = operator.generate(world.failed_scene(), "pick up the object", "trace", "simulated")
            for candidate in batch:
                memory.record_candidate_task(candidate)
            batch = RedundancyGate().archive_duplicates(batch, memory)
            for candidate in batch:
                status, evidence = PromotionPipeline(gates, run_inline=True).run(
                    candidate, eval_fn=eval_fn, model_ids=MODELS, n_scenes=len(batch)
                )
                memory.update_task_promotion_status(candidate.task_id, status, evidence)
                if status == "promoted" and runs <= budget:
                    promoted.append(candidate.scene_config)
        memory.close()

    if rule == "equal":
        return arm, rule, len(promoted), 0, 0
    clearly_new = []  # looking only at what decides: the place of one or two objects, or the turn of one
    for scene in promoted:
        if rule == "turned":
            decisive = [[2 * math.atan2(scene[f"{world.target}_quat"][3], scene[f"{world.target}_quat"][0])]]
        else:
            objects = (world.target, world.other) if rule == "two rules" else (world.target,)
            decisive = [scene[f"{obj}_pos"][:2] for obj in objects]
        enough = math.radians(10) if rule == "turned" else 0.02
        if all(max(map(math.dist, decisive, seen)) > enough for seen in clearly_new):
            clearly_new.append(decisive)
    found = set().union(*(world.broken_rules(scene) for scene in promoted))
    return arm, rule, len(promoted), len(clearly_new), len(found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--runs", type=int, nargs="+", default=[1000, 2000], help="runs per arm, both models together")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    arms = ["random", "far", "directed"]

    with Pool(args.processes) as pool:
        for budget in args.runs:
            jobs = [(arm, rule, i, budget) for rule in RULES for arm in arms for i in range(args.repeats)]
            results = pool.map(run_arm, jobs, chunksize=4)
            print(f"\n{budget} runs, mean of {args.repeats} repeats")
            print(f"{'':10} {'promoted scenes':^26}  {'clearly different ones':^26}")
            print(f"{'':10} {''.join(f'{arm:>9}' for arm in arms)}  {''.join(f'{arm:>9}' for arm in arms)}")
            for rule in RULES:
                rows = {arm: [r[2:] for r in results if r[:2] == (arm, rule)] for arm in arms}
                cells = [
                    "".join(f"{mean(r[column] for r in rows[arm]):9.1f}" for arm in arms)
                    for column in ((0,) if rule == "equal" else (0, 1))
                ]
                line = f"{rule:10} " + "  ".join(cells)
                if rule == "two rules":
                    line += "   both rules found: " + ", ".join(
                        f"{arm} {mean(r[2] == 2 for r in rows[arm]):.0%}" for arm in arms
                    )
                if rule == "equal":
                    line += "   at least one by mistake: " + ", ".join(
                        f"{arm} {mean(r[0] > 0 for r in rows[arm]):.0%}" for arm in arms
                    )
                print(line)
    print("\nWhen the weaker model fails:")
    for rule, text in RULES.items():
        print(f"  {rule:10} {text}")


if __name__ == "__main__":
    main()
