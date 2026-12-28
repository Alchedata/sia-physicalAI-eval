#!/usr/bin/env python3
"""How often do the promotion gates get it wrong?  Old rule against new rule, on simulated runs.

Every model gets a true success rate on a scene, each run is a coin flip with that rate, and the gates decide.  The new
rule is the shipped code (``PromotionPipeline`` with its default ``TrialPlan``).  The old rule is what the gates did
before error bars: 10, 20 and 20 fresh runs per model, each compared to its threshold as measured.

    python docs_analysis/scripts/promotion_error_rates.py            # about a minute
    python docs_analysis/scripts/promotion_error_rates.py --repeats 1000
"""

import argparse
import random

from sepa_eval.promotion import (
    DiscriminativePowerGate,
    PromotionPipeline,
    ReproducibilityGate,
    SolvabilityGate,
)

ALL_GATES = [SolvabilityGate(), ReproducibilityGate(), DiscriminativePowerGate()]
OLD_RUNS = 50  # 10 + 20 + 20


def flips(rng, rate, n):
    return sum(rng.random() < rate for _ in range(n)) / n


def old_rule(rng, rates, gap_only=False):
    gap = [flips(rng, r, 20) for r in rates]
    promoted = max(gap) - min(gap) >= 0.2
    if not gap_only:
        promoted &= max(flips(rng, r, 10) for r in rates) >= 0.5
        promoted &= min(flips(rng, r, 20) for r in rates) <= 0.4
    return promoted


def new_rule(rng, rates, n_scenes, gates):
    models = {f"m{i}": r for i, r in enumerate(rates)}
    status, evidence = PromotionPipeline(gates, run_inline=True).run(
        None, eval_fn=lambda _, m, n: flips(rng, models[m], n), model_ids=list(models), n_scenes=n_scenes
    )
    return status, evidence["runs"]["counts"]["m0"][1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng, n = random.Random(args.seed), args.repeats

    print(f"{n} simulated scenes per row; standard error at most {0.5 / n**0.5:.1%}\n")

    print("Two equally good models: how often is there a 'gap'? (gap check alone, one scene)")
    for rate in (0.3, 0.5, 0.7, 0.9):
        old = sum(old_rule(rng, [rate] * 2, gap_only=True) for _ in range(n)) / n
        new = sum(new_rule(rng, [rate] * 2, 1, [DiscriminativePowerGate()])[0] == "promoted" for _ in range(n)) / n
        print(f"  both at {rate:.0%}:  old {old:6.1%}   new {new:6.1%}")

    print("\nThe same with more models, all at 50%")
    for m in (3, 5):
        old = sum(old_rule(rng, [0.5] * m, gap_only=True) for _ in range(n)) / n
        new = sum(new_rule(rng, [0.5] * m, 1, [DiscriminativePowerGate()])[0] == "promoted" for _ in range(n)) / n
        print(f"  {m} models:     old {old:6.1%}   new {new:6.1%}")

    batches = n // 10
    print(f"\nA batch of 50 scenes, two equal models at 50%, all gates ({batches} batches)")
    wrong = {"old": [], "new": []}
    for _ in range(batches):
        wrong["old"].append(sum(old_rule(rng, [0.5] * 2) for _ in range(50)))
        wrong["new"].append(sum(new_rule(rng, [0.5] * 2, 50, ALL_GATES)[0] == "promoted" for _ in range(50)))
    for name, counts in wrong.items():
        print(
            f"  {name}: {sum(counts) / batches:.2f} scenes promoted by mistake per batch, "
            f"at least one in {sum(c > 0 for c in counts) / batches:.1%} of batches"
        )

    print("\nModels that really differ, all gates, batch of 50 scenes")
    print("  true rates    old: promoted | new: promoted  undecided  rejected   runs per model (old: 50)")
    for rates in ((0.95, 0.10), (0.95, 0.30), (0.90, 0.40), (0.80, 0.30), (0.70, 0.35)):
        old = sum(old_rule(rng, rates) for _ in range(n)) / n
        results = [new_rule(rng, rates, 50, ALL_GATES) for _ in range(n)]
        share = {s: sum(r[0] == s for r in results) / n for s in ("promoted", "undecided", "rejected")}
        runs = sum(r[1] for r in results) / n
        print(
            f"  {rates[0]:.0%} vs {rates[1]:<5.0%} {old:12.0%}     | {share['promoted']:12.0%} "
            f"{share['undecided']:10.0%} {share['rejected']:9.0%}   {runs:.0f}"
        )


if __name__ == "__main__":
    main()
