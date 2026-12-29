<div align="center">

<img src="https://raw.githubusercontent.com/Alchedata/sia-physicalAI-eval/main/assets/alchedata_logo.jpeg" alt="Alchedata" width="220"/>

# SEPA-Eval

### Self-Evolving Physical AI Evaluation

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Built on AlphaBrain](https://img.shields.io/badge/Built%20on-AlphaBrain-teal.svg)](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/AlphaBrain/README.md)
[![Paper](https://img.shields.io/badge/Paper-White%20Paper-orange.svg)](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/paper/main.pdf)

<p align="center">
  <img src="https://raw.githubusercontent.com/Alchedata/sia-physicalAI-eval/main/assets/data_flywheel.png" width="72%" alt="SEPA-Eval Closed-Loop Data Flywheel"/>
</p>

**SEPA-Eval** turns a static robot benchmark into a living one. It records rollout failures, clusters them, mutates those scenes into new variants, and promotes only the variants that pass its gates: some model can solve them, and they separate good models from bad ones by more than chance.

```bash
pip install git+https://github.com/Alchedata/sia-physicalAI-eval
sepa-eval demo
```

[Architecture](#architecture) · [Installation](#installation) · [Quick Start](#quick-start) · [CLI Reference](#cli-reference) · [Testing](#testing) · [Status](#current-status) · [Paper](#citation)

</div>

---

## The Problem with Static Benchmarks

| Problem | What Happens |
|---|---|
| **Saturation** | Frontier models exceed 95%+ SR on LIBERO; the benchmark stops discriminating |
| **Misalignment** | Binary success rate misses fragile success, unsafe contact, and brittle grasp recovery |
| **Silent drift** | Scores look meaningful long after they stop predicting real deployment behavior |

SEPA-Eval goes after all three by making the benchmark itself an output of the evaluation process.

It starts from the scenes of an existing benchmark. The main one is [RoboCasa365](https://robocasa.ai): household tasks for a
mobile robot in kitchens that are built from a seed, on which current policies still have a lot of room. LIBERO is supported
too. **So far the RoboCasa365 part has only been tested on a stand-in, not in RoboCasa** (see [Status](#current-status)).

---

## Key Capabilities

- **Structured trace recording** — every episode writes its observations, actions, outcome, and failure step to a crash-safe SQLite + msgpack store
- **Failure mining** — heuristic detectors (timeout, out-of-reach, grasp, contact dynamics, recovery, pose, distractor, language) feed into DBSCAN clustering over compact trace embeddings
- **Directed search** — the next object moves are chosen from what earlier scenes showed, so runs go where one model works and another fails; see [below](#where-the-next-scenes-come-from)
- **Scenario mutation** — pose perturbation, material swap, distractor injection, instruction paraphrase, and horizon extension operators generate harder task candidates from failure seeds
- **Critic ensemble** — semantic critic (VLM judge), safety critic (force/collision heuristics), and robustness critic score the failed traces
- **Error bars** — every success rate comes with a 95% interval, and a scene is accepted only if the gap between two models is unlikely to be chance; close calls end as `undecided` and can get more runs
- **Promotion pipeline** — async gate execution with configurable timeouts; evidence recorded per task; human review queue for borderline decisions
- **Hard-case export** — failed episodes exported as `jsonl` or LeRobot-style parquet datasets, for use as training data
- **Self-evolution loop** — a single orchestrator command runs the full Evaluate → Diagnose → Generate → Validate → Promote → Report cycle
- **`/judge` VLM endpoint** — the policy server exposes an opt-in HTTP judge endpoint (`--judge_port` / `SEPA_JUDGE_PORT`) so the semantic critic can reuse the loaded VLA/VLM; graceful GPT-4o-mini fallback
- **Mutation replay** — scenes with moved objects are loaded back into the simulator (RoboCasa365: the same kitchen is rebuilt from its seed; LIBERO: poses are written into the start state), then checked: a scene whose objects fall, tip over, or get pushed away is rejected, and a change that cannot be loaded is reported instead of scored

---

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/Alchedata/sia-physicalAI-eval/main/assets/sepa_eval_architecture.png" width="55%" alt="SEPA-Eval System Architecture"/>
</p>

The closed-loop pipeline runs six stages on every evolution cycle:

1. **Evaluate** — run your policies through an `eval_fn` you provide (one for LIBERO is included); record structured rollout traces
2. **Diagnose** — classify failures by type and cluster traces with DBSCAN to extract reproducible failure seeds
3. **Generate** — apply mutation operators to failure seeds to produce harder task candidates
4. **Validate** — set near-duplicates aside, then roll candidates out through the promotion gates (solvable, reproducible, discriminative), with more runs where the first ones do not settle it; defer on timeout rather than hard-fail. Critics score the failed traces
5. **Promote** — admit candidates that clear all gates into the live benchmark distribution; log evidence per task
6. **Report** — surface capability frontiers, saturation signals, and model comparison across evolved benchmark slices

### Package Structure

```
src/sepa_eval/
  demo/           Toy 2D task that drives the full loop without a simulator
  hooks/          BenchmarkAdapter protocol + LiberoHook, RobocasaHook
  memory/         EvalMemory (SQLite WAL + msgpack trace store), schema
  mining/         FailureStepDetector, DBSCAN clustering, seed extraction
  mutation/       DirectedMoves, PosePerturbation, MaterialSwap, DistractorAdd, InstructionParaphrase, HorizonExtension
  critics/        Semantic critic (VLM), safety critic, robustness critic
  promotion/      Validation pipeline, promotion gates, run budget, human review queue
  evalfn/         LIBERO eval_fn and policy adapters (random, WebSocket, AlphaBrain)
  harness/        Runs LIBERO and RoboCasa365 through AI2's vla-evaluation-harness, and exports scenes to it
  replay/         Records where objects stand, and starts LIBERO or RoboCasa365 with them moved
  orchestrator/   Self-evolution loop
  exporter/       Hard-case dataset export (jsonl + LeRobot parquet)
  registry/       models.yaml-backed model registry + DB sync
  reporting/      Markdown report generation, task-model heatmaps
  scenes.py       How a scene names object poses, and how much two scenes differ
  stats.py        Intervals and tests on success counts
  configs/        mutation.yaml, orchestrator defaults, model configs
```

---

## Installation

Python 3.10 or newer. No simulator, GPU, or model weights are needed for the package itself.

```bash
pip install git+https://github.com/Alchedata/sia-physicalAI-eval
```

Or from a clone:

```bash
git clone https://github.com/Alchedata/sia-physicalAI-eval
cd sia-physicalAI-eval
pip install -e .
```

The core needs only `msgpack`, `PyYAML`, `scikit-learn`, and `jinja2`. Everything else is an extra:

| Extra | Adds | Needed for |
|---|---|---|
| `llm` | `openai`, `requests`, `Pillow`, `numpy` | Instruction paraphrase mutation and the semantic (VLM) critic |
| `parquet` | `pyarrow` | Parquet output from `export-hard-cases` (JSONL without it) |
| `ws` | `websocket-client` | `--policy ws:<uri>` |
| `all` | all of the above | |
| `harness` | `vla-eval` 0.11.0 (Python 3.11+) | `--real-eval harness`, see [below](#run-policies-with-vla-evaluation-harness) |
| `dev` | `all`, `pytest`, `ruff`, `black`, `websockets` | Running the tests |

From a clone, that is for example `pip install -e ".[llm,parquet]"`.

### Simulators and AlphaBrain

LIBERO, RoboCasa, and [AlphaBrain](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/AlphaBrain/README.md) are not installed by any extra. LIBERO and RoboCasa pin conflicting
versions and want their own environments; [SETUP.md](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/SETUP.md) covers them. AlphaBrain is only needed for
`--policy model:<path>`, which runs its QwenOFT model in process, and for its policy server's `/judge` endpoint. Install it
from this repo with `pip install -e ./AlphaBrain`, plus the model dependencies its README lists.

---

## Quick Start

```bash
sepa-eval demo
```

This runs the whole loop in a few seconds on a **toy 2D reaching task** with two hand-written policies: `reactive` looks
at the cup, `memorized` mostly goes back to where the cup was during training. It is not a robot simulator, but every
rollout, cluster, mutation, and gate decision is computed, not canned:

```
Toy 2D reaching task with two hand-written policies (not a robot simulator).
Brackets hold the 95% interval of a success rate.

1. Evaluate   success on the base task:  reactive 100% [91%, 100%]   memorized  52% [37%, 67%]
2. Diagnose   failures by type:  grasp 19
3. Mutate     12 new scenes from the clustered failures
4. Validate   every scene goes through the promotion gates:

   promoted  PosePerturbation  reactive 100% [84%, 100%]   memorized  15% [5%, 36%]
   promoted  PosePerturbation  reactive 100% [84%, 100%]   memorized  25% [11%, 47%]
   archived  PosePerturbation  not run: almost the same as an earlier scene
   promoted  PosePerturbation  reactive 100% [84%, 100%]   memorized   0% [0%, 16%]
   archived  PosePerturbation  not run: almost the same as an earlier scene
   promoted  PosePerturbation  reactive 100% [84%, 100%]   memorized   5% [1%, 24%]
   undecided PosePerturbation  reactive 100% [93%, 100%]   memorized  50% [37%, 63%]
   promoted  PosePerturbation  reactive 100% [84%, 100%]   memorized   0% [0%, 16%]
   promoted  PosePerturbation  reactive  65% [43%, 82%]    memorized   0% [0%, 16%]
   promoted  DistractorAdd     reactive 100% [84%, 100%]   memorized  30% [15%, 52%]
   promoted  DistractorAdd     reactive 100% [84%, 100%]   memorized  30% [15%, 52%]
   promoted  DistractorAdd     reactive 100% [84%, 100%]   memorized  30% [15%, 52%]

   9 of 12 promoted
```

Both policies look at the same base task, where `memorized` still passes about half the time. The loop finds its failures,
builds new scenes from them, and keeps the ones that expose it. It does not spend runs on a scene that is almost the
same as an earlier one, leaves a close call undecided, and drops scenes that not even `reactive` can solve.

Results land in `sepa_demo/run-1/`. The other commands work on that directory too:

```bash
sepa-eval --memory-dir sepa_demo/run-1 status
sepa-eval --memory-dir sepa_demo/run-1 diff reactive memorized
sepa-eval --memory-dir sepa_demo/run-1 export-hard-cases --output hard_cases --format jsonl
```

### Use your own environment

[`src/sepa_eval/demo/toy_reach.py`](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/src/sepa_eval/demo/toy_reach.py) is the shortest complete example. You need two things:

1. an environment with the four `BenchmarkAdapter` methods: `reset`, `step`, `get_task_id`, `get_scene_config`
2. an `eval_fn(candidate, model_id, n_trials) -> success_rate` that builds the candidate's scene and rolls out your policy.
   Each call has to make new runs; if yours walks through a list of start states, take a `first_trial` argument to go on
   where the last call stopped

`sepa-eval run --real-eval harness` brings its own: it runs any policy that vla-evaluation-harness can serve, on RoboCasa365 or
LIBERO, see [below](#run-policies-with-vla-evaluation-harness). For LIBERO without that harness there is
`--real-eval libero --policy <spec>`. Without an `eval_fn`, `sepa-eval run` still mines and mutates, but every candidate is
deferred, because no gate can check it.

---

## Where the Next Scenes Come From

`sepa-eval run` starts from recorded failures and moves the objects of those scenes. By default the moves are **directed**:

1. It draws 300 random moves that keep objects apart and, if the robot cannot drive, within its reach.
2. A random forest learns each model's success rate from the scenes of the same task that were judged before: where the
   objects stood, how far they were turned, and how far apart they were. Its trees vote on every move: would one model
   solve this scene, and another mostly fail?
3. Among the moves with the most votes, it takes the nine that lie farthest from all scenes tried so far.

Until eight scenes of a task have been judged there is nothing to learn from, and it only spreads the moves out. So the
search gets better when you call `run` again with the same `--memory-dir`. The gates judge every scene on new runs, so a
wrong guess costs runs but does not lower the bar. `--moves random` turns the search off.

This is how it compares **on simulated success rates, not in a robot simulator**. Every repeat draws a table with five
objects and a hidden rule for when the weaker model fails. All arms use the same gates and 2,000 runs, about 50 scenes with
two models. The numbers are promoted scenes, mean of 100 repeats
([script](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/docs_analysis/scripts/directed_moves.py)). In
parentheses: how many of them clearly differ, by more than 2 cm (or 10° if the rule is about turning), in the object that
the rule is about.

| The weaker model fails once an object was | random | always far | directed |
|---|---|---|---|
| moved to one side, by more than 3 to 6 cm | 4.3 (3.5) | 11.5 (7.0) | **31.8 (10.9)** |
| moved in two directions at once, by more than 2 to 4 cm | 1.7 (1.3) | 4.5 (3.0) | **14.7 (4.5)** |
| turned by more than 10 to 20° | 8.6 (2.5) | 23.2 (2.8) | **32.7** (2.7) |
| moved 3 to 6 cm closer to its neighbour | 2.3 (2.0) | 3.8 (3.1) | **16.4 (9.3)** |
| moved to one side, but 3 cm further both models fail | 3.2 (2.4) | 6.2 (4.0) | **14.8 (5.2)** |
| moved at all | 33.9 (17.8) | 46.7 (26.4) | 47.6 (26.9) |
| two of these rules, for two objects | 6.2 (6.1) | 14.5 (14.3) | **32.6 (31.2)** |
| (never: both models are equally good) | 0.0 | 0.0 | 0.0 |

How to read this:

- "Always far" is random too, but every object may move up to 10 cm and turn up to 30°. That alone does much better than
  the mixed distances of `--moves random`.
- Many directed scenes resemble each other in what matters, so the numbers in parentheses are the fairer ones. With 1,000
  runs for each arm the lead over "always far" is smaller, and for turned objects there is none.
- With two rules, directed moves found both in 56% of the repeats, no more often than "always far".
- The simulated rules are simple, and closeness to a neighbour is one of the things the forest is shown. Whether real
  policies fail in regions that can be learned like this is not known yet.

The idea of learning from past outcomes with decision trees while keeping test cases apart comes from
[FATE-VLA](https://github.com/pablovalle/FATE-VLA), and that of testing where the outcome is open from RoboGate. The
implementation is our own.

---

## How a Scene Is Judged

A success rate from 20 runs is a rough estimate: 10 of 20 fits any true rate from about 30% to 70%. So the gates look at
intervals, not only at the measured numbers.

1. **Not redundant**: a scene is archived without a single run if every object is within 2 cm and 10° of where a promoted
   scene of the same task has it, or an earlier scene of the batch. Set `redundancy: {max_shift: 0.02, max_turn_deg: 10}`
   in the file passed with `--config` to change that.
2. Every model gets 20 runs on the scene. The other gates all judge these same runs.
3. **Solvable** and **reproducible** pass if some model succeeds in at least 50% of its runs and some model fails in at
   least 60%. They reject only if the whole interval misses the threshold.
4. **Discriminative** passes if two models are at least 20 points apart *and* Fisher's exact test says a gap that large is
   unlikely between equal models. It rejects if no gap of 20 points is plausible.
5. If a gate cannot tell, every model is topped up to 50 runs and all gates judge again. After that the scene is
   `undecided`. `sepa-eval promote --status undecided --gate-trials 100` goes on from the 50 runs it has.

The chance of accepting even one scene on which all models are equally good is at most 5% **for a whole batch**, however
many scenes are in it. Every `run` is a batch of its own. That budget is split evenly over the scenes and over all pairs of models, and each further look at
a scene may use half of what is left. It covers this one mistake only. The 50%, 60%, and 20-point thresholds are compared
with the measured rates.

How many runs per model a gap usually takes (80% of the time, at the second look):

| True success rates | 1 scene | batch of 10 | batch of 50 |
|---|---|---|---|
| 95% and 30% | 14 | 20 | 24 |
| 90% and 40% | 23 | 33 | 39 |
| 80% and 40% | 37 | 53 | 64 |
| 70% and 40% | 67 | 96 | 117 |
| 60% and 40% | 148 | 216 | 262 |

Compared with the rule used before, on simulated runs ([script](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/docs_analysis/scripts/promotion_error_rates.py)):

| | Before | Now |
|---|---|---|
| Two equal models at 50% pass the gap check | 22% | 2% |
| Five equal models at 50% pass the gap check | 71% | 1% |
| Batch of 50 scenes, two equal models at 50%: at least one accepted | 98% | 0.6% |
| Scenes with true rates of 95% and 30% accepted, in a batch of 50 | 89% | 97% |
| Scenes with true rates of 70% and 35% accepted, in a batch of 50 | 62% | 35%, and 64% undecided |
| Runs per model and scene | 50 | 20 to 50 |

A mutated scene fixes the pose of every object, so its runs differ only in the robot's start pose and in the policy's own
randomness. The result then holds for that exact layout.

- **RoboCasa365** draws the robot's start position for each run by its own rule, usually up to 15 cm one way and 5 cm
  the other. SEPA-Eval seeds that draw with the number of the run, so there is no limit on the number of runs,
  and run 7 of a scene starts from the same position for every model.
- **LIBERO** stores 50 start states per task. Runs beyond that repeat them and are no longer independent, so the intervals
  come out too narrow; `--real-eval libero` warns about it.

---

## CLI Reference

| Command | Description |
|---|---|
| `demo` | Run the whole loop on a toy task, no simulator needed |
| `run` | Run the full closed-loop evolution cycle |
| `eval` | Register a model and run CI-style evaluation checks |
| `promote` | Run the promotion pipeline on pending candidates |
| `report` | Generate a Markdown report with heatmaps |
| `export-hard-cases` | Export failed episodes as a training dataset |
| `diff` | Compare task-level success rates between two models, marking the differences that could be chance |
| `export-scenes` | Write promoted scenes as a benchmark for vla-evaluation-harness |
| `import-harness` | Store the results of a vla-evaluation-harness run |
| `sync-models` | Sync `configs/models.yaml` into the database |
| `prune` | Remove old trace files while preserving DB rows |
| `review list` | List candidates awaiting human review |
| `review approve` | Promote a candidate manually |
| `status` | Show memory statistics and evolution metrics |

Default storage root: `SEPA_MEMORY_DIR` env var, or `./eval_memory/`.

---

## Run Policies with vla-evaluation-harness

[vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness), published by Ai2, serves many robot policies and
runs the simulator in Docker. SEPA-Eval can use it for every rollout, so neither LIBERO, RoboCasa365, nor the model
has to be installed next to SEPA-Eval.

> Tested with the real harness, version 0.11.0: its command line, model server, recording, and export, with stand-ins for
> LIBERO, RoboCasa365, and the policies. It has **not** been run in the harness's containers, in either simulator, or with a
> real model yet.

You need `pip install -e ".[harness]"`, Docker with the harness's image for the benchmark, and one running model server per
policy. The harness's repository has the server configs, for RoboCasa365 one for GR00T N1.5. With two of its checkpoints:

```bash
docker pull ghcr.io/allenai/vla-evaluation-harness/robocasa365:latest
# each in its own terminal, with ROBOCASA365_GROOT_CKPT set to another checkpoint
vla-eval serve -c configs/model_servers/groot/robocasa365.yaml --address 0.0.0.0:8000
vla-eval serve -c configs/model_servers/groot/robocasa365.yaml --address 0.0.0.0:8001
```

Then run the loop. It evaluates the original tasks, moves objects in scenes where a policy failed, and sends the new scenes
through the gates:

```bash
sepa-eval run --real-eval harness --harness-shards 8 \
  --models early=ws://localhost:8000,late=ws://localhost:8001
```

`--suite` chooses the tasks:

| `--suite` | Tasks |
|---|---|
| `robocasa365_pick_place` (default) | 6 tasks of RoboCasa365 in which one loose object is picked up, so that moving it changes the task |
| `robocasa365_atomic` | the 18 single-skill tasks of its "Atomic-Seen" set, which include those 6 |
| `robocasa365` | all its 50 evaluation tasks |
| `libero_spatial`, `libero_object`, ... | a LIBERO suite; needs the image `ghcr.io/allenai/vla-evaluation-harness/libero:latest` and policies trained for LIBERO, such as `configs/model_servers/lerobot/pi05_libero.yaml` |

Promoted scenes can be run on any other policy, as a benchmark in the harness itself:

```bash
sepa-eval export-scenes --output scenes.yaml
vla-eval run --config scenes.yaml --server-url ws://localhost:8002 --output-dir results
sepa-eval import-harness results/*_aggregate.json --model other-policy
```

`import-harness` also reads runs of the harness's own LIBERO and RoboCasa365 benchmarks. Those do not say where the objects
stood, so their failures cannot be turned into moved scenes.

- Start states, kitchens, settling, cameras, step limits, and the success check are the harness's own. `--max-steps` has no effect here.
- For LIBERO, 50 runs per scene and policy is the most you can ask for, because it has 50 start states per task.
- RoboCasa365 episodes end at the first success the harness credits, not at the step limit. That saves time and changes no
  score.
- One config holds scenes of one benchmark, because each has its own image. If you have both, use
  `export-scenes --benchmark libero` or `--benchmark robocasa365`.
- Crashed episodes are not counted as failures: the scene is deferred, with the reason. The harness's own `mean_success` does
  count them.
- `scenes.yaml` mounts the SEPA-Eval package from where it is installed. On another machine, export it again there.
- Settings for the harness, such as `docker.gpus` or `render: cpu`, go into a YAML file passed with `--harness-config`.

---

## Recording LIBERO Episodes

```python
from sepa_eval.hooks.libero_trace_hook import run_libero_episode_with_trace
from sepa_eval.memory.eval_memory import EvalMemory
from sepa_eval.memory.schema import TraceIdentity

memory = EvalMemory(
    db_path="../eval_memory/eval.db",
    memory_dir="../eval_memory/traces",
)

trace = run_libero_episode_with_trace(
    env=libero_env,
    policy_fn=policy_fn,
    memory=memory,
    identity=TraceIdentity(
        trace_id="trace-001",
        eval_run_id="run-001",
        benchmark="libero_spatial",
        task_id="pick_red_cup",
        task_instruction="pick up the red cup",
        model_id="alphabrain-v2",
        model_version="v2.1",
    ),
)
```

LIBERO starts with its objects in mid-air, so the recorder first waits 10 idle steps for them to come to rest. The trace
keeps those resting poses; that is what pose mutations move. Traces recorded without poses, or before the objects had
come to rest, have to be recorded again: they are refused with a message.

### RoboCasa365

```python
import gymnasium as gym
import robocasa.wrappers.gym_wrapper  # registers the envs
from sepa_eval.hooks.robocasa_trace_hook import run_robocasa_episode_with_trace

env = gym.make("robocasa/PickPlaceCounterToCabinet", split="pretrain")
trace = run_robocasa_episode_with_trace(
    env, "PickPlaceCounterToCabinet", policy_fn, memory, identity, seed=0, max_steps=750
)
```

RoboCasa has no stored start states: each episode builds a kitchen from a seed. The trace keeps that seed, what the kitchen
contains, and where every object came to rest. `sepa_eval.replay.reset_kitchen(env, 0, scene_config, trial=n)` builds the
same kitchen again with the objects where the scene puts them, and a different robot start position for each trial. If
another version of RoboCasa builds a different kitchen from the seed, it refuses.

Moved objects are kept from overlapping, as in LIBERO, but not within a fixed distance of the robot: this one drives. An
object that falls off the counter or is pushed out of a drawer makes the scene invalid, and it is rejected.

> Written from RoboCasa 1.0.1's code and tested on a stand-in. It has **not** been run in RoboCasa itself yet.

---

## Report and Dashboard Preview

[`demo/`](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/demo/README.md) renders the Markdown report and an HTML dashboard from **made-up** traces, to show what the
reports look like. The model names and success rates in it are invented.

```bash
./demo/run_customer_demo.sh --no-pause
```

---

## Testing

```bash
pip install -e ".[dev]"
pytest
```

On 2026-12-29, on Linux with Python 3.13: **294 passed, 3 skipped** in about 30 seconds. Skipped are a placeholder for a
live-simulator run and, without the harness, its tests. With Python 3.11 and the harness: 312 passed, 1 skipped.

`tests/test_contract_real_components.py` and `tests/test_demo.py` assemble the real orchestrator, memory, mining, mutation,
critics, and promotion pipeline. `tests/alphabrain/` checks the contract with AlphaBrain's policy server using fake models.
`tests/test_moved_objects.py` follows a moved object from recording to replay on a stand-in for LIBERO without real physics.
`tests/test_robocasa_replay.py` does the same for a RoboCasa365 kitchen.
`tests/test_harness.py` runs the connection to vla-evaluation-harness against a stand-in.
`tests/test_harness_robocasa.py` does so for RoboCasa365.
`tests/test_harness_real.py` and `tests/test_harness_robocasa_real.py` use the real harness and are skipped unless it is
installed (`pip install -e ".[dev,harness]"`, 18 tests, about a minute). No test runs a simulator or a real model.

To try the RoboCasa365 part in RoboCasa itself, without a model or a GPU, run
`bash docs_analysis/scripts/robocasa_check.sh` on x86-64 Linux with Docker. It downloads Ai2's image, well over 10 GB. Nobody
has run it on a real kitchen yet.

> **Known environment pitfall:** on some Anaconda installs an outdated `threadpoolctl`
> makes scikit-learn's DBSCAN crash with `AttributeError: 'NoneType' object has no
> attribute 'split'`. Fix with `pip install -U threadpoolctl`.

---

## Current Status

Alpha. The loop works end to end on the toy task above. **It has not yet produced a useful result on a real simulator.**

What has been run on LIBERO so far ([log](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/docs_analysis/REAL_E2E_SETUP.md)): five recorded episodes with an untrained
action head, none successful, and 15 candidates judged with a random policy, all rejected as unsolvable. Because of a bug
fixed since, all 15 ran the original scene. The run says nothing about any model or any mutated scene.

On 2026-12-29 moved objects were checked in LIBERO's physics, without camera images or a model: 171 moved scenes from 19
tasks. 155 came to rest where they were put (80 of 90 in `libero_spatial`) and were still there 30 steps later. The other
16 were rejected because an object tipped over, fell, or was pushed away. One cycle with a random policy ran from recording
to the gates.

Known gaps before a real result:

- no trained model has been run on a moved scene yet, in LIBERO or anywhere else
- two scenes with the same objects count as different as soon as one object moved more than 2 cm, whether it matters or not
- directed moves learn for each task separately, so a suite with ten tasks needs about eight judged scenes in every one; in
  RoboCasa365 every recorded kitchen counts as a task of its own, because its furniture and objects are different
- objects are moved without regard to the instruction: "the bowl next to the plate" may end up elsewhere
- `sepa-eval run` does not label failure types by itself; call `FailureClassifier` when you record a trace, as the demo does
- the classifier's `out_of_reach` rule counts the gripper command, so LIBERO's ±1 gripper actions always trigger it
- `report` and `diff` need success rates written with `EvalMemory.record_model_task_result`; only the demo does that today
- `--real-eval libero` can load moved objects only: distractor, material, paraphrase, and horizon candidates are deferred with the reason
- `--real-eval harness` has the same limit, and has not been run in LIBERO, in RoboCasa365, or in the harness's containers yet
- with `--real-eval harness` all failures look alike ("timeout"), so one cycle builds its new scenes from one failed episode
- everything about RoboCasa365 has been tested on a stand-in only: no kitchen has been simulated yet
- in RoboCasa365 an object inside a drawer or a toaster has little room, so many of its moves will probably be rejected

See [TODOS.md](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/TODOS.md) for the detailed checklist.

---

## Citation

If you use SEPA-Eval in your research, please cite:

```bibtex
@article{alchedata2026sepa,
  title   = {Self-Evolving Agents for Physical AI Evaluation},
  author  = {Alchedata},
  year    = {2026},
  note    = {White paper. \url{https://github.com/Alchedata/sia-physicalAI-eval}}
}
```

---

## Repository Layout

```
.
├── src/sepa_eval/           SEPA-Eval, the installable package
├── tests/                   Its test suite
├── AlphaBrain/              AlphaBrain VLA framework (optional)
├── demo/                    Made-up traces and the HTML dashboard renderer
├── paper/                   ACM acmart white paper source
├── docs_analysis/           Architecture evaluation reports + improvement plan
├── assets/                  Diagrams and logos
├── PRD_SEPA_VLA_Eval.md     Product and system specification
└── TODOS.md                 Implementation status tracker
```

---

## Acknowledgments

SEPA-Eval was built on [AlphaBrain](https://github.com/AlphaBrainGroup/AlphaBrain) by the AlphaBrain Group. The `AlphaBrain/` directory contains the AlphaBrain framework, which provides the model, training, deployment, and benchmark code that SEPA-Eval extends; the SEPA-Eval package itself lives in `src/sepa_eval/` and runs without it. AlphaBrain is in turn mainly forked from [starVLA](https://github.com/starVLA/starVLA). See the [AlphaBrain README](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/AlphaBrain/README.md#acknowledgments) for the full list of upstream projects.

`sepa_eval.harness` builds on [vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness) (Choi et al., 2026; Apache 2.0), published by Ai2. It is used through its command line and its benchmark class; none of its code is copied here. If you publish results from it, please cite [their paper](https://arxiv.org/abs/2603.13966) too.

---

## License

SEPA-Eval is released under the [MIT License](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/LICENSE), Copyright (c) 2026 Alchedata AI, Inc. The code in `AlphaBrain/` is Copyright (c) AlphaBrain Group, under the MIT license in [AlphaBrain/LICENSE](https://github.com/Alchedata/sia-physicalAI-eval/blob/main/AlphaBrain/LICENSE). The installed package carries both notices. Some bundled third-party files carry their own license headers.

---

<div align="center">

<img src="https://raw.githubusercontent.com/Alchedata/sia-physicalAI-eval/main/assets/alchedata_logo.jpeg" alt="Alchedata" width="160"/>

**[Alchedata](https://alchedata.com)** — DATA INFRA 2.0 for Physical AI

*Closed-loop eval → data → better checkpoints, automatically.*

</div>
