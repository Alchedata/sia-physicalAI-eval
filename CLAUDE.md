# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repository Is

This repo implements **SEPA-Eval** — a self-evolving VLA evaluation system as a standalone package that can also drive **AlphaBrain**. It extends static benchmark evaluation with a closed-loop pipeline that observes failures, generates harder test variants, validates them, and promotes them into the live benchmark distribution.

The full specification lives in [PRD_SEPA_VLA_Eval.md](PRD_SEPA_VLA_Eval.md). Open tasks are tracked in [TODOS.md](TODOS.md).

## Repository Layout

| Path | Contents |
|---|---|
| `src/sepa_eval/` | SEPA-Eval Python package (installed from the repo root as `sepa-eval`) |
| `tests/` | Its tests; `tests/alphabrain/` needs the `AlphaBrain/` tree |
| `AlphaBrain/` | VLA framework (training, evaluation, deployment, benchmarks); optional for `sepa_eval` |
| `paper/` | ACM `acmart` LaTeX source for the SEPA-Eval white paper |
| `PRD_SEPA_VLA_Eval.md` | Full product requirements doc (v0.2) |
| `TODOS.md` | Prioritized implementation checklist generated from CEO + Eng review |

## SEPA-Eval Package Structure

The core must stay importable without AlphaBrain, torch, or a simulator (`tests/test_demo.py` checks this). Import such dependencies inside functions and list pip-installable ones as extras in `pyproject.toml`.

```
src/sepa_eval/
  demo/           # toy 2D task behind `sepa-eval demo`
  evalfn/         # LIBERO eval_fn and policy adapters
  harness/        # runs LIBERO and RoboCasa365 through AI2's vla-evaluation-harness; only its *benchmark.py files import vla_eval
  replay/         # loads mutated scenes: LIBERO (init states) and RoboCasa365 (seed + object poses)
  hooks/          # BenchmarkAdapter protocol + LiberoHook, RobocasaHook
  memory/         # EvalMemory (SQLite + msgpack file store), schema.py
  mining/         # failure clustering, FailureStepDetector
  mutation/       # DirectedMoves (default moves of `run`), PosePerturbation, MaterialSwap, DistractorAdd, etc.
  critics/        # semantic critic (VLM), safety critic, robustness critic
  promotion/      # validation pipeline + promotion gates
  orchestrator/   # self-evolution loop
  exporter/       # hard-case export for continual learning
  registry/       # models.yaml-backed model registry
  reporting/      # report generation + heatmaps
  scenes.py       # how much two scenes differ (used to drop duplicates)
  configs/        # mutation.yaml, eval defaults
```

RoboCasa365 is the main benchmark (default of `--real-eval harness`); LIBERO stays supported. All RoboCasa365 code has only
run against `tests/fake_robocasa.py`, never in RoboCasa. Say so wherever results or features are described.

Current implementation status:
- Core memory, hooks, mining, mutation, promotion, reporting, exporter, and registry modules are implemented.
- The CLI entry point lives in `src/sepa_eval/__main__.py`.
- End-to-end real-simulator benchmark wiring is partially surfaced through hook helpers, but full simulator-backed evolution-loop verification is still pending.

Key invariants:
- All benchmarks implement `BenchmarkAdapter` (4 methods: `reset`, `step`, `get_task_id`, `get_scene_config`). New benchmarks = one new file implementing this protocol.
- A RoboCasa365 scene is a seed plus object poses. It loads only if the seed still builds the recorded kitchen, so scenes belong to one RoboCasa version and its assets.
- Trace writes use `.tmp`→rename pattern; `EvalMemory.fsck()` cleans orphans.
- SQLite must be opened with `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000`.
- Promotion gates run async via `ThreadPoolExecutor`; timeouts defer (don't fail) the candidate.
- Gates never call `eval_fn` themselves: they judge the shared `SceneTrials`. Anything that adds looks, scenes, or model pairs has to take its share of `TrialPlan.alpha`, or the 5% guarantee in the README breaks.
- The policy server's `/judge` endpoint is reused for semantic critic and LLM cluster summarization.

## AlphaBrain Architecture

AlphaBrain uses a **client-server WebSocket architecture** separating the simulation environment from model inference:

- **Policy server** (`AlphaBrain/deployment/model_server/server_policy.py`): loads a checkpoint, serves predictions over WebSocket
- **Benchmark clients** (`AlphaBrain/benchmarks/*/eval/`): run the simulation, call the server for actions
- **Framework adapters** (`AlphaBrain/AlphaBrain/model/framework/`): model-specific inference logic (QwenOFT, QwenPI, PaliGemmaOFT, NeuroVLA, ACT, CosmosPolicy, etc.)
- **`*2model_interface.py` files**: per-benchmark wrappers handling action space conversion and simulator quirks

Training entry point: `AlphaBrain/AlphaBrain/training/train_alphabrain.py` (launched via accelerate).

## Common Commands

**SEPA-Eval (from the repo root):**
```bash
pip install -e ".[dev]"
pytest
sepa-eval demo
```

The AlphaBrain commands below run from `AlphaBrain/`.

**Setup:**
```bash
cp .env.example .env   # fill in PRETRAINED_MODELS_DIR, LIBERO_DATA_ROOT, LIBERO_HOME, etc.
pip install -e .
pip install -e ".[dev]"  # adds black, ruff, pre-commit
```

**Fine-tune a VLA model:**
```bash
bash scripts/run_finetune.sh <mode>
# e.g.: bash scripts/run_finetune.sh qwen_oft
# Config in configs/finetune_config.yaml; modes override it at the bottom of that file
```

**Evaluate a checkpoint:**
```bash
bash scripts/run_eval.sh <mode> [config_file]
# e.g.: bash scripts/run_eval.sh libero_eval
# Automatically: starts policy server → runs benchmark client → shuts down server
# Results land in results/evaluation/<benchmark>/<checkpoint_slug>/
```

**Evaluate all LIBERO suites:**
```bash
# Set TASK_SUITE=libero_all in config or mode; run_eval.sh runs all 4 suites sequentially
bash scripts/run_eval.sh libero_eval
```

**Lint:**
```bash
ruff check .
black --check .
```

**Paper (from `paper/`):**
```bash
make          # pdflatex + bibtex (3-pass)
make clean    # remove aux files only
make realclean  # also removes PDF and .bbl
```

## Configuration System

`AlphaBrain/configs/finetune_config.yaml` is the single config entry point. It has a `modes:` block where each mode name maps to overrides for `framework`, `datasets`, `training`, and `eval`. The `scripts/parse_config.py` script resolves the selected mode and exports shell variables consumed by the training/eval scripts.

Priority (low → high): model defaults → dataset defaults → trainer defaults → mode overrides.

Environment variables in `.env` are referenced in YAML via `${oc.env:VAR}` and are sourced automatically by the shell scripts.

## Multi-Python Environment Note

Different benchmarks require different conda environments:
- `LIBERO_PYTHON`: Python with LIBERO simulation deps
- `ROBOCASA_TABLETOP_PYTHON`: Python with RoboCasa deps
- `SERVER_PYTHON` (default): the AlphaBrain Python with model deps

These are set in `.env` and automatically used by `run_eval.sh`.

## Linting Configuration

- Line length: 121 characters (black + ruff)
- Target: Python 3.10+
- Ruff rules: A, B, E, F, I, RUF, W (F722 ignored; `__init__.py` E402/F401 ignored)
