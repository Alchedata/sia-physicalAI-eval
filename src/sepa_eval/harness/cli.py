"""cli.py — the ``sepa-eval`` options and commands that involve vla-evaluation-harness."""

from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace
from typing import Any, Callable

from sepa_eval.harness.config import DEFAULT_SUITE, ROBOCASA, ROBOCASA_SUITES, START_STATES, is_robocasa, scenes_config
from sepa_eval.harness.results import read_aggregate, record
from sepa_eval.harness.runner import HarnessEvalFn
from sepa_eval.replay import unsupported_changes


def add_run_options(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("options for --real-eval harness")
    group.add_argument(
        "--suite",
        default=DEFAULT_SUITE,
        help=f"Tasks to start from: {', '.join(ROBOCASA_SUITES)}, or a LIBERO suite such as libero_spatial "
        f"(default: {DEFAULT_SUITE}).",
    )
    group.add_argument(
        "--harness-config",
        metavar="PATH",
        help="YAML with settings for vla-eval, e.g. 'docker' or 'render'; its benchmarks are replaced.",
    )
    group.add_argument(
        "--harness-shards", type=int, default=1, metavar="N", help="Simulators to run side by side (default: 1)."
    )
    group.add_argument(
        "--harness-no-docker", action="store_true", help="Run the simulator in vla-eval's own Python environment."
    )


def build_eval_fn(args: argparse.Namespace, memory: Any, work_dir: str) -> tuple[HarnessEvalFn, list[str]]:
    """``(eval_fn, model_ids)`` for ``--real-eval harness``."""
    servers = dict(entry.strip().split("=", 1) for entry in (args.models or "").split(",") if "=" in entry)
    if not servers or len(servers) != len((args.models or "").split(",")):
        raise SystemExit("--real-eval harness needs --models <id>=<model server url>[,...], one server per model")
    eval_fn = HarnessEvalFn(
        servers,
        suite=args.suite,
        memory=memory,
        work_dir=work_dir,
        base_config=_load_yaml(args.harness_config) if args.harness_config else None,
        shards=args.harness_shards,
        docker=not args.harness_no_docker,
    )
    return eval_fn, list(servers)


def add_commands(sub: Any, open_memory: Callable[[argparse.Namespace], Any]) -> None:
    p = sub.add_parser("export-scenes", help="Write scenes as a benchmark for AI2's vla-evaluation-harness.")
    p.add_argument("--output", required=True, metavar="YAML", help="Eval config to write, for `vla-eval run --config`.")
    p.add_argument("--status", default="promoted", help="Which scenes, by promotion status (default: promoted).")
    p.add_argument(
        "--episodes", type=int, default=START_STATES, metavar="N", help=f"Runs per scene (default: {START_STATES})."
    )
    p.add_argument("--benchmark", choices=["libero", ROBOCASA], help="Only its scenes; needed if there are both.")
    p.add_argument("--harness-config", metavar="PATH", help="YAML with settings for vla-eval to copy over.")
    p.set_defaults(func=lambda args: cmd_export_scenes(args, open_memory(args)))

    p = sub.add_parser("import-harness", help="Store the results of a vla-evaluation-harness run.")
    p.add_argument("results", nargs="+", metavar="AGGREGATE_JSON", help="*_aggregate.json written by vla-eval.")
    p.add_argument("--model", required=True, metavar="MODEL_ID", help="The model that ran.")
    p.set_defaults(func=lambda args: cmd_import(args, open_memory(args)))


def cmd_export_scenes(args: argparse.Namespace, memory: Any) -> int:
    import yaml

    rows = memory.query(
        "SELECT task_id, benchmark, instruction, scene_config FROM tasks WHERE promotion_status = ? "
        "ORDER BY created_at, task_id",
        (args.status,),
    )
    memory.close()
    scenes = []
    for row in rows:
        scene = SimpleNamespace(**{**dict(row), "scene_config": json.loads(row["scene_config"] or "{}")})
        if args.benchmark and is_robocasa(scene.benchmark) != (args.benchmark == ROBOCASA):
            continue
        if problems := unsupported_changes(scene.scene_config):
            print(f"Left out {scene.task_id}: {'; '.join(problems)}", file=sys.stderr)
        else:
            scenes.append(scene)
    if not scenes:
        print(f"ERROR: no scenes with status '{args.status}' to export.", file=sys.stderr)
        return 1
    base = _load_yaml(args.harness_config) if args.harness_config else None
    try:
        config = scenes_config(scenes, args.episodes, base)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if len({is_robocasa(s.benchmark) for s in scenes}) > 1:
            print(f"Choose one: --benchmark libero or --benchmark {ROBOCASA}", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False)
    print(f"Wrote {len(scenes)} scene(s), {args.episodes} runs each, to {args.output}")
    print(f"Run it:   vla-eval run --config {args.output} --server-url ws://<model server>")
    print("Read it:  sepa-eval import-harness <results>/*_aggregate.json --model <id>")
    return 0


def cmd_import(args: argparse.Namespace, memory: Any) -> int:
    try:
        for path in args.results:
            try:
                episodes = read_aggregate(path)
            except (OSError, ValueError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
            counts = record(memory, episodes, args.model)
            successes, runs = (sum(c) for c in zip(*counts.values(), strict=True)) if counts else (0, 0)
            print(f"{path}: {successes} of {runs} runs succeeded, over {len(counts)} task(s)")
            if left_out := len(episodes) - runs:
                print(f"  {left_out} crashed or unusable episode(s) left out")
    finally:
        memory.close()
    return 0


def _load_yaml(path: str) -> dict:
    import yaml

    try:
        with open(path, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise SystemExit(f"Could not read {path}: {exc}") from exc
