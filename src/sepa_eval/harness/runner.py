"""
runner.py — run policies on LIBERO or RoboCasa365 through vla-evaluation-harness, as an ``eval_fn`` for SEPA-Eval.

One model server per model has to be up (``vla-eval serve``); this module starts the simulator side.
"""

from __future__ import annotations

import logging
import subprocess
import uuid
from pathlib import Path
from typing import Any, Sequence

import yaml

from sepa_eval.harness.config import DEFAULT_SUITE, benchmark_entry, eval_config, is_robocasa, scene_entries
from sepa_eval.harness.results import HarnessEpisode, read_aggregate, record
from sepa_eval.replay import InvalidSceneError, ReplayError, unsupported_changes

logger = logging.getLogger(__name__)


class HarnessError(RuntimeError):
    """The harness did not run, or episodes crashed for a reason that says nothing about the model or the scene."""


def run_harness(
    benchmarks: list[dict],
    server_url: str,
    work_dir: str | Path,
    base_config: dict | None = None,
    shards: int = 1,
    docker: bool = True,
    command: Sequence[str] = ("vla-eval",),
) -> list[HarnessEpisode]:
    """Run *benchmarks* against the model at *server_url* and return every episode, crashed ones included.

    Config, logs, recording, and results stay in a new directory under *work_dir*.
    """
    run_id = str(uuid.uuid4())
    run_dir = Path(work_dir).resolve() / run_id
    run_dir.mkdir(parents=True)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(eval_config(benchmarks, base_config), sort_keys=False), encoding="utf-8")

    run = [*command, "run", "--config", str(config_path), "--server-url", server_url]
    run += ["--output-dir", str(run_dir), "--eval-id", run_id]
    if not docker:
        run.append("--no-docker")
    shard_args = [["--shard-id", str(i), "--num-shards", str(shards)] for i in range(shards)] if shards > 1 else [[]]
    logger.info("Running vla-eval with %d shard(s), logs in %s", len(shard_args), run_dir)
    _run_all({run_dir / f"shard-{i}.log": [*run, *args] for i, args in enumerate(shard_args)})

    # Containers may write as root, so the results go to a directory that is ours.
    results_dir = run_dir / "export"
    recording = run_dir / f"recording-{run_id}.sqlite"
    _run_all({run_dir / "export.log": [*command, "export", str(recording), "--output-dir", str(results_dir)]})

    paths = sorted(results_dir.glob("*_aggregate.json"))
    if len(paths) != len(benchmarks):
        raise HarnessError(f"Expected {len(benchmarks)} result file(s) in {results_dir}, found {len(paths)}")
    try:
        return [episode for path in paths for episode in read_aggregate(path)]
    except ValueError as exc:
        raise HarnessError(str(exc)) from exc


def _run_all(commands: dict[Path, list[str]]) -> None:
    """Run the commands side by side, each with its output in a log file."""
    running: dict[Path, subprocess.Popen] = {}
    try:
        for log, args in commands.items():
            with log.open("w", encoding="utf-8") as out:
                running[log] = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        failed = [log for log, process in running.items() if process.wait() != 0]
    except FileNotFoundError as exc:
        raise HarnessError(
            f"'{exc.filename}' was not found. Install vla-evaluation-harness: pip install 'sepa-eval[harness]' "
            "(Python 3.11 or newer)"
        ) from exc
    finally:
        for process in running.values():
            if process.poll() is None:
                process.terminate()
                process.wait()
    if failed:
        tail = "\n".join(failed[0].read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
        if "Cannot confirm in non-interactive mode" in tail:  # it asks before it downloads tens of GB
            tail += "\nDownload the image yourself first, with docker pull."
        raise HarnessError(f"{commands[failed[0]][0]} failed, see {failed[0]}. Its last lines:\n{tail}")


class HarnessEvalFn:
    """``eval_fn(candidate, model_id, n_trials) -> success rate``, measured by vla-evaluation-harness.

    Without a candidate it runs the original suite and, if given a *memory*, stores the episodes there for mining.

    Starting the simulator is slow, so runs are kept and reused: asking for 20 runs of a scene after 10 makes 10 more.
    Call :meth:`announce` with all scenes of a batch, and the first request runs them together.

    Parameters
    ----------
    servers:
        ``{model_id: "ws://host:port"}``.
    suite:
        LIBERO suite, or one of ``config.ROBOCASA_SUITES``, for calls without a candidate.
    **run_options:
        See :func:`run_harness`: work_dir, base_config, shards, docker, command.
    """

    def __init__(self, servers: dict[str, str], suite: str = DEFAULT_SUITE, memory=None, **run_options: Any) -> None:
        #: Runs made by another backend must not be added up with these (see sepa_eval.promotion.trials).
        self.settings = {"backend": "vla-evaluation-harness"}
        self._servers = servers
        self._suite = suite
        self._memory = memory
        self._run_options = run_options
        self._announced: list[Any] = []
        self._runs: dict[tuple[str, str], dict[int, bool]] = {}  # (scene, model) -> {start state: success}
        self._invalid: dict[str, str] = {}  # scene -> why it is unusable

    def announce(self, candidates: Sequence[Any]) -> None:
        """Name the scenes that will be asked for."""
        self._announced = [c for c in candidates if not unsupported_changes(c.scene_config)]

    def __call__(
        self, candidate: Any = None, model_id: str = "default", n_trials: int = 1, first_trial: int = 0, **_: Any
    ) -> float:
        if model_id not in self._servers:
            raise HarnessError(f"No model server is given for {model_id!r}; known: {', '.join(self._servers)}")
        if candidate is None:
            return self._run_suite(model_id, n_trials)
        if problems := unsupported_changes(candidate.scene_config):
            raise ReplayError(f"Cannot load the candidate's scene: {'; '.join(problems)}")

        scene_id, wanted, error = candidate.task_id, range(first_trial, first_trial + n_trials), None
        missing = [t for t in wanted if t not in self._runs.get((scene_id, model_id), {})]
        if missing and scene_id not in self._invalid:
            error = self._run_scenes(candidate, model_id, range(missing[0], wanted.stop))
        if scene_id in self._invalid:
            raise InvalidSceneError(self._invalid[scene_id])
        if error:
            raise HarnessError(error)
        return sum(self._runs[scene_id, model_id][t] for t in wanted) / n_trials

    def _run_suite(self, model_id: str, episodes: int) -> float:
        results = self._run([benchmark_entry(self._suite, episodes)], model_id)
        finished = [e for e in results if e.error is None]
        if len(finished) < len(results):
            crashed = next(e for e in results if e.error)
            logger.warning("%d of %d episodes crashed: %s", len(results) - len(finished), len(results), crashed.error)
        if not finished:
            raise HarnessError(f"All episodes crashed: {results[0].error if results else 'none ran'}")
        if self._memory is not None:
            record(self._memory, results, model_id)
        return sum(e.success for e in finished) / len(finished)

    def _run_scenes(self, candidate: Any, model_id: str, trials: range) -> str | None:
        """Run *trials* of the candidate, and of the announced scenes this model has not seen; return what went wrong."""
        batch = {candidate.task_id: candidate}
        for scene in self._announced:
            if is_robocasa(scene.benchmark) != is_robocasa(candidate.benchmark):
                continue  # needs another container
            if (scene.task_id, model_id) not in self._runs and scene.task_id not in self._invalid:
                batch.setdefault(scene.task_id, scene)
        entries = scene_entries(batch.values(), len(trials), trials.start)

        by_scene: dict[str, list[HarnessEpisode]] = {scene_id: [] for scene_id in batch}
        try:
            results = self._run(entries, model_id)
        except HarnessError as exc:
            if len(batch) == 1:
                raise
            logger.warning("Running %d scenes together failed, going on one by one: %s", len(batch), exc)
            self._announced = []
            return self._run_scenes(candidate, model_id, trials)
        for episode in results:
            by_scene[episode.scene_id].append(episode)
        problem = None
        for scene_id, episodes in by_scene.items():
            invalid = next((e.invalid_scene for e in episodes if e.invalid_scene), None)
            crashed = [e.error for e in episodes if e.error]
            if invalid:
                self._invalid[scene_id] = invalid
            elif crashed or len(episodes) != len(trials):
                if scene_id == candidate.task_id:
                    problem = f"{len(episodes) - len(crashed)} of {len(trials)} episodes finished"
                    problem += f"; {crashed[0]}" if crashed else ""
            else:
                self._runs.setdefault((scene_id, model_id), {}).update({e.episode: e.success for e in episodes})
                self._record_rate(batch[scene_id], model_id)
        return problem

    def _record_rate(self, candidate: Any, model_id: str) -> None:
        if self._memory is not None:
            runs = self._runs[candidate.task_id, model_id]
            self._memory.record_model_task_result(
                model_id=model_id,
                task_id=candidate.task_id,
                benchmark=candidate.benchmark,
                success_rate=sum(runs.values()) / len(runs),
                n_trials=len(runs),
            )

    def _run(self, entries: list[dict], model_id: str) -> list[HarnessEpisode]:
        return run_harness(entries, self._servers[model_id], **self._run_options)
