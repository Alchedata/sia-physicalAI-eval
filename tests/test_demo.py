"""The toy demo must run the real loop end to end, and the core package must stand alone."""

from __future__ import annotations

import subprocess
import sys

from sepa_eval.__main__ import main
from sepa_eval.demo import ToyReachEnv, run_demo
from sepa_eval.hooks import BenchmarkAdapter


def _outcome(result) -> tuple:
    return result.base_success, result.failure_types, [(c["mutation"], c["status"]) for c in result.candidates]


def test_demo_closes_the_loop(tmp_path):
    result = run_demo(tmp_path / "a", seed=0)

    assert result.cycle.error is None
    assert result.cycle.steps_completed == ["evaluate", "diagnose", "generate", "validate_promote", "monitor", "report"]
    assert result.base_success["reactive"] > result.base_success["memorized"]
    assert set(result.failure_types) == {"grasp"}
    # The gates have to tell scenes apart, not wave everything through.
    statuses = [c["status"] for c in result.candidates]
    assert "promoted" in statuses and "undecided" in statuses
    archived = [c for c in result.candidates if c["status"] == "archived"]
    assert len(archived) == result.cycle.candidates_duplicate > 0
    assert not any(c["runs"] for c in archived)  # a duplicate costs nothing
    assert result.report_path.is_file()


def test_demo_is_deterministic_per_seed(tmp_path):
    first = _outcome(run_demo(tmp_path / "a", seed=3))
    assert first == _outcome(run_demo(tmp_path / "b", seed=3))


def test_toy_env_satisfies_the_adapter_protocol():
    assert isinstance(ToyReachEnv({"cup_pos": [0.3, 0.25]}), BenchmarkAdapter)


def test_cli_demo_refuses_to_reuse_a_memory_dir(tmp_path, capsys):
    args = ["--memory-dir", str(tmp_path / "m"), "demo"]
    assert main(args) == 0
    assert "promoted" in capsys.readouterr().out
    assert main(args) == 1


def test_relative_and_moved_memory_dir(tmp_path, monkeypatch, capsys):
    """The CLI default is a relative directory; mining and export must still find the trace files."""
    monkeypatch.chdir(tmp_path)
    result = run_demo("rel", seed=0)
    assert result.cycle.candidates_promoted > 0

    (tmp_path / "rel").rename(tmp_path / "moved")
    assert main(["--memory-dir", "moved", "export-hard-cases", "--output", "out", "--format", "jsonl"]) == 0
    exported = (tmp_path / "out" / "hard_cases.jsonl").read_text().splitlines()
    assert len(exported) == sum(result.failure_types.values())


def test_core_imports_no_simulator_or_model_code():
    code = (
        "import importlib, pkgutil, sys, sepa_eval\n"
        "for m in pkgutil.walk_packages(sepa_eval.__path__, 'sepa_eval.'):\n"
        "    if not m.name.endswith(('__main__', 'harness.benchmark')): importlib.import_module(m.name)\n"
        "heavy = {'vla_eval', 'AlphaBrain', 'deployment', 'torch', 'libero', 'robocasa', 'openai', 'pyarrow'} & set(sys.modules)\n"
        "sys.exit(f'imported: {heavy}' if heavy else 0)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
