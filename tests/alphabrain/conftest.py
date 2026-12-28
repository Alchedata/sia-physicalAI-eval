"""These tests cover the contract with AlphaBrain's policy server, so they need the AlphaBrain/ tree in this repo."""

import sys
from pathlib import Path

ALPHABRAIN = Path(__file__).resolve().parents[2] / "AlphaBrain"

if (ALPHABRAIN / "deployment").is_dir():
    sys.path.insert(0, str(ALPHABRAIN))
else:  # e.g. running from an sdist
    collect_ignore_glob = ["test_*.py"]
