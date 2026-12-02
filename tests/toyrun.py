"""Start the toy script of ``toy.py`` and follow its output."""

import subprocess
import sys
from pathlib import Path

TOY = Path(__file__).with_name("toy.py")
# Seconds to wait for a toy run to reach a state
WAIT = 20.0


def start_toy(root: Path, run_id: str, steps: int, mode: str, *extra: str) -> subprocess.Popen[str]:
    """Start ``toy.py`` with its arguments; its output is piped to ``stdout``."""
    return subprocess.Popen(
        [sys.executable, str(TOY), str(root), run_id, str(steps), mode, *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def wait_for_line(process: subprocess.Popen[str], text: str) -> None:
    """Read the output of ``process`` until a line holds ``text``."""
    assert process.stdout is not None
    for line in process.stdout:
        if text in line:
            return
    raise AssertionError(f"process ended without printing {text!r}")
