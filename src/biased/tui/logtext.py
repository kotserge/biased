"""Console log text as the explorer shows it."""

import re

from biased.core.clock import parse_iso
from biased.core.layout import layout
from biased.core.schema import Segment

ANSI_PATTERN = re.compile(r"\x1b(\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])")
# Bytes of a log file shown when it is first opened
LOG_TAIL_BYTES = 1_000_000


def as_terminal_shows(text: str) -> str:
    """``text`` as a terminal leaves it.

    ANSI control sequences are dropped and each line keeps only what follows its last carriage
    return, the way progress bars redraw.
    """
    lines = []
    for line in ANSI_PATTERN.sub("", text).split("\n"):
        parts = [part for part in line.split("\r") if part]
        lines.append(parts[-1] if parts else "")
    return "\n".join(lines)


def label_markers(text: str, segments: list[Segment]) -> str:
    """``text`` with each process-start marker labelled by the segment nearest in start time."""
    if not segments:
        return text
    starts = [parse_iso(segment["started"]) for segment in segments]
    lines = []
    for line in text.splitlines(keepends=True):
        match = layout().parse_marker(line.rstrip("\n"))
        if match is not None:
            started = parse_iso(match["started"])
            nearest = min(range(len(starts)), key=lambda n: abs(starts[n] - started))
            line = f"{line.rstrip(chr(10))} segment {nearest}\n"
        lines.append(line)
    return "".join(lines)
