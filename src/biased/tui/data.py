"""What the TUI reads: the run index and one run's streams, read incrementally and never written."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from biased.core.clock import parse_iso
from biased.core.io import Tail, read_json, read_segments
from biased.core.layout import (
    FILES_JSONL,
    LOG_MARKER_PATTERN,
    METRICS_JSONL,
    RUN_JSON,
    SEGMENT_JSON,
    SEGMENTS_DIR,
    STATUS_JSON,
    SYSTEM_DIR,
)
from biased.core.rules import State, resolve_state, visible

TERMINAL = (State.FINISHED, State.FAILED, State.INTERRUPTED)
STEP, TIME = "step", "time"
ANSI_PATTERN = re.compile(r"\x1b(\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])")
# Bytes of a log file shown when it is first opened
LOG_TAIL_BYTES = 1_000_000


@dataclass
class Entry:
    """One run of the run panel: ``run.json`` and ``status.json``."""

    dir: Path
    meta: dict[str, Any]
    status: dict[str, Any]

    @property
    def id(self) -> str:
        """The run id."""
        return self.meta["id"]

    def state(self, now: float | None = None) -> State:
        """The run state, ``dead`` on a stale heartbeat."""
        return resolve_state(self.status, now) if self.status else State.RUNNING

    def matches(self, text: str) -> bool:
        """Whether ``text`` occurs, case ignored, in the id, kind, group or a tag."""
        meta = self.meta
        haystack = " ".join([meta["id"], meta["kind"], meta["group"], *meta["tags"]])
        return text.lower() in haystack.lower()


class Index:
    """The runs under ``root``; :meth:`refresh` adds new runs and re-reads unfinished statuses.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.entries: dict[str, Entry] = {}
        self._positions: dict[str, int] = {}

    def refresh(self) -> bool:
        """Read new runs and the status of every run not finished; whether anything changed."""
        changed = False
        try:
            names = sorted(entry.name for entry in os.scandir(self.root) if entry.is_dir())
        except FileNotFoundError:
            names = []
        for name in names:
            if name in self.entries:
                continue
            directory = self.root / name
            meta = read_json(directory / RUN_JSON)
            if meta is None:
                continue
            status = read_json(directory / STATUS_JSON) or {}
            self.entries[name] = Entry(directory, meta, status)
            changed = True
        for entry in self.entries.values():
            if entry.status and State(entry.status["state"]) in TERMINAL:
                continue
            status = read_json(entry.dir / STATUS_JSON) or {}
            changed |= status != entry.status
            entry.status = status
        return changed

    def position(self, run_id: str) -> int:
        """The place of ``run_id`` in the order the index first read the runs; it never changes."""
        if run_id not in self._positions:
            self._positions = {name: n for n, name in enumerate(self.entries)}
        return self._positions[run_id]

    def children(self, run_id: str) -> list[str]:
        """The ids of the runs naming ``run_id`` as a parent."""
        return [
            entry.id
            for entry in self.entries.values()
            if any(parent["id"] == run_id for parent in entry.meta["parents"])
        ]


@dataclass
class Streams:
    """One run's segments, metrics, files and system samples, read from the last offsets.

    Parameters
    ----------
    dir : Path
        The run directory.
    """

    dir: Path
    segments: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    files: list[dict[str, Any]] = field(default_factory=list)
    system: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    _tails: dict[str, Tail] = field(default_factory=dict)
    _visible: list[dict[str, Any]] | None = None

    def _tail(self, relative: str) -> Tail:
        if relative not in self._tails:
            self._tails[relative] = Tail(self.dir / relative)
        return self._tails[relative]

    def refresh(self) -> bool:
        """Read what was appended since the last call; whether anything changed.

        A new segment re-applies the resume rule to everything read so far.
        """
        changed = False
        next_segment = self.dir / SEGMENTS_DIR / str(len(self.segments)) / SEGMENT_JSON
        if next_segment.exists():
            self.segments = read_segments(self.dir)
            changed = True

        records = self._tail(METRICS_JSONL).read_records()
        self.records += records
        files = self._tail(FILES_JSONL).read_records()
        self.files += files
        changed |= bool(records or files)

        for path in sorted((self.dir / SYSTEM_DIR).glob("*.jsonl")):
            samples = self._tail(f"{SYSTEM_DIR}/{path.name}").read_records()
            self.system.setdefault(path.stem, []).extend(samples)
            changed |= bool(samples)

        if changed:
            self._visible = None
        return changed

    @property
    def resumed_from(self) -> list[int | None]:
        """Per known segment, its resumed-from step."""
        return [segment["resumed_from"] for segment in self.segments]

    def visible(self) -> list[dict[str, Any]]:
        """The visible metric records."""
        if self._visible is None:
            self._visible = visible(self.records, self.resumed_from)
        return self._visible

    def visible_files(self) -> list[dict[str, Any]]:
        """The visible file records."""
        return visible(self.files, self.resumed_from)

    def metric_names(self) -> list[str]:
        """Every metric name, in order of first appearance."""
        return list(dict.fromkeys(name for r in self.visible() for name in r["values"]))

    def axes(self) -> list[str]:
        """``step``, ``time`` and every metric that never decreases (``epoch``, ``samples``)."""
        last: dict[str, float] = {}
        decreasing: set[str] = set()
        for record in self.visible():
            for name, value in record["values"].items():
                if value is None or (name in last and value < last[name]):
                    decreasing.add(name)
                elif value is not None:
                    last[name] = value
        return [STEP, TIME, *(name for name in last if name not in decreasing)]

    def series(self, name: str, x: str, start: float) -> tuple[list[float], list[float]]:
        """The visible values of ``name`` against ``x``; ``time`` is minutes since ``start``."""
        xs: list[float] = []
        ys: list[float] = []
        for record in self.visible():
            values = record["values"]
            y = values.get(name)
            if y is None:
                continue
            match x:
                case "step":
                    position = record["step"]
                case "time":
                    position = (record["time"] - start) / 60
                case _:
                    position = values.get(x)
            if position is None:
                continue
            xs.append(position)
            ys.append(y)
        return xs, ys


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


def label_markers(text: str, segments: list[dict[str, Any]]) -> str:
    """``text`` with each process-start marker labelled by the segment nearest in start time."""
    if not segments:
        return text
    starts = [parse_iso(segment["started"]) for segment in segments]
    lines = []
    for line in text.splitlines(keepends=True):
        match = LOG_MARKER_PATTERN.match(line.rstrip("\n"))
        if match is not None:
            started = parse_iso(match["started"])
            nearest = min(range(len(starts)), key=lambda n: abs(starts[n] - started))
            line = f"{line.rstrip(chr(10))} segment {nearest}\n"
        lines.append(line)
    return "".join(lines)
