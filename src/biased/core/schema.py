"""The records of a run directory, as written to its JSON files and streams.

Writers build these; readers get them from ``json.loads`` unchecked, so the types document the
format rather than validate it.
"""

from dataclasses import dataclass
from typing import NotRequired, TypedDict

type Value = float | int | None


@dataclass(frozen=True)
class Parent:
    """A run this run builds on, and the file loaded from it (relative to its run directory)."""

    id: str
    file: str | None = None


class ParentRecord(TypedDict):
    """A :class:`Parent` in ``run.json``."""

    id: str
    file: str | None


class RunMeta(TypedDict):
    """``run.json``: written once when the run is created."""

    format: int
    id: str
    kind: str
    created: str
    parents: list[ParentRecord]
    group: str
    tags: list[str]
    # Metric name to "min" or "max"
    directions: dict[str, str]


class Status(TypedDict):
    """``status.json``: replaced at every heartbeat and at the end of each segment."""

    state: str
    segment: int
    host: str
    pid: int
    started: str
    ended: str | None
    reason: str | None
    traceback: str | None
    # Seconds since the epoch
    heartbeat: float
    heartbeat_interval: float


class Git(TypedDict):
    """The work tree a segment ran from; ``branch`` is empty when detached."""

    sha: str
    branch: str


class Process(TypedDict):
    """The process of a segment."""

    argv: list[str]
    host: str
    pid: int
    cwd: str
    python: str
    job_id: str
    devices: dict[str, str]


class Segment(TypedDict):
    """``segments/<n>/segment.json``: one process lifetime of the run."""

    segment: int
    resumed_from: int | None
    started: str
    process: Process
    git: Git | None
    packages: dict[str, str]


class MetricRecord(TypedDict):
    """One line of ``metrics.jsonl``."""

    segment: int
    step: int
    time: float
    values: dict[str, Value]


class FileRecord(TypedDict):
    """One line of ``files.jsonl``; ``path`` is relative to the run directory."""

    segment: int
    step: int
    time: float
    kind: str
    path: str


class SystemSample(TypedDict):
    """One line of ``system/<host>.jsonl``."""

    time: float
    values: dict[str, float]


class SummaryEntry(TypedDict):
    """One metric of ``summary.json``; ``best`` only for metrics with a direction."""

    last: Value
    last_step: int
    best: NotRequired[float | int]
    best_step: NotRequired[int]


type Summary = dict[str, SummaryEntry]
