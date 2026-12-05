"""The records of a run directory, as written to its JSON files and streams.

Writers build these; readers get them from ``json.loads`` unchecked, so the types document the
format rather than validate it.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, TypedDict

type Value = float | int | None
# Which stored checkpoint: the latest, the best by its recorded value, or the one at a step
type At = int | Literal["latest", "best"]


@dataclass(frozen=True)
class Parent:
    """A run a new run builds on, and which of its checkpoints it hands on."""

    # The run id or a unique part of it
    id: str
    at: At = "latest"


@dataclass(frozen=True)
class Provenance:
    """What a provider records about a segment.

    Attributes
    ----------
    values : Mapping[str, Any]
        JSON-safe values, written into ``segment.json``.
    files : Mapping[str, bytes]
        File contents by relative path, written under ``segments/<n>/<provider name>/``; a path
        must not be absolute or contain ``..``.
    """

    values: Mapping[str, Any]
    files: Mapping[str, bytes] = field(default_factory=dict[str, bytes])


class ParentRecord(TypedDict):
    """A parent in ``run.json``: its id and the checkpoint it handed on."""

    id: str
    # Relative to the parent's run directory, as in its files.jsonl
    file: str


class RunMeta(TypedDict):
    """``run.json``: written once when the run is created."""

    format: int
    id: str
    kind: str
    created: str
    parents: list[ParentRecord]
    tags: list[str]
    # Metric name to "min" or "max"
    directions: dict[str, str]


class Annotations(TypedDict):
    """``annotations.json``: replaced whole by each edit; its tags replace those of ``run.json``."""

    tags: list[str]
    note: str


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


class Segment(TypedDict):
    """``segments/<n>/segment.json``: one process lifetime of the run."""

    segment: int
    resumed_from: int | None
    started: str
    # Provider name to its values, or to {"error": "<type>: <message>"}; see biased.collect.api
    provenance: dict[str, dict[str, Any]]


class MetricRecord(TypedDict):
    """One line of ``metrics.jsonl``."""

    segment: int
    step: int
    time: float
    values: dict[str, Value]


class FileRecord(TypedDict):
    """One line of ``files.jsonl``; ``path`` is relative to the run directory.

    A stored file, or with ``removed`` the removal of the file stored at ``path``.
    """

    segment: int
    step: int
    time: float
    kind: str
    path: str
    # The metric the file was stored for, and that metric's last value when stored
    monitor: NotRequired[str]
    value: NotRequired[Value]
    removed: NotRequired[bool]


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
