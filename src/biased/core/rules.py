"""The rules of the format: states, directions, values, summaries, resume visibility, retention."""

import math
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from biased.core.schema import (
    Annotations,
    At,
    FileRecord,
    MetricRecord,
    RunMeta,
    Segment,
    Status,
    Summary,
    Value,
)
from biased.core.settings import section


class State(StrEnum):
    """The state of a run; ``DEAD`` is only ever derived by readers."""

    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    DEAD = "dead"


class Direction(StrEnum):
    """Which end of a metric is best."""

    MIN = "min"
    MAX = "max"


# __ Values _______


def plain_value(value: Any) -> Value:
    """A metric value as a JSON scalar: ints stay ints, non-finite floats become ``None``.

    Parameters
    ----------
    value : Any
        A real number, or a scalar exposing ``item()`` (NumPy and torch scalars).

    Returns
    -------
    Value
        An ``int`` for ints and bools, a ``float`` for finite reals, else ``None``.
    """
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    number = float(value)
    return number if math.isfinite(number) else None


def best_of(direction: Direction, a: float, b: float) -> bool:
    """Whether ``b`` beats ``a`` under ``direction``.

    Parameters
    ----------
    direction : Direction
        Which end is best.
    a : float
        The best value so far.
    b : float
        The candidate.

    Returns
    -------
    bool
        ``False`` on a tie.

    Raises
    ------
    ValueError
        When ``direction`` is neither ``min`` nor ``max``.
    """
    match direction:
        case Direction.MIN:
            return b < a
        case Direction.MAX:
            return b > a
        case _:
            raise ValueError(f"unsupported direction: {direction}")


def update_summary(summary: Summary, record: MetricRecord, directions: Mapping[str, str]) -> None:
    """Fold one ``metrics.jsonl`` object into ``summary`` in place.

    ``summary`` is ``{name: {"last", "last_step", "best", "best_step"}}``; ``best`` only for
    metrics in ``directions``. ``None`` values (non-finite) count as last but never as best.

    Parameters
    ----------
    summary : Summary
        The summary of the records before ``record``.
    record : MetricRecord
        The next visible record, in stream order.
    directions : Mapping[str, str]
        Metric name to ``min`` or ``max``.
    """
    step = record["step"]
    for name, value in record["values"].items():
        entry = summary.setdefault(name, {"last": value, "last_step": step})
        entry["last"], entry["last_step"] = value, step
        if name not in directions or value is None:
            continue
        if "best" not in entry or best_of(Direction(directions[name]), entry["best"], value):
            entry["best"], entry["best_step"] = value, step


def summarize(records: Iterable[MetricRecord], directions: Mapping[str, str]) -> Summary:
    """The summary (see :func:`update_summary`) of ``records``, in order.

    Parameters
    ----------
    records : Iterable[MetricRecord]
        Visible records in stream order.
    directions : Mapping[str, str]
        Metric name to ``min`` or ``max``.

    Returns
    -------
    Summary
        Metric name to its last and best value; empty without records.
    """
    summary: Summary = {}
    for record in records:
        update_summary(summary, record, directions)
    return summary


# __ Resume visibility _______


def cutoffs(resumed_from: Sequence[int | None]) -> list[float]:
    """Per segment, the largest step of its records that stays visible.

    ``resumed_from[t]`` is segment ``t``'s resumed-from step (``None`` for segment 0). A record
    of segment ``s`` with step ``x`` is visible when ``x <= k_t`` for every later segment ``t``.

    Parameters
    ----------
    resumed_from : Sequence[int | None]
        Indexed by segment number; see :func:`resume_steps`.

    Returns
    -------
    list[float]
        Indexed by segment number; ``inf`` where no later segment resumed.
    """
    result = [math.inf] * len(resumed_from)
    bound = math.inf
    for segment in range(len(resumed_from) - 1, -1, -1):
        result[segment] = bound
        step = resumed_from[segment]
        if segment > 0 and step is not None:
            bound = min(bound, step)
    return result


def resume_steps(segments: Iterable[Segment]) -> list[int | None]:
    """Per segment, the step it resumed from (``None`` for segment 0).

    Parameters
    ----------
    segments : Iterable[Segment]
        ``segment.json`` objects by segment number.

    Returns
    -------
    list[int | None]
        Indexed by segment number.
    """
    return [segment["resumed_from"] for segment in segments]


def visible[T: MetricRecord | FileRecord](
    records: Iterable[T], resumed_from: Sequence[int | None]
) -> list[T]:
    """The records of ``metrics.jsonl`` or ``files.jsonl`` that no resume has superseded.

    Records of a segment beyond ``resumed_from`` (not yet known to the reader) are kept.

    Parameters
    ----------
    records : Iterable[T]
        Stream records, each with ``segment`` and ``step``.
    resumed_from : Sequence[int | None]
        Per known segment, its resumed-from step; see :func:`resume_steps`.

    Returns
    -------
    list[T]
        The kept records, in their order.
    """
    limits = cutoffs(resumed_from)
    return [
        record
        for record in records
        if record["segment"] >= len(limits) or record["step"] <= limits[record["segment"]]
    ]


# __ Retention _______


class FileKind(StrEnum):
    """The kinds of stored files, as ``kind`` in ``files.jsonl``."""

    CHECKPOINT = "checkpoint"
    ARTIFACT = "artifact"


class Keep(StrEnum):
    """Which stored files of a kind a newer store of that kind leaves."""

    LATEST = "latest"
    BEST = "best"
    ALL = "all"


def live(records: Sequence[FileRecord]) -> list[FileRecord]:
    """The stored files of ``files.jsonl`` that no later removal record names.

    Parameters
    ----------
    records : Sequence[FileRecord]
        ``files.jsonl`` objects in stream order, removal records included.

    Returns
    -------
    list[FileRecord]
        The stored files, in the order stored; no removal records.
    """
    stored: dict[str, FileRecord] = {}
    for record in records:
        if record.get("removed"):
            stored.pop(record["path"], None)
        else:
            stored[record["path"]] = record
    return list(stored.values())


def latest(records: Sequence[FileRecord]) -> FileRecord | None:
    """The file with the largest step, the later record on a tie.

    Parameters
    ----------
    records : Sequence[FileRecord]
        Stored files in stream order.

    Returns
    -------
    FileRecord | None
        ``None`` for no records.
    """
    return max(reversed(records), key=lambda record: record["step"]) if records else None


def best_files(
    records: Sequence[FileRecord], directions: Mapping[str, str]
) -> dict[str, FileRecord]:
    """Per monitored metric with a direction, the file stored at its best value.

    Parameters
    ----------
    records : Sequence[FileRecord]
        Stored files in stream order; those without ``monitor`` or with a ``None`` value are
        skipped.
    directions : Mapping[str, str]
        Metric name to ``min`` or ``max``.

    Returns
    -------
    dict[str, FileRecord]
        Metric name to its best file, the earlier on a tie.
    """
    best: dict[str, tuple[float, FileRecord]] = {}
    for record in records:
        monitor, value = record.get("monitor"), record.get("value")
        if monitor is None or value is None or monitor not in directions:
            continue
        current = best.get(monitor)
        if current is None or best_of(Direction(directions[monitor]), current[0], value):
            best[monitor] = (value, record)
    return {monitor: record for monitor, (_, record) in best.items()}


def retained(
    records: Sequence[FileRecord], keep: Collection[Keep], directions: Mapping[str, str]
) -> set[str]:
    """The paths of ``records`` that ``keep`` retains.

    Parameters
    ----------
    records : Sequence[FileRecord]
        The visible stored files of one kind, in stream order.
    keep : Collection[Keep]
        The policy; :attr:`Keep.ALL` retains every file.
    directions : Mapping[str, str]
        Metric name to ``min`` or ``max``; see :func:`best_files`.

    Returns
    -------
    set[str]
        Paths relative to the run directory, as in ``files.jsonl``.
    """
    if Keep.ALL in keep:
        return {record["path"] for record in records}
    kept: set[str] = set()
    if Keep.LATEST in keep and (last := latest(records)) is not None:
        kept.add(last["path"])
    if Keep.BEST in keep:
        kept |= {record["path"] for record in best_files(records, directions).values()}
    return kept


def select(records: Sequence[FileRecord], at: At, directions: Mapping[str, str]) -> FileRecord:
    """The file of ``records`` that ``at`` selects.

    Parameters
    ----------
    records : Sequence[FileRecord]
        Visible stored files of one kind, in stream order.
    at : At
        ``"latest"``: the largest step; ``"best"``: the best recorded value (see
        :func:`best_files`); a step: the file stored at it, the latest of several.
    directions : Mapping[str, str]
        Metric name to ``min`` or ``max``.

    Returns
    -------
    FileRecord
        The selected file.

    Raises
    ------
    LookupError
        When no file matches.
    ValueError
        When ``at`` is none of the above, or ``"best"`` finds values of several metrics.
    """
    steps = sorted({record["step"] for record in records})
    match at:
        case "latest":
            chosen = latest(records)
        case "best":
            best = best_files(records, directions)
            if len(best) > 1:
                raise ValueError(f"best is ambiguous: values of {sorted(best)} were recorded")
            chosen = next(iter(best.values()), None)
        case int() if not isinstance(at, bool):
            chosen = latest([record for record in records if record["step"] == at])
        case _:
            raise ValueError(f"unsupported at: {at!r}; use 'latest', 'best' or a step")
    if chosen is None:
        raise LookupError(f"none at {at!r} among the stored steps {steps}")
    return chosen


# __ State _______


@dataclass(frozen=True)
class StateSettings:
    """The ``[state]`` settings; see ``defaults.toml``."""

    heartbeat_misses: int


def heartbeat_timeout(status: Status) -> float:
    """Seconds without a heartbeat after which the ``running`` run of ``status.json`` is dead.

    Parameters
    ----------
    status : Status
        A ``status.json`` object.

    Returns
    -------
    float
        ``[state]`` ``heartbeat_misses`` times the writer's ``heartbeat_interval``.
    """
    return section("state", StateSettings).heartbeat_misses * status["heartbeat_interval"]


def resolve_state(status: Status, now: float | None = None) -> State:
    """The state of ``status.json``, ``dead`` for a ``running`` run with a stale heartbeat.

    Parameters
    ----------
    status : Status
        A ``status.json`` object.
    now : float | None
        Unix time in seconds to judge the heartbeat at; ``None`` means the current time.

    Returns
    -------
    State
        The stored state, or ``dead`` past :func:`heartbeat_timeout`.
    """
    state = State(status["state"])
    now = time.time() if now is None else now
    if state is State.RUNNING and now - status["heartbeat"] > heartbeat_timeout(status):
        return State.DEAD
    return state


def run_state(status: Status | None, now: float | None = None) -> State:
    """:func:`resolve_state` of ``status``; ``running`` before ``status.json`` is first written.

    Parameters
    ----------
    status : Status | None
        A ``status.json`` object; ``None`` before it exists.
    now : float | None
        Unix time in seconds to judge the heartbeat at; ``None`` means the current time.

    Returns
    -------
    State
        As for :func:`resolve_state`.
    """
    return resolve_state(status, now) if status else State.RUNNING


# __ Lineage _______


def names_parent(meta: RunMeta, run_id: str) -> bool:
    """Whether the run of ``meta`` names ``run_id`` as a parent.

    Parameters
    ----------
    meta : RunMeta
        A ``run.json`` object.
    run_id : str
        The candidate parent.

    Returns
    -------
    bool
        ``True`` when any parent has that id.
    """
    return any(parent["id"] == run_id for parent in meta["parents"])


# __ Annotations _______


def current_tags(meta: RunMeta, annotations: Annotations | None) -> list[str]:
    """The run's tags: those of ``annotations.json`` once written, else those of ``run.json``.

    Parameters
    ----------
    meta : RunMeta
        A ``run.json`` object.
    annotations : Annotations | None
        Its ``annotations.json`` object; ``None`` before one is written.

    Returns
    -------
    list[str]
        In the order added.
    """
    return annotations["tags"] if annotations is not None else meta["tags"]


def edited(
    meta: RunMeta,
    annotations: Annotations | None,
    *,
    add: Sequence[str],
    remove: Sequence[str],
    note: str | None,
) -> Annotations:
    """The annotations after an edit: ``add`` appended, ``remove`` dropped, ``note`` set.

    Parameters
    ----------
    meta : RunMeta
        A ``run.json`` object.
    annotations : Annotations | None
        The current ``annotations.json`` object; ``None`` before one is written.
    add : Sequence[str]
        Tags to append, unless present; a tag also in ``remove`` is dropped.
    remove : Sequence[str]
        Tags to drop.
    note : str | None
        The new note; ``None`` keeps the current one, empty clears it.

    Returns
    -------
    Annotations
        A new object; the inputs are unchanged.
    """
    tags = list(dict.fromkeys([*current_tags(meta, annotations), *add]))
    current_note = annotations["note"] if annotations is not None else ""
    return {
        "tags": [tag for tag in tags if tag not in remove],
        "note": current_note if note is None else note,
    }
