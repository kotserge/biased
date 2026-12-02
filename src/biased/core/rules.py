"""The rules of the format: states, directions, metric values, summaries and resume visibility."""

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from biased.core.schema import FileRecord, MetricRecord, RunMeta, Segment, Status, Summary, Value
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
