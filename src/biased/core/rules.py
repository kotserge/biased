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

    ``value`` must be a real number or expose ``item()`` (NumPy and torch scalars).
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
    """Whether ``b`` beats ``a`` under ``direction``."""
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
    """The summary (see :func:`update_summary`) of ``records``, in order."""
    summary: Summary = {}
    for record in records:
        update_summary(summary, record, directions)
    return summary


# __ Resume visibility _______


def cutoffs(resumed_from: Sequence[int | None]) -> list[float]:
    """Per segment, the largest step of its records that stays visible.

    ``resumed_from[t]`` is segment ``t``'s resumed-from step (``None`` for segment 0). A record
    of segment ``s`` with step ``x`` is visible when ``x <= k_t`` for every later segment ``t``.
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
    """Per segment, the step it resumed from (``None`` for segment 0)."""
    return [segment["resumed_from"] for segment in segments]


def visible[T: MetricRecord | FileRecord](
    records: Iterable[T], resumed_from: Sequence[int | None]
) -> list[T]:
    """The records of ``metrics.jsonl`` or ``files.jsonl`` that no resume has superseded.

    Records of a segment beyond ``resumed_from`` (not yet known to the reader) are kept.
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
    """Seconds without a heartbeat after which the ``running`` run of ``status.json`` is dead."""
    return section("state", StateSettings).heartbeat_misses * status["heartbeat_interval"]


def resolve_state(status: Status, now: float | None = None) -> State:
    """The state of ``status.json``, ``dead`` for a ``running`` run with a stale heartbeat."""
    state = State(status["state"])
    now = time.time() if now is None else now
    if state is State.RUNNING and now - status["heartbeat"] > heartbeat_timeout(status):
        return State.DEAD
    return state


def run_state(status: Status | None, now: float | None = None) -> State:
    """:func:`resolve_state` of ``status``; ``running`` before ``status.json`` is first written."""
    return resolve_state(status, now) if status else State.RUNNING


# __ Lineage _______


def names_parent(meta: RunMeta, run_id: str) -> bool:
    """Whether the run of ``meta`` names ``run_id`` as a parent."""
    return any(parent["id"] == run_id for parent in meta["parents"])
