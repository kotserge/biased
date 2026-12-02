"""The on-disk format: layout, constants and the rules every reader and writer applies.

A run directory is ``<root>/<id>/`` with the files named below; ``requirements.md`` and
``implementation.md`` describe them. Everything here is pure or reads and writes single files.
"""

import json
import math
import os
import re
import secrets
import socket
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

# __ Layout _______

# Bumped on any incompatible layout change
FORMAT = 1

RUN_JSON = "run.json"
STATUS_JSON = "status.json"
SUMMARY_JSON = "summary.json"
METRICS_JSONL = "metrics.jsonl"
FILES_JSONL = "files.jsonl"
FILES_DIR = "files"
STAGING_DIR = "files/.staging"
SYSTEM_DIR = "system"
LOGS_DIR = "logs"
SEGMENTS_DIR = "segments"
SEGMENT_JSON = "segment.json"
CONFIG_YAML = "config.yaml"
SOURCE_PATCH = "source.patch"
LOCK_DIR = "lock"

# Seconds between heartbeats; a reader calls a `running` run `dead` after HEARTBEAT_TIMEOUT
HEARTBEAT_INTERVAL = 5.0
HEARTBEAT_TIMEOUT = 6 * HEARTBEAT_INTERVAL

DEFAULT_ROOT_ENV = "BIASED_ROOT"
DEFAULT_ROOT = "runs"
RUN_ID_ENV = "BIASED_RUN_ID"

# The first line every process writes to its log; `started` is ISO 8601 UTC
LOG_MARKER = "--- biased start {started} pid {pid} ---\n"
LOG_MARKER_PATTERN = re.compile(r"^--- biased start (?P<started>\S+) pid (?P<pid>\d+) ---$")
LOG_NAME_PATTERN = re.compile(r"^(?P<host>.+)\.rank(?P<rank>\d+)\.log$")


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


def root_dir(root: str | os.PathLike[str] | None = None) -> Path:
    """``root``, else ``$BIASED_ROOT``, else ``./runs``."""
    if root is not None:
        return Path(root)
    return Path(os.environ.get(DEFAULT_ROOT_ENV, DEFAULT_ROOT))


def host_name() -> str:
    """The short host name, as used in ``system/<host>.jsonl`` and ``logs/<host>.rank<r>.log``."""
    return socket.gethostname().split(".")[0]


def log_name(host: str, rank: int) -> str:
    """The file name of rank ``rank``'s log on ``host``."""
    return f"{host}.rank{rank}.log"


def now_iso() -> str:
    """The current UTC time in ISO 8601 with milliseconds."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def parse_iso(text: str) -> float:
    """Seconds since the epoch of an ISO 8601 time written by :func:`now_iso`."""
    return datetime.fromisoformat(text).timestamp()


def age(created: str, now: float | None = None) -> str:
    """Time since ``created`` in its largest unit (``3h``)."""
    elapsed = max((time.time() if now is None else now) - parse_iso(created), 0.0)
    for unit, seconds in (("d", 86400), ("h", 3600), ("m", 60)):
        if elapsed >= seconds:
            return f"{int(elapsed // seconds)}{unit}"
    return f"{int(elapsed)}s"


# __ Ids _______


_last_id = 0


def new_id() -> str:
    """A UUIDv7 (RFC 9562): 48 bits of Unix milliseconds, then random bits.

    Ids sort by creation time to the millisecond; within a process they strictly increase.
    """
    global _last_id
    milliseconds = time.time_ns() // 1_000_000
    value = (milliseconds & (2**48 - 1)) << 80 | secrets.randbits(80)
    # Version 7 in bits 76..79, variant 0b10 in bits 62..63
    value = (value & ~(0xF << 76)) | (0x7 << 76)
    value = (value & ~(0x3 << 62)) | (0x2 << 62)
    # Within one millisecond, step the random bits past the last id (RFC 9562 method 2)
    value = max(value, _last_id + 1)
    _last_id = value
    return str(uuid.UUID(int=value))


# __ Values _______


def plain_value(value: Any) -> float | int | None:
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


def update_summary(
    summary: dict[str, dict[str, Any]], record: Mapping[str, Any], directions: Mapping[str, str]
) -> None:
    """Fold one ``metrics.jsonl`` object into ``summary`` in place.

    ``summary`` is ``{name: {"last", "last_step", "best", "best_step"}}``; ``best`` only for
    metrics in ``directions``. ``None`` values (non-finite) count as last but never as best.
    """
    step = record["step"]
    for name, value in record["values"].items():
        entry = summary.setdefault(name, {})
        entry["last"], entry["last_step"] = value, step
        if name not in directions or value is None:
            continue
        if "best" not in entry or best_of(Direction(directions[name]), entry["best"], value):
            entry["best"], entry["best_step"] = value, step


def summarize(
    records: Iterable[Mapping[str, Any]], directions: Mapping[str, str]
) -> dict[str, dict[str, Any]]:
    """The summary (see :func:`update_summary`) of ``records``, in order."""
    summary: dict[str, dict[str, Any]] = {}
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


def visible[T: Mapping[str, Any]](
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


def resolve_state(status: Mapping[str, Any], now: float | None = None) -> State:
    """The state of ``status.json``, ``dead`` for a ``running`` run with a stale heartbeat."""
    state = State(status["state"])
    now = time.time() if now is None else now
    if state is State.RUNNING and now - status["heartbeat"] > HEARTBEAT_TIMEOUT:
        return State.DEAD
    return state


# __ Files _______


def write_json(path: Path, value: Any) -> None:
    """Replace ``path`` atomically with ``value`` as indented JSON."""
    _replace(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_text(path: Path, text: str) -> None:
    """Replace ``path`` atomically with ``text``."""
    _replace(path, text)


def _replace(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{host_name()}.{os.getpid()}.tmp")
    with temporary.open("w") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def append_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Append ``records`` to ``path``, one object per line, in a single write."""
    if not records:
        return
    text = "".join(json.dumps(record, allow_nan=False) + "\n" for record in records)
    with path.open("a") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())


def read_json(path: Path) -> Any | None:
    """The JSON value of ``path``, or ``None`` when it does not exist (yet)."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


@dataclass
class Tail:
    """Incremental reader of a stream: each call returns only the bytes appended since the last.

    A trailing line without its newline is still being written and is left for the next call.

    Parameters
    ----------
    path : Path
        The stream; it may not exist yet.
    offset : int
        Bytes already consumed.
    """

    path: Path
    offset: int = 0

    def read_bytes(self) -> bytes:
        """The complete lines appended since the last call, as raw bytes."""
        try:
            with self.path.open("rb") as file:
                file.seek(self.offset)
                data = file.read()
        except FileNotFoundError:
            return b""
        end = data.rfind(b"\n") + 1
        self.offset += end
        return data[:end]

    def read_records(self) -> list[dict[str, Any]]:
        """The JSON objects appended since the last call."""
        return [json.loads(line) for line in self.read_bytes().splitlines() if line.strip()]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every complete JSON object of a stream; ``[]`` when it does not exist."""
    return Tail(path).read_records()


def read_segments(directory: Path) -> list[dict[str, Any]]:
    """The ``segment.json`` objects of the run directory ``directory``, by segment number.

    Stops at the first segment whose ``segment.json`` is not visible yet.
    """
    segments = []
    while segment := read_json(directory / SEGMENTS_DIR / str(len(segments)) / SEGMENT_JSON):
        segments.append(segment)
    return segments
