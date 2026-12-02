"""Atomic writes, appends and incremental reads of the files of a run directory."""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biased.core.ids import host_name
from biased.core.layout import SEGMENT_JSON, SEGMENTS_DIR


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
