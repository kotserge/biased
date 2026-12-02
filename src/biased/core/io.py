"""Atomic writes, appends and incremental reads of the files of a run directory."""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biased.core.ids import host_name
from biased.core.layout import RunLayout
from biased.core.schema import Segment


def write_json(path: Path, value: Any) -> None:
    """Replace ``path`` atomically with ``value`` as indented JSON.

    Parameters
    ----------
    path : Path
        The file; its directory must exist.
    value : Any
        A JSON-serialisable value; it must hold no NaN or infinity.
    """
    _replace(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_text(path: Path, text: str) -> None:
    """Replace ``path`` atomically with ``text``.

    Parameters
    ----------
    path : Path
        The file; its directory must exist.
    text : str
        The whole new content.
    """
    _replace(path, text)


def _replace(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{host_name()}.{os.getpid()}.tmp")
    with temporary.open("w") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def append_jsonl(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    """Append ``records`` to ``path``, one object per line, in a single write.

    Parameters
    ----------
    path : Path
        The stream; created when missing, its directory must exist.
    records : Sequence[Mapping[str, object]]
        JSON objects holding no NaN or infinity; none writes nothing.
    """
    if not records:
        return
    text = "".join(json.dumps(record, allow_nan=False) + "\n" for record in records)
    with path.open("a") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())


def read_json(path: Path) -> Any | None:
    """The JSON value of ``path``, or ``None`` when it does not exist (yet).

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    Any | None
        The parsed value; see :mod:`biased.core.schema` for the files of a run.
    """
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
        """The complete lines appended since the last call, as raw bytes.

        Returns
        -------
        bytes
            Ends in a newline; empty when no complete line was appended or the stream is missing.
        """
        try:
            with self.path.open("rb") as file:
                file.seek(self.offset)
                data = file.read()
        except FileNotFoundError:
            return b""
        end = data.rfind(b"\n") + 1
        self.offset += end
        return data[:end]

    def read_records(self) -> list[Any]:
        """The JSON objects appended since the last call; see :mod:`biased.core.schema`.

        Returns
        -------
        list[Any]
            One object per complete line, in order; blank lines are skipped.
        """
        return [json.loads(line) for line in self.read_bytes().splitlines() if line.strip()]


def read_jsonl(path: Path) -> list[Any]:
    """Every complete JSON object of a stream; ``[]`` when it does not exist.

    Parameters
    ----------
    path : Path
        The stream.

    Returns
    -------
    list[Any]
        One object per complete line, in order.
    """
    return Tail(path).read_records()


def read_segments(run: RunLayout) -> list[Segment]:
    """The ``segment.json`` objects of ``run``, by segment number.

    Stops at the first segment whose ``segment.json`` is not visible yet.

    Parameters
    ----------
    run : RunLayout
        The run directory.

    Returns
    -------
    list[Segment]
        Segment ``n`` at index ``n``.
    """
    segments: list[Segment] = []
    while segment := read_json(run.segment(len(segments))):
        segments.append(segment)
    return segments
