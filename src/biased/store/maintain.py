"""Disk usage of run directories, and the files a cleanup may delete."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from biased.core.io import append_jsonl, read_jsonl
from biased.core.layout import RunLayout
from biased.core.rules import FileKind, State, live
from biased.core.schema import FileRecord
from biased.store.reader import read_run
from biased.store.writer import delete_stored, handed_on

# The parts of a run directory that usage() counts apart, after the stored file kinds
LOGS, OTHER = "logs", "other"
# Stored items sit at files/<kind>/<segment>/<step>/<name>
STORED_DEPTH = 4


def size_of(path: Path) -> int:
    """The bytes of the file ``path``, or of every file under the directory ``path``.

    Parameters
    ----------
    path : Path
        A file or directory; links are counted, not followed.

    Returns
    -------
    int
        0 when it does not exist.
    """
    if path.is_symlink() or path.is_file():
        return path.lstat().st_size
    if not path.is_dir():
        return 0
    return sum(
        (Path(top) / name).lstat().st_size for top, _, names in os.walk(path) for name in names
    )


def usage(directory: Path) -> dict[str, int]:
    """Bytes of the run in ``directory`` per part: each stored file kind, logs and the rest.

    Parameters
    ----------
    directory : Path
        A run directory.

    Returns
    -------
    dict[str, int]
        Keys :class:`~biased.core.rules.FileKind` values, :data:`LOGS` and :data:`OTHER`, in
        that order; staged files count as other.
    """
    run = RunLayout(directory)
    names = run.names
    parts = dict.fromkeys([*FileKind, LOGS, OTHER], 0)
    for top, _, files in os.walk(directory):
        for name in files:
            path = Path(top) / name
            first, *rest = path.relative_to(directory).parts
            if first == names.files_dir and rest and rest[0] in parts:
                part = rest[0]
            elif first == names.logs_dir:
                part = LOGS
            else:
                part = OTHER
            parts[part] += path.lstat().st_size
    return parts


class Reason(StrEnum):
    """Why a file may be deleted."""

    # Written to the staging directory and never stored
    STAGED = "staged"
    # Under the stored files, but no live record of files.jsonl names it
    ORPHAN = "orphan"
    # A checkpoint of a failed run that no child run names
    FAILED = "failed"


@dataclass(frozen=True)
class Garbage:
    """A file or directory a cleanup may delete.

    Attributes
    ----------
    run : Path
        The run directory.
    path : str
        Relative to :attr:`run`.
    size : int
        Its bytes.
    reason : Reason
        Why it may go.
    record : FileRecord | None
        The live record of a failed run's checkpoint, which gets a removal record; else
        ``None``.
    """

    run: Path
    path: str
    size: int
    reason: Reason
    record: FileRecord | None = None


def garbage(directory: Path, *, failed: bool) -> list[Garbage]:
    """What may be deleted from the run in ``directory``; nothing while it runs.

    Parameters
    ----------
    directory : Path
        A run directory.
    failed : bool
        Whether a failed run's checkpoints count, apart from those a child run names.

    Returns
    -------
    list[Garbage]
        Staged files, then orphans, then a failed run's checkpoints.
    """
    run = read_run(directory)
    if run.state is State.RUNNING:
        return []
    found: list[Garbage] = []

    def add(path: Path, reason: Reason, record: FileRecord | None = None) -> None:
        relative = str(path.relative_to(directory))
        found.append(Garbage(directory, relative, size_of(path), reason, record))

    staging = run.layout.staging
    if staging.is_dir():
        for path in sorted(staging.iterdir()):
            add(path, Reason.STAGED)

    records = live(read_jsonl(run.layout.files))
    stored = {record["path"] for record in records}
    files_dir = directory / run.layout.names.files_dir
    for path in sorted(files_dir.glob("/".join(["*"] * STORED_DEPTH))):
        if not path.is_relative_to(staging) and str(path.relative_to(directory)) not in stored:
            add(path, Reason.ORPHAN)

    if failed and run.state is State.FAILED:
        kept = handed_on(run.id, directory.parent)
        for record in records:
            if record["kind"] == FileKind.CHECKPOINT and record["path"] not in kept:
                add(directory / record["path"], Reason.FAILED, record)
    return found


def collect(items: Sequence[Garbage], now: float) -> None:
    """Delete ``items``; a failed run's checkpoint gets its removal record first.

    Parameters
    ----------
    items : Sequence[Garbage]
        As :func:`garbage` gives them; the runs must not be running.
    now : float
        Seconds since the epoch, the time of the removal records.
    """
    for item in items:
        if item.record is not None:
            removal = item.record | {"time": now, "removed": True}
            append_jsonl(RunLayout(item.run).files, [removal])
        delete_stored(item.run, item.path)
