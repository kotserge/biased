"""Where a run continues from: the file it resumes from and the files its parents hand on.

Framework adapters resolve these before opening the :class:`~biased.sdk.run.Run`.
"""

from collections.abc import Sequence
from pathlib import Path

from biased.core.layout import RunLayout
from biased.core.schema import FileRecord, Parent
from biased.store.reader import RunReader

CHECKPOINT = "checkpoint"


def _read(directory: Path) -> RunReader:
    reader = RunReader(directory)
    reader.refresh()
    return reader


def resume_point(
    root: Path, run_id: str | None, *, path: str | None = None, kind: str = CHECKPOINT
) -> FileRecord | None:
    """The file of ``kind`` to resume ``run_id`` from: ``path``, else the latest.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    run_id : str | None
        The run to resume; ``None`` for a new run without an id yet.
    path : str | None
        The file to resume from, relative to the run directory as in ``files.jsonl``; ``None``
        means the latest file of ``kind``.
    kind : str
        The kind the file was stored under.

    Returns
    -------
    FileRecord | None
        ``None`` without an id, for a run not created yet, or for a run without such files.

    Raises
    ------
    LookupError
        When ``path`` is given but is not a visible file of the run.
    """  # noqa: DOC502
    if run_id is None:
        return None
    directory = root / run_id
    if not RunLayout(directory).run.is_file():
        return None
    return _read(directory).find_file(kind, path)


def resolve_parents(
    root: Path, parents: Sequence[str | Parent], *, kind: str = CHECKPOINT
) -> list[Parent]:
    """Each parent with the file it hands on: the named one, else its latest of ``kind``.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    parents : Sequence[str | Parent]
        Parent ids, or :class:`~biased.core.schema.Parent` naming the file, relative to the
        parent's run directory.
    kind : str
        The kind the files were stored under.

    Returns
    -------
    list[Parent]
        The parents in order, each with its ``file`` set.

    Raises
    ------
    LookupError
        When a parent has no such file, or not the named one.
    """
    resolved = []
    for parent in parents:
        parent = Parent(parent) if isinstance(parent, str) else parent
        record = _read(root / parent.id).find_file(kind, parent.file)
        if record is None:
            raise LookupError(f"parent {parent.id} has no {kind}")
        resolved.append(Parent(parent.id, record["path"]))
    return resolved
