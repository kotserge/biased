"""Where a run continues from: the file it resumes from and the files its parents hand on.

Framework adapters resolve these before opening the :class:`~biased.write.run.Run`.
"""

from collections.abc import Sequence
from pathlib import Path

from biased.core.layout import RunLayout
from biased.core.schema import FileRecord, Parent
from biased.read.stored import StoredRun

CHECKPOINT = "checkpoint"


def resume_point(
    root: Path, run_id: str | None, *, path: str | None = None, kind: str = CHECKPOINT
) -> FileRecord | None:
    """The file of ``kind`` to resume ``run_id`` from: ``path``, else the latest.

    ``None`` without an id, for a run not created yet, or for a run without such files.

    Raises
    ------
    LookupError
        When ``path`` is given but is not a visible file of the run.
    """
    if run_id is None:
        return None
    directory = root / run_id
    if not RunLayout(directory).run.is_file():
        return None
    return StoredRun(directory).find_file(kind, path)


def resolve_parents(
    root: Path, parents: Sequence[str | Parent], *, kind: str = CHECKPOINT
) -> list[Parent]:
    """Each parent with the file it hands on: the named one, else its latest of ``kind``.

    Raises
    ------
    LookupError
        When a parent has no such file, or not the named one.
    """
    resolved = []
    for parent in parents:
        parent = Parent(parent) if isinstance(parent, str) else parent
        record = StoredRun(root / parent.id).find_file(kind, parent.file)
        if record is None:
            raise LookupError(f"parent {parent.id} has no {kind}")
        resolved.append(Parent(parent.id, record["path"]))
    return resolved
