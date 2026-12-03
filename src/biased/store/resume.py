"""Where a run continues from: the checkpoint it resumes from and those its parents hand on.

The SDK resolves these before opening a run; every rank resolves the same.
"""

from collections.abc import Sequence
from pathlib import Path

from biased.core.layout import RunLayout
from biased.core.rules import FileKind
from biased.core.schema import At, FileRecord, Parent
from biased.store.reader import find_dir, read_run


def resume_point(root: Path, run_id: str, at: At) -> FileRecord | None:
    """The checkpoint that resumes ``run_id``, as ``at`` selects it.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    run_id : str
        The run to resume.
    at : At
        ``"latest"``, ``"best"`` or a step.

    Returns
    -------
    FileRecord | None
        ``None`` for a run not created yet, and for ``"latest"`` of a run without checkpoints.

    Raises
    ------
    LookupError
        When the run exists but ``at`` selects no checkpoint, other than ``"latest"``.
    ValueError
        When ``at`` is not a selector, or ``"best"`` is ambiguous.
    """  # noqa: DOC502
    directory = root / run_id
    if not RunLayout(directory).run.is_file():
        return None
    reader = read_run(directory)
    if at == "latest" and not reader.files(FileKind.CHECKPOINT):
        return None
    return reader.select(FileKind.CHECKPOINT, at)


def resolve_parents(root: Path, parents: Sequence[str | Parent]) -> dict[str, str]:
    """Each parent's id with the checkpoint it hands on, as its ``at`` selects it.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    parents : Sequence[str | Parent]
        Parent ids or unique parts of them (``at="latest"``), or
        :class:`~biased.core.schema.Parent`.

    Returns
    -------
    dict[str, str]
        Each parent's full id to its checkpoint relative to its run directory, in order.

    Raises
    ------
    LookupError
        When a parent's id matches no run or several, or ``at`` selects none of its
        checkpoints.
    FileNotFoundError
        When ``root`` does not exist.
    ValueError
        When an ``at`` is not a selector, or ``"best"`` is ambiguous.
    """  # noqa: DOC502
    resolved = {}
    for parent in parents:
        parent = Parent(parent) if isinstance(parent, str) else parent
        directory = find_dir(parent.id, root)
        at = parent.at
        resolved[directory.name] = read_run(directory).select(FileKind.CHECKPOINT, at)["path"]
    return resolved
