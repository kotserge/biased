"""Editing a run's tags and note after it was created, in ``annotations.json``."""

from collections.abc import Sequence
from pathlib import Path

from biased.core.io import read_json, write_json
from biased.core.layout import RunLayout
from biased.core.rules import edited
from biased.core.schema import Annotations
from biased.store.reader import read_meta


def annotate(
    directory: Path,
    *,
    add: Sequence[str] = (),
    remove: Sequence[str] = (),
    note: str | None = None,
) -> Annotations:
    """Add and remove tags of the run in ``directory`` and set its note; see ``edited``.

    Any process may edit any run, running or not; of two concurrent edits the later wins.

    Parameters
    ----------
    directory : Path
        The run directory.
    add : Sequence[str]
        Tags to append, unless present.
    remove : Sequence[str]
        Tags to drop; wins over ``add``.
    note : str | None
        The new note; ``None`` keeps the current one, empty clears it.

    Returns
    -------
    Annotations
        What was written.

    Raises
    ------
    FileNotFoundError
        When ``directory`` holds no ``run.json``.
    ValueError
        When the run was written in another format version than ``[layout]`` names.
    """  # noqa: DOC503
    run = RunLayout(directory)
    meta = read_meta(run)
    if meta is None:
        raise FileNotFoundError(run.run)
    annotations = edited(meta, read_json(run.annotations), add=add, remove=remove, note=note)
    write_json(run.annotations, annotations)
    return annotations
