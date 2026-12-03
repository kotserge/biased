"""The query API: runs and their records as pandas tables, and the overview of a run.

Built on :mod:`biased.store.reader`; the CLI and the explorer show :func:`describe`.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from biased.core.layout import root_dir
from biased.store.reader import RunReader, find_dir, run_dirs

# The fields of status.json that describe() shows
STATUS_KEYS = ("segment", "host", "reason", "ended")
# A provider's values with more entries (such as every installed package) show as a count
PROVENANCE_ENTRIES_SHOWN = 20


def flatten(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested mappings as one level with dotted keys; lists stay values.

    Parameters
    ----------
    mapping : Mapping[str, Any]
        The nested mapping.
    prefix : str
        Put before every key, e.g. ``config.``.

    Returns
    -------
    dict[str, Any]
        One entry per leaf value, in the order of ``mapping``.
    """
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= flatten(value, f"{name}.")
        else:
            flat[name] = value
    return flat


class StoredRun(RunReader):
    """One run directory as it is on disk now, with its metrics and samples as tables.

    Fails as :class:`~biased.store.reader.RunReader` does.

    Parameters
    ----------
    dir : Path
        The run directory; must hold ``run.json``.
    """

    def __init__(self, dir: Path) -> None:  # noqa: A002
        super().__init__(dir)
        self.refresh()

    def metrics(self) -> pd.DataFrame:
        """The visible metrics: columns ``segment``, ``step``, ``time`` and one per metric.

        Returns
        -------
        pd.DataFrame
            One row per visible record; a metric missing from a record is NaN.
        """
        rows = [
            {"segment": r["segment"], "step": r["step"], "time": r["time"], **r["values"]}
            for r in self.metric_records()
        ]
        return pd.DataFrame(rows, columns=None if rows else ["segment", "step", "time"])

    def system(self) -> dict[str, pd.DataFrame]:
        """Per host, its system samples: column ``time`` and one per quantity.

        Returns
        -------
        dict[str, pd.DataFrame]
            By host name; ``time`` is seconds since the epoch.
        """
        tables = {}
        for host, samples in self.system_samples().items():
            rows = [{"time": r["time"], **r["values"]} for r in samples]
            tables[host] = pd.DataFrame(rows)
        return tables


def load(run_id: str, root: str | os.PathLike[str] | None = None) -> StoredRun:
    """The run ``run_id`` under ``root``.

    Parameters
    ----------
    run_id : str
        The full run id.
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    StoredRun
        The run as it is on disk now.

    Raises
    ------
    FileNotFoundError
        When the run does not exist.
    ValueError
        When the run was written in another format version than ``[layout]`` names.
    """  # noqa: DOC502
    return StoredRun(root_dir(root) / run_id)


def find(text: str, root: str | os.PathLike[str] | None = None) -> StoredRun:
    """The one run whose id contains ``text``.

    Parameters
    ----------
    text : str
        The id or a unique part of it.
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    StoredRun
        The run as it is on disk now.

    Raises
    ------
    LookupError
        When no run or more than one matches.
    """  # noqa: DOC502
    return StoredRun(find_dir(text, root))


def describe(run: StoredRun, children: list[str]) -> dict[str, Any]:
    """A YAML-safe overview of ``run`` with ``children`` (the ids of its child runs).

    Holds status, parents and children, the provenance of the latest segment, summary, files,
    config and the traceback of a failed run.

    Parameters
    ----------
    run : StoredRun
        The run.
    children : list[str]
        The ids of the runs naming ``run`` as a parent.

    Returns
    -------
    dict[str, Any]
        Plain values in display order; ``traceback`` is ``None`` unless the run failed.
    """
    segment = run.segments[-1] if run.segments else None
    status = run.status
    return {
        "id": run.id,
        "kind": run.meta["kind"],
        "state": str(run.state),
        "created": run.meta["created"],
        "tags": run.meta["tags"],
        "parents": run.meta["parents"],
        "children": children,
        "segments": len(run.segments),
        "status": {key: status.get(key) if status else None for key in STATUS_KEYS},
        "provenance": {
            name: values if len(values) <= PROVENANCE_ENTRIES_SHOWN else f"{len(values)} entries"
            for name, values in (segment["provenance"] if segment else {}).items()
        },
        "summary": run.summary(),
        "files": [f"{r['kind']} step {r['step']}: {r['path']}" for r in run.files()],
        "config": run.config(),
        "traceback": status["traceback"] if status else None,
    }


def runs(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """One row per run, oldest first.

    Columns ``id``, ``kind``, ``state``, ``created``, ``tags``, ``parents``, then the
    latest config flattened as ``config.<key>`` and the summary as ``summary.<metric>.<field>``.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    pd.DataFrame
        Empty without runs.
    """
    rows = []
    for path in run_dirs(root):
        run = StoredRun(path)
        meta = run.meta
        rows.append(
            {
                "id": run.id,
                "kind": meta["kind"],
                "state": str(run.state),
                "created": pd.Timestamp(meta["created"]),
                "tags": meta["tags"],
                "parents": [parent["id"] for parent in meta["parents"]],
                **flatten(run.config(), "config."),
                **flatten(run.summary(), "summary."),
            }
        )
    return pd.DataFrame(rows)
