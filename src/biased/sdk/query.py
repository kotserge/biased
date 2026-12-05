"""Reading runs: :func:`load` one, :func:`runs` as a table; the overview of a run.

Built on :mod:`biased.store.reader`; the CLI and the explorer show :func:`describe`.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from biased.core.rules import FileKind, State, select
from biased.core.schema import At, FileRecord, Summary, Value
from biased.store.reader import RunReader, children, existing_root, find_dir, read_run, run_dirs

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


def _utc_time(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with its ``time`` column, seconds since the epoch, as timestamps in UTC.

    Parameters
    ----------
    frame : pd.DataFrame
        Records with a ``time`` column, as the run's files hold them.

    Returns
    -------
    pd.DataFrame
        A copy; ``time`` to the microsecond, as :func:`runs` gives ``created``.
    """
    time = pd.to_datetime(frame["time"], unit="s", utc=True)
    return frame.assign(time=time.astype("datetime64[us, UTC]"))


@dataclass(frozen=True)
class StoredFile:
    """A saved checkpoint or artifact.

    Attributes
    ----------
    path : Path
        The file or directory, absolute.
    name : str
        Its name in the run.
    step : int
        The step it belongs to.
    segment : int
        The segment that saved it.
    value : Value
        The monitored metric's value when a checkpoint was saved; else ``None``.
    """

    path: Path
    name: str
    step: int
    segment: int
    value: Value = None


class StoredRun:
    """One run as it was on disk when loaded; :func:`load` makes one.

    Fails as :class:`~biased.store.reader.RunReader` does.

    Parameters
    ----------
    dir : Path
        The run directory; must hold ``run.json``.
    """

    def __init__(self, dir: Path) -> None:  # noqa: A002
        self.dir = dir.absolute()
        self._reader = read_run(self.dir)

    @property
    def id(self) -> str:
        """The run id."""
        return self._reader.id

    @property
    def kind(self) -> str:
        """What the run does, such as ``train``."""
        return self._reader.meta["kind"]

    @property
    def tags(self) -> list[str]:
        """Its free labels, as last edited (``biased tag``)."""
        return self._reader.tags

    @property
    def note(self) -> str:
        """Its note (``biased note``); empty without one."""
        return self._reader.note

    @property
    def created(self) -> datetime:
        """When the run was created, in UTC."""
        return datetime.fromisoformat(self._reader.meta["created"])

    @property
    def state(self) -> State:
        """The state, ``dead`` for a running run with a stale heartbeat."""
        return self._reader.state

    @property
    def reason(self) -> str | None:
        """What ended the latest segment, such as a signal or an exception; ``None`` if finished."""
        status = self._reader.status
        return status["reason"] if status else None

    @property
    def traceback(self) -> str | None:
        """The traceback of a failed run; else ``None``."""
        status = self._reader.status
        return status["traceback"] if status else None

    @property
    def parents(self) -> dict[str, Path]:
        """Per parent id, the checkpoint it handed on."""
        root = self.dir.parent
        return {p["id"]: root / p["id"] / p["file"] for p in self._reader.meta["parents"]}

    def children(self) -> list[str]:
        """The ids of the runs under the same root naming this run as a parent.

        Returns
        -------
        list[str]
            Oldest first.
        """
        return children(self.id, self.dir.parent)

    def config(self, segment: int = -1) -> dict[str, Any]:
        """The config of ``segment``, by default the latest.

        Parameters
        ----------
        segment : int
            A segment number; negative counts from the latest.

        Returns
        -------
        dict[str, Any]
            Empty before the first segment is written.
        """
        return self._reader.config(segment)

    def provenance(self, segment: int = -1) -> dict[str, dict[str, Any]]:
        """What the providers recorded about ``segment``, by default the latest.

        Parameters
        ----------
        segment : int
            A segment number; negative counts from the latest.

        Returns
        -------
        dict[str, dict[str, Any]]
            Provider name to its values; empty before the first segment is written.
        """
        segments = self._reader.segments
        return segments[segment]["provenance"] if segments else {}

    def summary(self) -> Summary:
        """Per metric, its last and best value and their steps.

        Returns
        -------
        Summary
            Over the visible records; empty before any.
        """
        return self._reader.summary()

    def metrics(self) -> pd.DataFrame:
        """The visible metrics: columns ``segment``, ``step``, ``time`` and one per metric.

        Returns
        -------
        pd.DataFrame
            One row per ``log`` call; a metric missing from it is NaN; ``time`` is in UTC.
        """
        rows = [
            {"segment": r["segment"], "step": r["step"], "time": r["time"], **r["values"]}
            for r in self._reader.metric_records()
        ]
        frame = pd.DataFrame(rows, columns=None if rows else ["segment", "step", "time"])
        return _utc_time(frame)

    def system(self) -> dict[str, pd.DataFrame]:
        """Per host, its system samples: column ``time`` and one per quantity.

        Returns
        -------
        dict[str, pd.DataFrame]
            By host name; ``time`` is in UTC.
        """
        tables = {}
        for host, samples in self._reader.system_samples().items():
            rows = [{"time": r["time"], **r["values"]} for r in samples]
            tables[host] = _utc_time(pd.DataFrame(rows, columns=None if rows else ["time"]))
        return tables

    def logs(self) -> list[Path]:
        """The console logs, by rank, then host.

        Returns
        -------
        list[Path]
            One per process that ran.
        """
        return self._reader.logs()

    def checkpoint(self, at: At = "latest") -> StoredFile:
        """The checkpoint ``at`` selects.

        Parameters
        ----------
        at : At
            ``"latest"``, ``"best"`` (by the value recorded with ``monitor``) or a step.

        Returns
        -------
        StoredFile
            The checkpoint.

        Raises
        ------
        LookupError
            When no checkpoint matches; lists the saved steps.
        ValueError
            When ``at`` is not a selector, or values of several metrics make ``"best"``
            ambiguous.
        """  # noqa: DOC502
        return self._stored(self._reader.select(FileKind.CHECKPOINT, at))

    def checkpoints(self) -> list[StoredFile]:
        """The checkpoints kept.

        Returns
        -------
        list[StoredFile]
            In the order saved.
        """
        return [self._stored(r) for r in self._reader.files(FileKind.CHECKPOINT)]

    def artifact(self, name: str, at: int | Literal["latest"] = "latest") -> StoredFile:
        """The artifact saved as ``name``, at the latest step or at the given one.

        Parameters
        ----------
        name : str
            Its name in the run.
        at : int | Literal["latest"]
            ``"latest"`` or a step.

        Returns
        -------
        StoredFile
            The artifact.

        Raises
        ------
        LookupError
            When no artifact ``name`` matches; lists its saved steps.
        ValueError
            When ``at`` is not ``"latest"`` or a step.
        """
        if at == "best":
            raise ValueError("artifacts have no best; use 'latest' or a step")
        records = [r for r in self._reader.files(FileKind.ARTIFACT) if Path(r["path"]).name == name]
        try:
            return self._stored(select(records, at, {}))
        except LookupError as error:
            raise LookupError(f"{self.id} artifact {name}: {error}") from None

    def artifacts(self) -> list[StoredFile]:
        """The artifacts.

        Returns
        -------
        list[StoredFile]
            In the order saved.
        """
        return [self._stored(r) for r in self._reader.files(FileKind.ARTIFACT)]

    def _stored(self, record: FileRecord) -> StoredFile:
        path = self.dir / record["path"]
        return StoredFile(path, path.name, record["step"], record["segment"], record.get("value"))


def load(ref: str, root: str | os.PathLike[str] | None = None) -> StoredRun:
    """The run with id ``ref``, else the one run whose id contains ``ref``.

    Parameters
    ----------
    ref : str
        The run id or a unique part of it.
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    StoredRun
        The run as it is on disk now.

    Raises
    ------
    LookupError
        When no id equals ``ref`` and not exactly one contains it; lists the matches.
    FileNotFoundError
        When the root does not exist.
    ValueError
        When the run was written in another format version than ``[layout]`` names.
    """  # noqa: DOC502
    return StoredRun(find_dir(ref, root))


def describe(run: RunReader, children: list[str]) -> dict[str, Any]:
    """A YAML-safe overview of ``run`` with ``children`` (the ids of its child runs).

    Holds identity, tags and note, status, parents and children, the provenance of the latest
    segment, summary, files, config and the traceback of a failed run.

    Parameters
    ----------
    run : RunReader
        The run, refreshed.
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
        "tags": run.tags,
        "note": run.note,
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

    Columns ``id``, ``kind``, ``state``, ``created``, ``tags``, ``note``, ``parents``, then the
    latest config flattened as ``config.<key>`` and the summary as ``summary.<metric>.<field>``.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    pd.DataFrame
        Empty without runs.

    Raises
    ------
    FileNotFoundError
        When the root does not exist.
    """  # noqa: DOC502
    rows = []
    for path in run_dirs(existing_root(root)):
        run = read_run(path)
        meta = run.meta
        rows.append(
            {
                "id": run.id,
                "kind": meta["kind"],
                "state": str(run.state),
                "created": pd.Timestamp(meta["created"]),
                "tags": run.tags,
                "note": run.note,
                "parents": [parent["id"] for parent in meta["parents"]],
                **flatten(run.config(), "config."),
                **flatten(run.summary(), "summary."),
            }
        )
    return pd.DataFrame(rows)
