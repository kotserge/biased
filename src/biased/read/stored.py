"""The read API: a table of runs and one run's config, summary, visible metrics and files."""

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from biased.core.io import read_json, read_jsonl, read_segments
from biased.core.layout import RunLayout, layout, root_dir
from biased.core.rules import State, names_parent, resume_steps, run_state, visible
from biased.core.schema import FileRecord, MetricRecord, RunMeta, Segment, Status, Summary

# The fields of status.json and of the latest segment's process that describe() shows
STATUS_KEYS = ("segment", "host", "reason", "ended")
PROCESS_KEYS = ("argv", "host", "job_id", "devices", "python")


def run_dirs(root: str | os.PathLike[str] | None = None) -> Iterator[Path]:
    """Every run directory under ``root`` (see :func:`~biased.core.layout.root_dir`).

    Oldest first.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Yields
    ------
    Path
        Each directory holding ``run.json``; none when ``root`` does not exist.
    """
    directory = root_dir(root)
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir()):
        if RunLayout(path).run.is_file():
            yield path


def read_meta(run: RunLayout) -> RunMeta | None:
    """``run.json`` of ``run``, or ``None`` before it is written.

    Parameters
    ----------
    run : RunLayout
        The run directory.

    Returns
    -------
    RunMeta | None
        ``None`` before ``run.json`` is written.

    Raises
    ------
    ValueError
        When the run was written in another format version than ``[layout]`` names.
    """
    meta: RunMeta | None = read_json(run.run)
    version = layout().version
    if meta is not None and meta["format"] != version:
        raise ValueError(f"{run.dir}: format {meta['format']}, this reader reads {version}")
    return meta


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


@dataclass
class StoredRun:
    """One run directory as a reader sees it now.

    Parameters
    ----------
    dir : Path
        The run directory; must hold ``run.json``.
    """

    dir: Path
    meta: RunMeta = field(init=False)
    status: Status | None = field(init=False)
    segments: list[Segment] = field(init=False)
    layout: RunLayout = field(init=False)

    def __post_init__(self) -> None:
        self.layout = RunLayout(self.dir)
        meta = read_meta(self.layout)
        if meta is None:
            raise FileNotFoundError(self.layout.run)
        self.meta = meta
        self.status = read_json(self.layout.status)
        self.segments = read_segments(self.layout)

    @property
    def id(self) -> str:
        """The run id."""
        return self.meta["id"]

    @property
    def state(self) -> State:
        """The state, ``dead`` for a running run with a stale heartbeat."""
        return run_state(self.status)

    @property
    def resumed_from(self) -> list[int | None]:
        """Per segment, the step it resumed from (``None`` for segment 0)."""
        return resume_steps(self.segments)

    def config(self, segment: int = -1) -> dict[str, Any]:
        """The config of ``segment``, by default the latest.

        Parameters
        ----------
        segment : int
            An index into :attr:`segments`; negative counts from the latest.

        Returns
        -------
        dict[str, Any]
            ``config.yaml`` of the segment; empty before the first segment is written.
        """
        if not self.segments:
            return {}
        path = self.layout.config(self.segments[segment]["segment"])
        return yaml.safe_load(path.read_text()) or {}

    def summary(self) -> Summary:
        """``summary.json``: last and best value per metric over visible records.

        Returns
        -------
        Summary
            Empty before ``summary.json`` is written.
        """
        return read_json(self.layout.summary) or {}

    def metric_records(self) -> list[MetricRecord]:
        """The visible ``metrics.jsonl`` objects, in order.

        Returns
        -------
        list[MetricRecord]
            The records no resume superseded.
        """
        return visible(read_jsonl(self.layout.metrics), self.resumed_from)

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

    def files(self, kind: str | None = None) -> list[FileRecord]:
        """The visible ``files.jsonl`` objects, of ``kind`` when given.

        Parameters
        ----------
        kind : str | None
            The kind to keep; ``None`` keeps every kind.

        Returns
        -------
        list[FileRecord]
            The records in the order stored.
        """
        records = visible(read_jsonl(self.layout.files), self.resumed_from)
        return [record for record in records if kind is None or record["kind"] == kind]

    def latest_file(self, kind: str) -> FileRecord | None:
        """The visible file of ``kind`` with the largest step, the later record on a tie.

        Parameters
        ----------
        kind : str
            The kind the file was stored under.

        Returns
        -------
        FileRecord | None
            ``None`` without a visible file of ``kind``.
        """
        records = self.files(kind)
        return max(reversed(records), key=lambda r: r["step"]) if records else None

    def find_file(self, kind: str, path: str | None = None) -> FileRecord | None:
        """The visible file of ``kind`` at ``path`` (as in ``files.jsonl``), else the latest.

        Parameters
        ----------
        kind : str
            The kind the file was stored under.
        path : str | None
            The file, relative to the run directory; ``None`` means the latest of ``kind``.

        Returns
        -------
        FileRecord | None
            ``None`` only for no ``path`` and no visible file of ``kind``.

        Raises
        ------
        LookupError
            When ``path`` is given but is not a visible file of ``kind``.
        """
        if path is None:
            return self.latest_file(kind)
        for record in self.files(kind):
            if record["path"] == path:
                return record
        raise LookupError(f"{self.id} has no {kind} {path}")

    def system(self) -> dict[str, pd.DataFrame]:
        """Per host, its system samples: column ``time`` and one per quantity.

        Returns
        -------
        dict[str, pd.DataFrame]
            By host name; ``time`` is seconds since the epoch.
        """
        tables = {}
        for host, path in self.layout.system_streams().items():
            rows = [{"time": r["time"], **r["values"]} for r in read_jsonl(path)]
            tables[host] = pd.DataFrame(rows)
        return tables

    def logs(self) -> list[Path]:
        """The log files, by rank, then host.

        Returns
        -------
        list[Path]
            The console logs present.
        """
        return self.layout.log_files()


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
    """
    matches = [path for path in run_dirs(root) if text in path.name]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} runs match {text!r}")
    return StoredRun(matches[0])


def children(run_id: str, root: str | os.PathLike[str] | None = None) -> list[str]:
    """The ids of the runs that name ``run_id`` as a parent.

    Parameters
    ----------
    run_id : str
        The parent run.
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    list[str]
        The child ids, oldest first.
    """
    found = []
    for path in run_dirs(root):
        meta = read_meta(RunLayout(path))
        if meta is not None and names_parent(meta, run_id):
            found.append(meta["id"])
    return found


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
    process = segment["process"] if segment else None
    status = run.status
    lock_dir = run.layout.lock_dir(len(run.segments) - 1)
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
            "git": segment["git"] if segment else None,
            **{key: process.get(key) if process else None for key in PROCESS_KEYS},
            "lock_files": sorted(p.name for p in lock_dir.glob("*")),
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
