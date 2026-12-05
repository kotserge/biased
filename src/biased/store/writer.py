"""Recording a run directory: identity, segments, status, metrics, summary and stored files.

:class:`RunWriter` is the one writer of a run's files. It runs in the calling thread, starts no
threads, and reads no environment; a frontend (such as :class:`~biased.sdk.run.Run`) decides
when to flush and heartbeat, and serialises its calls.
"""

import logging
import os
import shutil
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from biased.core.clock import now_iso
from biased.core.ids import host_name
from biased.core.io import (
    append_jsonl,
    read_json,
    read_jsonl,
    read_segments,
    write_json,
    write_text,
)
from biased.core.layout import RunLayout, layout
from biased.core.rules import (
    Direction,
    FileKind,
    Keep,
    State,
    live,
    plain_value,
    resume_steps,
    retained,
    run_state,
    summarize,
    update_summary,
    visible,
)
from biased.core.schema import FileRecord, MetricRecord, Provenance, Status, Summary
from biased.store.reader import run_dirs
from biased.store.settings import store

logger = logging.getLogger(__name__)

# The .gitignore of a root that make_root creates: git leaves every run directory out
ROOT_GITIGNORE = "# Created by biased\n*\n"


def make_root(root: Path) -> None:
    """Create the directory of run directories ``root``, holding :data:`ROOT_GITIGNORE`.

    A root that exists already is left as it is.

    Parameters
    ----------
    root : Path
        The root.
    """
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        return
    (root / ".gitignore").write_text(ROOT_GITIGNORE)


def make_run_dir(path: Path) -> None:
    """Create the run directory ``path`` and, with :func:`make_root`, its root.

    Parameters
    ----------
    path : Path
        A run directory, whose parent is the root.
    """
    make_root(path.parent)
    path.mkdir(exist_ok=True)


def handed_on(run_id: str, root: Path) -> set[str]:
    """The files of the run ``run_id`` that a run under ``root`` names as its parent's.

    Parameters
    ----------
    run_id : str
        The parent run.
    root : Path
        The directory of run directories.

    Returns
    -------
    set[str]
        Paths relative to the parent's run directory, as in its ``files.jsonl``.
    """
    files = set()
    for directory in run_dirs(root):
        # Any format version: parents keep their shape across versions
        meta = read_json(RunLayout(directory).run) or {}
        for parent in meta.get("parents", []):
            if parent["id"] == run_id and parent["file"] is not None:
                files.add(parent["file"])
    return files


def delete_stored(run_dir: Path, path: str) -> None:
    """Delete a stored file or directory, then its parent directories left empty.

    Parameters
    ----------
    run_dir : Path
        The run directory.
    path : str
        The stored path relative to ``run_dir``, as in ``files.jsonl``; it may be missing.
    """
    target = run_dir / path
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink(missing_ok=True)
    files_dir = run_dir / layout().files_dir
    for directory in target.parents:
        if directory == files_dir or any(directory.iterdir()):
            return
        directory.rmdir()


class RunWriter:
    """Create or resume the run ``run_id`` in ``dir``; :meth:`open` starts a segment.

    Parameters
    ----------
    dir : Path
        The run directory; created on :meth:`open` when missing.
    run_id : str
        The run's id, the name of ``dir``.
    """

    def __init__(self, dir: Path, run_id: str) -> None:  # noqa: A002
        self.dir = dir
        self.id = run_id
        self.layout = RunLayout(dir)
        self.segment = -1
        self.kind = ""
        self._directions: dict[str, str] = {}
        self._buffer: list[MetricRecord] = []
        self._summary: Summary = {}
        self._summary_dirty = False
        self._step: int | None = None
        self._resumed_from = 0
        self._status: Status | None = None

    @property
    def step(self) -> int:
        """The segment's last logged step, else the step it resumed from."""
        return self._step if self._step is not None else self._resumed_from

    def claim(self) -> None:
        """Wait until no other process writes the run: its heartbeat goes stale or it ends.

        A writer that was killed stops beating, so this waits at most the heartbeat timeout
        (``[state]`` ``heartbeat_misses`` heartbeats) plus one heartbeat.

        Raises
        ------
        RuntimeError
            When the run's heartbeat advances while waiting: another process writes it.
        """
        status = read_json(self.layout.status)
        if status is None or run_state(status) is not State.RUNNING:
            return
        first = status["heartbeat"]
        logger.info(
            "run %s: waiting for the heartbeat of %s:%s to go stale",
            self.id,
            status["host"],
            status["pid"],
        )
        while status is not None and run_state(status) is State.RUNNING:
            if status["heartbeat"] != first:
                raise RuntimeError(
                    f"run {self.id} is being written by {status['host']}:{status['pid']}"
                )
            time.sleep(status["heartbeat_interval"])
            status = read_json(self.layout.status)

    def open(
        self,
        *,
        kind: str,
        parents: Mapping[str, str],
        tags: Sequence[str],
        directions: Mapping[str, str],
        config: Mapping[str, Any],
        resumed_from: int,
        provenance: Mapping[str, Provenance],
    ) -> int:
        """Create the run, or resume it, and start its next segment as ``running``.

        Calls :meth:`claim` first.

        Parameters
        ----------
        kind : str
            What the run does; ignored on resume.
        parents : Mapping[str, str]
            Parent id to the checkpoint it hands on, relative to its run directory; ignored on
            resume.
        tags : Sequence[str]
            Free labels; ignored on resume.
        directions : Mapping[str, str]
            Metric name to ``"min"`` or ``"max"``; ignored on resume.
        config : Mapping[str, Any]
            This segment's resolved config, YAML-safe.
        resumed_from : int
            The step of the loaded checkpoint; ignored for a new run.
        provenance : Mapping[str, Provenance]
            Provider name to its record; files are written under the provider's directory.

        Returns
        -------
        int
            The segment number, from 0.

        Raises
        ------
        ValueError
            When a direction is neither ``min`` nor ``max``.
        RuntimeError
            When another process writes the run.
        """  # noqa: DOC502
        self.claim()
        make_run_dir(self.dir)
        meta = read_json(self.layout.run)
        if meta is None:
            self.kind = kind
            self._directions = {name: str(Direction(d)) for name, d in directions.items()}
            self._create(parents, tags)
        else:
            self.kind, self._directions = meta["kind"], meta["directions"]

        self.segment = len(read_segments(self.layout))
        resumed = None if self.segment == 0 else resumed_from
        self._resumed_from = resumed or 0
        started = now_iso()
        self._write_segment(config, resumed, started, provenance)
        self._rebuild_summary()
        self._status = {
            "state": State.RUNNING,
            "segment": self.segment,
            "host": host_name(),
            "pid": os.getpid(),
            "started": started,
            "ended": None,
            "reason": None,
            "traceback": None,
            "heartbeat": time.time(),
            "heartbeat_interval": store().heartbeat_interval,
        }
        self.heartbeat()
        return self.segment

    def _create(self, parents: Mapping[str, str], tags: Sequence[str]) -> None:
        write_json(
            self.layout.run,
            {
                "format": layout().version,
                "id": self.id,
                "kind": self.kind,
                "created": now_iso(),
                "parents": [{"id": id_, "file": file} for id_, file in parents.items()],
                "tags": list(tags),
                "directions": self._directions,
            },
        )

    def _write_segment(
        self,
        config: Mapping[str, Any],
        resumed_from: int | None,
        started: str,
        provenance: Mapping[str, Provenance],
    ) -> None:
        """Write ``segments/<n>/``: segment.json, config.yaml and each provider's files.

        Parameters
        ----------
        config : Mapping[str, Any]
            The segment's config.
        resumed_from : int | None
            The step of the loaded checkpoint; ``None`` for segment 0.
        started : str
            The segment start, ISO 8601 UTC.
        provenance : Mapping[str, Provenance]
            Provider name to its record.
        """
        self.layout.segment_dir(self.segment).mkdir(parents=True, exist_ok=True)
        for name, record in provenance.items():
            for relative, content in record.files.items():
                path = self.layout.provenance_dir(self.segment, name) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)

        write_text(self.layout.config(self.segment), yaml.safe_dump(dict(config), sort_keys=False))
        write_json(
            self.layout.segment(self.segment),
            {
                "segment": self.segment,
                "resumed_from": resumed_from,
                "started": started,
                "provenance": {name: dict(record.values) for name, record in provenance.items()},
            },
        )

    def _rebuild_summary(self) -> None:
        resumed = resume_steps(read_segments(self.layout))
        records = visible(read_jsonl(self.layout.metrics), resumed)
        self._summary = summarize(records, self._directions)
        write_json(self.layout.summary, self._summary)

    def log(self, values: Mapping[str, Any], *, step: int) -> None:
        """Buffer scalar ``values`` at ``step`` and update the summary in memory.

        Parameters
        ----------
        values : Mapping[str, Any]
            Metric name to a real number or a scalar exposing ``item()``; non-finite values are
            recorded as ``null``.
        step : int
            Completed updates; at least the segment's last logged step.

        Raises
        ------
        RuntimeError
            Before :meth:`open` and after :meth:`finish`.
        ValueError
            When ``step`` is below the segment's last logged step.
        """  # noqa: DOC503
        self._check_open()
        if self._step is not None and step < self._step:
            raise ValueError(f"step {step} is below the last logged step {self._step}")
        record: MetricRecord = {
            "segment": self.segment,
            "step": step,
            "time": time.time(),
            "values": {name: plain_value(value) for name, value in values.items()},
        }
        self._step = step
        self._buffer.append(record)
        update_summary(self._summary, record, self._directions)
        self._summary_dirty = True

    def flush(self) -> None:
        """Append the buffered metrics, and replace summary.json if it changed."""
        records, self._buffer = self._buffer, []
        append_jsonl(self.layout.metrics, records)
        if self._summary_dirty:
            self._summary_dirty = False
            write_json(self.layout.summary, self._summary)

    def heartbeat(self) -> None:
        """Replace status.json with a new heartbeat."""
        assert self._status is not None, "open() first"
        self._status["heartbeat"] = time.time()
        write_json(self.layout.status, self._status)

    def finish(self, state: State, reason: str | None, traceback: str | None) -> None:
        """Flush, then end the segment in ``state``.

        Parameters
        ----------
        state : State
            ``finished``, ``interrupted`` or ``failed``.
        reason : str | None
            What ended it, such as a signal name or an exception; ``None`` when finished.
        traceback : str | None
            The formatted traceback of a failure.
        """
        assert self._status is not None, "open() first"
        self.flush()
        self._status["state"], self._status["ended"] = state, now_iso()
        self._status["reason"], self._status["traceback"] = reason, traceback
        self.heartbeat()

    def _check_open(self) -> None:
        """Fail unless a segment is open, between :meth:`open` and :meth:`finish`.

        Raises
        ------
        RuntimeError
            When none is.
        """
        if self._status is None or self._status["state"] != State.RUNNING:
            raise RuntimeError(f"run {self.id} is not open")

    def staging(self, name: str) -> Path:
        """A path under the run directory to write a file to store.

        Parameters
        ----------
        name : str
            A file or directory name.

        Returns
        -------
        Path
            In the staging directory, which exists; the path itself is not created.
        """
        make_run_dir(self.dir)
        directory = self.layout.staging
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name

    def store(
        self,
        source: str | os.PathLike[str],
        kind: FileKind,
        *,
        name: str | None = None,
        step: int | None = None,
        move: bool = False,
        monitor: str | None = None,
        keep: Collection[Keep] | None = None,
    ) -> str:
        """Store a file or directory under ``kind``, complete or absent; flushes metrics first.

        A checkpoint then removes the older checkpoints ``keep`` does not retain (see
        :func:`~biased.core.rules.retained`), except those another run under the same root
        names as its parent's.

        Parameters
        ----------
        source : str | os.PathLike[str]
            The file or directory.
        kind : FileKind
            What the file is.
        name : str | None
            Its name in the run; defaults to the source's.
        step : int | None
            The step it belongs to; defaults to :attr:`step`.
        move : bool
            Move instead of copy; ``source`` must not be used afterwards.
        monitor : str | None
            A metric with a direction; its last logged value is recorded with the file and
            decides :attr:`~biased.core.rules.Keep.BEST`.
        keep : Collection[Keep] | None
            The checkpoints to retain; ``None`` means ``[store]`` ``keep_checkpoints``. Artifacts
            are all retained.

        Returns
        -------
        str
            The stored path relative to the run directory.

        Raises
        ------
        RuntimeError
            Before :meth:`open` and after :meth:`finish`.
        FileExistsError
            When this segment already stored ``name`` under ``kind`` at that step.
        ValueError
            When ``monitor`` has no direction, or ``keep`` is empty.
        """  # noqa: DOC503
        self._check_open()
        policy = self._policy(kind, keep)
        if monitor is not None and monitor not in self._directions:
            raise ValueError(f"monitor {monitor} has no direction")
        source = Path(source)
        step = self.step if step is None else step
        relative = self.layout.stored(kind, self.segment, step, name or source.name)
        destination = self.dir / relative
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary = destination.with_name(f".{destination.name}.tmp")
        if move:
            shutil.move(source, temporary)
        elif source.is_dir():
            shutil.copytree(source, temporary)
        else:
            shutil.copy2(source, temporary)
        os.replace(temporary, destination)

        # Metrics up to this step reach disk before the file is recorded
        self.flush()
        record: FileRecord = {
            "segment": self.segment,
            "step": step,
            "time": time.time(),
            "kind": kind,
            "path": str(relative),
        }
        if monitor is not None:
            entry = self._summary.get(monitor)
            record["monitor"], record["value"] = monitor, entry["last"] if entry else None
        append_jsonl(self.layout.files, [record])
        self._prune(kind, policy, record["path"])
        return str(relative)

    def _policy(self, kind: FileKind, keep: Collection[Keep] | None) -> frozenset[Keep]:
        if kind is not FileKind.CHECKPOINT:
            return frozenset({Keep.ALL})
        names = store().keep_checkpoints if keep is None else keep
        if not names:
            raise ValueError(f"keep names no files of {kind} to retain")
        return frozenset(Keep(name) for name in names)

    def _prune(self, kind: FileKind, keep: frozenset[Keep], stored: str) -> None:
        """Remove the files of ``kind`` that ``keep`` does not retain; see :meth:`store`.

        The removal records are appended before the files are deleted.

        Parameters
        ----------
        kind : FileKind
            The kind just stored.
        keep : frozenset[Keep]
            The policy.
        stored : str
            The path just stored, always retained.
        """
        if Keep.ALL in keep:
            return
        files = [record for record in live(read_jsonl(self.layout.files)) if record["kind"] == kind]
        shown = visible(files, resume_steps(read_segments(self.layout)))
        kept = retained(shown, keep, self._directions) | {stored}
        removed = [record for record in files if record["path"] not in kept]
        if not removed:
            return
        kept_for_children = handed_on(self.id, self.dir.parent)
        removed = [record for record in removed if record["path"] not in kept_for_children]

        now = time.time()
        append_jsonl(
            self.layout.files, [record | {"time": now, "removed": True} for record in removed]
        )
        for record in removed:
            delete_stored(self.dir, record["path"])
