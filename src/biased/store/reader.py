"""Reading run directories back: the runs under a root, their index, and one run's records.

Readers never write. :class:`Index` and :class:`RunReader` read incrementally: ``refresh()``
reads only what was appended since the last call, so a snapshot is a reader refreshed once.
"""

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from biased.core.io import Tail, read_json, read_segments
from biased.core.layout import RunLayout, layout, root_dir
from biased.core.rules import (
    FileKind,
    State,
    current_tags,
    live,
    names_parent,
    resume_steps,
    run_state,
    select,
    visible,
)
from biased.core.schema import (
    Annotations,
    At,
    FileRecord,
    MetricRecord,
    RunMeta,
    Segment,
    Status,
    Summary,
    SystemSample,
)

logger = logging.getLogger(__name__)

TERMINAL = (State.FINISHED, State.FAILED, State.INTERRUPTED)

# __ Runs under a root _______


def existing_root(root: str | os.PathLike[str] | None = None) -> Path:
    """The directory of run directories, which must exist.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    Path
        As :func:`~biased.core.layout.root_dir` gives it.

    Raises
    ------
    FileNotFoundError
        When it does not exist; the message names it as an absolute path.
    """
    directory = root_dir(root)
    if not directory.is_dir():
        hint = f"pass the root or set ${layout().root_env}"
        raise FileNotFoundError(f"no run directory at {directory.absolute()}: {hint}")
    return directory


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


def find_dir(text: str, root: str | os.PathLike[str] | None = None) -> Path:
    """The directory of the run with id ``text``, else of the one run whose id contains it.

    Parameters
    ----------
    text : str
        The id or a unique part of it.
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.

    Returns
    -------
    Path
        The run directory.

    Raises
    ------
    LookupError
        When no id equals ``text`` and not exactly one contains it; lists the matches.
    FileNotFoundError
        When the root does not exist.
    """  # noqa: DOC503
    directory = existing_root(root)
    paths = list(run_dirs(directory))
    for path in paths:
        if path.name == text:
            return path
    matches = [path for path in paths if text in path.name]
    if len(matches) != 1:
        names = "".join(f"\n  {path.name}" for path in matches)
        raise LookupError(f"{len(matches)} runs match {text!r} under {directory.absolute()}{names}")
    return matches[0]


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


# __ Index _______


@dataclass
class Entry:
    """One run of the index: ``run.json``, ``status.json`` and ``annotations.json``."""

    dir: Path
    meta: RunMeta
    status: Status | None
    annotations: Annotations | None = None
    # The modification time of annotations.json when last read; None while it is missing
    annotated: int | None = None

    @property
    def id(self) -> str:
        """The run id."""
        return self.meta["id"]

    @property
    def tags(self) -> list[str]:
        """The current tags; see :func:`~biased.core.rules.current_tags`."""
        return current_tags(self.meta, self.annotations)

    @property
    def note(self) -> str:
        """The note; empty without one."""
        return self.annotations["note"] if self.annotations else ""

    def refresh_annotations(self) -> bool:
        """Re-read ``annotations.json`` if its modification time changed.

        Returns
        -------
        bool
            Whether it was re-read.
        """
        path = RunLayout(self.dir).annotations
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            stamp = None
        if stamp == self.annotated:
            return False
        self.annotated, self.annotations = stamp, read_json(path)
        return True

    def state(self, now: float | None = None) -> State:
        """The run state, ``dead`` on a stale heartbeat.

        Parameters
        ----------
        now : float | None
            Seconds since the epoch to judge the heartbeat at; ``None`` means now.

        Returns
        -------
        State
            ``running`` while ``status.json`` is not written yet.
        """
        return run_state(self.status, now)


class Index:
    """The runs under ``root``; :meth:`refresh` adds new runs and re-reads unfinished statuses.

    Parameters
    ----------
    root : Path
        The directory of run directories.

    Attributes
    ----------
    entries : dict[str, Entry]
        The runs read so far, by id, in the order first read.
    incompatible : set[str]
        The runs skipped because their format version differs from ``[layout]``.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.entries: dict[str, Entry] = {}
        self.incompatible: set[str] = set()

    def refresh(self) -> bool:
        """Read new runs, the status of every run not finished and changed annotations.

        Returns
        -------
        bool
            Whether a run was added, or a status or annotations changed.
        """
        changed = False
        for directory in run_dirs(self.root):
            name = directory.name
            if name in self.entries or name in self.incompatible:
                continue
            run = RunLayout(directory)
            try:
                meta = read_meta(run)
            except ValueError:
                logger.warning("skipping %s", directory, exc_info=True)
                self.incompatible.add(name)
                continue
            if meta is None:
                continue
            self.entries[name] = Entry(directory, meta, read_json(run.status))
            changed = True
        for entry in self.entries.values():
            changed |= entry.refresh_annotations()
            if entry.status and State(entry.status["state"]) in TERMINAL:
                continue
            status = read_json(RunLayout(entry.dir).status)
            changed |= status != entry.status
            entry.status = status
        return changed

    def children(self, run_id: str) -> list[str]:
        """The ids of the runs naming ``run_id`` as a parent.

        Parameters
        ----------
        run_id : str
            The parent run.

        Returns
        -------
        list[str]
            The child ids among the runs read so far, in the order first read.
        """
        return [entry.id for entry in self.entries.values() if names_parent(entry.meta, run_id)]


# __ One run _______


class RunReader:
    """One run directory: ``run.json`` on construction, the rest from :meth:`refresh` on.

    A run written in another format version than ``[layout]`` names raises ``ValueError``
    (from :func:`read_meta`).

    Parameters
    ----------
    dir : Path
        The run directory; must hold ``run.json``.

    Raises
    ------
    FileNotFoundError
        When ``dir`` holds no ``run.json``.
    """

    def __init__(self, dir: Path) -> None:  # noqa: A002
        self.dir = dir
        self.layout = RunLayout(dir)
        meta = read_meta(self.layout)
        if meta is None:
            raise FileNotFoundError(self.layout.run)
        self.meta: RunMeta = meta
        self.status: Status | None = None
        self.annotations: Annotations | None = None
        self.segments: list[Segment] = []
        self._records: list[MetricRecord] = []
        self._files: list[FileRecord] = []
        self._system: dict[str, list[SystemSample]] = {}
        self._tails: dict[Path, Tail] = {}
        self._visible: list[MetricRecord] | None = None

    def _tail(self, path: Path) -> Tail:
        if path not in self._tails:
            self._tails[path] = Tail(path)
        return self._tails[path]

    def refresh(self) -> bool:
        """Re-read the status and annotations; read new segments and what the streams appended.

        A new segment re-applies the resume rule to everything read so far.

        Returns
        -------
        bool
            Whether a segment, metric, file or system sample was read; a new status alone
            does not count, as every heartbeat writes one.
        """
        self.status = read_json(self.layout.status)
        self.annotations = read_json(self.layout.annotations)
        changed = False
        if self.layout.segment(len(self.segments)).exists():
            self.segments = read_segments(self.layout)
            changed = True

        records = self._tail(self.layout.metrics).read_records()
        self._records += records
        files = self._tail(self.layout.files).read_records()
        self._files += files
        changed |= bool(records or files)

        for host, path in self.layout.system_streams().items():
            samples = self._tail(path).read_records()
            self._system.setdefault(host, []).extend(samples)
            changed |= bool(samples)

        if changed:
            self._visible = None
        return changed

    @property
    def id(self) -> str:
        """The run id."""
        return self.meta["id"]

    @property
    def state(self) -> State:
        """The state, ``dead`` for a running run with a stale heartbeat."""
        return run_state(self.status)

    @property
    def tags(self) -> list[str]:
        """The current tags; see :func:`~biased.core.rules.current_tags`."""
        return current_tags(self.meta, self.annotations)

    @property
    def note(self) -> str:
        """The note; empty without one."""
        return self.annotations["note"] if self.annotations else ""

    @property
    def resumed_from(self) -> list[int | None]:
        """Per segment read, the step it resumed from (``None`` for segment 0)."""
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
            ``config.yaml`` of the segment; empty before the first segment is read.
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
        """The visible ``metrics.jsonl`` objects read so far, in order.

        Returns
        -------
        list[MetricRecord]
            The records no resume superseded; cached until a refresh reads more.
        """
        if self._visible is None:
            self._visible = visible(self._records, self.resumed_from)
        return self._visible

    def files(self, kind: str | None = None) -> list[FileRecord]:
        """The visible stored files read so far, of ``kind`` when given; removed files are not.

        Parameters
        ----------
        kind : str | None
            The kind to keep; ``None`` keeps every kind.

        Returns
        -------
        list[FileRecord]
            The records in the order stored.
        """
        records = visible(live(self._files), self.resumed_from)
        return [record for record in records if kind is None or record["kind"] == kind]

    def select(self, kind: FileKind, at: At) -> FileRecord:
        """The visible file of ``kind`` that ``at`` selects; see :func:`~biased.core.rules.select`.

        Parameters
        ----------
        kind : FileKind
            The kind the file was stored under.
        at : At
            ``"latest"``, ``"best"`` or a step.

        Returns
        -------
        FileRecord
            The selected file.

        Raises
        ------
        LookupError
            When no file matches; names the run.
        ValueError
            When ``at`` is not a selector, or ``"best"`` is ambiguous.
        """  # noqa: DOC502
        try:
            return select(self.files(kind), at, self.meta["directions"])
        except LookupError as error:
            raise LookupError(f"{self.id} {kind}: {error}") from None

    def system_samples(self) -> dict[str, list[SystemSample]]:
        """Per host, its system samples read so far.

        Returns
        -------
        dict[str, list[SystemSample]]
            By host name, in the order written.
        """
        return self._system

    def logs(self) -> list[Path]:
        """The log files, by rank, then host.

        Returns
        -------
        list[Path]
            The console logs present.
        """
        return self.layout.log_files()


def read_run(directory: Path) -> RunReader:
    """The run in ``directory``, read once.

    Fails as :class:`RunReader` does.

    Parameters
    ----------
    directory : Path
        The run directory.

    Returns
    -------
    RunReader
        Refreshed once.
    """
    reader = RunReader(directory)
    reader.refresh()
    return reader
