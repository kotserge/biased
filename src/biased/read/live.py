"""The live read API: the run index and one run's streams, read incrementally, never written."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

from biased.core.io import Tail, read_json, read_segments
from biased.core.layout import RunLayout
from biased.core.rules import State, names_parent, resume_steps, run_state, visible
from biased.core.schema import FileRecord, MetricRecord, RunMeta, Segment, Status, SystemSample
from biased.read.stored import read_meta, run_dirs

logger = logging.getLogger(__name__)

TERMINAL = (State.FINISHED, State.FAILED, State.INTERRUPTED)
STEP, TIME = "step", "time"


@dataclass
class Entry:
    """One run of the index: ``run.json`` and ``status.json``."""

    dir: Path
    meta: RunMeta
    status: Status | None

    @property
    def id(self) -> str:
        """The run id."""
        return self.meta["id"]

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

    def matches(self, text: str) -> bool:
        """Whether ``text`` occurs, case ignored, in the id, kind or a tag.

        Parameters
        ----------
        text : str
            The filter text; empty matches every run.

        Returns
        -------
        bool
            Whether the run matches.
        """
        meta = self.meta
        haystack = " ".join([meta["id"], meta["kind"], *meta["tags"]])
        return text.lower() in haystack.lower()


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
        self._positions: dict[str, int] = {}

    def refresh(self) -> bool:
        """Read new runs and the status of every run not finished; whether anything changed.

        Returns
        -------
        bool
            Whether a run was added or a status changed.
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
            if entry.status and State(entry.status["state"]) in TERMINAL:
                continue
            status = read_json(RunLayout(entry.dir).status)
            changed |= status != entry.status
            entry.status = status
        return changed

    def position(self, run_id: str) -> int:
        """The place of ``run_id`` in the order the index first read the runs; it never changes.

        Parameters
        ----------
        run_id : str
            A run of :attr:`entries`.

        Returns
        -------
        int
            The position, from 0.
        """
        if run_id not in self._positions:
            self._positions = {name: n for n, name in enumerate(self.entries)}
        return self._positions[run_id]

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


@dataclass
class Streams:
    """One run's segments, metrics, files and system samples, read from the last offsets.

    Parameters
    ----------
    dir : Path
        The run directory.
    """

    dir: Path
    segments: list[Segment] = field(default_factory=list)
    records: list[MetricRecord] = field(default_factory=list)
    files: list[FileRecord] = field(default_factory=list)
    system: dict[str, list[SystemSample]] = field(default_factory=dict)
    _tails: dict[Path, Tail] = field(default_factory=dict)
    _visible: list[MetricRecord] | None = None

    def _tail(self, path: Path) -> Tail:
        if path not in self._tails:
            self._tails[path] = Tail(path)
        return self._tails[path]

    def refresh(self) -> bool:
        """Read what was appended since the last call; whether anything changed.

        A new segment re-applies the resume rule to everything read so far.

        Returns
        -------
        bool
            Whether a segment, metric, file or system sample was read.
        """
        changed = False
        run = RunLayout(self.dir)
        if run.segment(len(self.segments)).exists():
            self.segments = read_segments(run)
            changed = True

        records = self._tail(run.metrics).read_records()
        self.records += records
        files = self._tail(run.files).read_records()
        self.files += files
        changed |= bool(records or files)

        for host, path in run.system_streams().items():
            samples = self._tail(path).read_records()
            self.system.setdefault(host, []).extend(samples)
            changed |= bool(samples)

        if changed:
            self._visible = None
        return changed

    @property
    def resumed_from(self) -> list[int | None]:
        """Per known segment, its resumed-from step."""
        return resume_steps(self.segments)

    def visible(self) -> list[MetricRecord]:
        """The visible metric records.

        Returns
        -------
        list[MetricRecord]
            The records no resume superseded, in order; cached until the next change.
        """
        if self._visible is None:
            self._visible = visible(self.records, self.resumed_from)
        return self._visible

    def metric_names(self) -> list[str]:
        """Every metric name, in order of first appearance.

        Returns
        -------
        list[str]
            The names of the visible records.
        """
        return list(dict.fromkeys(name for r in self.visible() for name in r["values"]))

    def axes(self) -> list[str]:
        """``step``, ``time`` and every metric that never decreases (``epoch``, ``samples``).

        Returns
        -------
        list[str]
            The x-axes; a metric with a ``None`` value is never one.
        """
        last: dict[str, float] = {}
        decreasing: set[str] = set()
        for record in self.visible():
            for name, value in record["values"].items():
                if value is None or (name in last and value < last[name]):
                    decreasing.add(name)
                elif value is not None:
                    last[name] = value
        return [STEP, TIME, *(name for name in last if name not in decreasing)]

    def series(self, name: str, x: str, start: float) -> tuple[list[float], list[float]]:
        """The visible values of ``name`` against ``x``; ``time`` is minutes since ``start``.

        Parameters
        ----------
        name : str
            The metric plotted.
        x : str
            ``step``, ``time`` or a metric name.
        start : float
            Seconds since the epoch that ``time`` counts from.

        Returns
        -------
        tuple[list[float], list[float]]
            The x and y values; records lacking either value are left out.
        """
        xs: list[float] = []
        ys: list[float] = []
        for record in self.visible():
            values = record["values"]
            y = values.get(name)
            if y is None:
                continue
            match x:
                case "step":
                    position = record["step"]
                case "time":
                    position = (record["time"] - start) / 60
                case _:
                    position = values.get(x)
            if position is None:
                continue
            xs.append(position)
            ys.append(y)
        return xs, ys
