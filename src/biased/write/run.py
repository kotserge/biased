"""The writer: a run opened as a context manager, one segment per process lifetime."""

import logging
import os
import shutil
import signal
import threading
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, Self

import yaml

from biased.collect import console as consoles
from biased.collect import provenance, system
from biased.collect.api import Console, Probe, ProvenanceProvider
from biased.collect.settings import collect
from biased.core.clock import now_iso
from biased.core.ids import host_name, new_id
from biased.core.io import (
    append_jsonl,
    read_json,
    read_jsonl,
    read_segments,
    write_json,
    write_text,
)
from biased.core.layout import RunLayout, layout, root_dir
from biased.core.rules import (
    Direction,
    State,
    plain_value,
    resume_steps,
    summarize,
    update_summary,
    visible,
)
from biased.core.schema import FileRecord, MetricRecord, Parent, Status, Summary
from biased.write.settings import writer

logger = logging.getLogger(__name__)


def _env_rank(name: str) -> int:
    return int(os.environ.get(name, "0"))


def _restore_env(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


class Run:
    """One run, opened with ``with``; opening an existing id resumes it as a new segment.

    Only global rank 0 writes the run; every rank writes its log, and each host's local rank 0
    its system metrics. On other ranks :meth:`log` and :meth:`store` do nothing.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.
    run_id : str | None
        The run to create or resume; ``None`` reads the ``[layout]`` ``run_id_env`` variable,
        else takes a new id. A rank other than 0 must get its id from one of the two.
    kind : str
        What the run does, such as ``train``; fixed when the run is created.
    parents : Sequence[Parent]
        The runs this run builds on; fixed when the run is created.
    tags : Sequence[str]
        Free labels; fixed when the run is created.
    config : Mapping[str, Any] | None
        This segment's resolved config, a nested mapping of YAML-safe values.
    directions : Mapping[str, str] | None
        Metric name to ``"min"`` or ``"max"``, which decides its best value in the summary;
        fixed when the run is created.
    resumed_from : int
        On resume, the step of the loaded checkpoint; every earlier record with a larger step is
        hidden. Ignored for a new run.
    rank : int | None
        This process's global rank; ``None`` reads ``RANK``.
    local_rank : int | None
        This process's rank on its host; ``None`` reads ``LOCAL_RANK``.
    provenance : Mapping[str, ProvenanceProvider] | None
        Name to provider, recorded per segment; ``None`` takes ``[collect]`` ``provenance``.
    probes : Mapping[str, Probe] | None
        Name to system probe, not opened yet; ``None`` takes ``[collect]`` ``probes``.
    console : Console | None
        The capture of this rank's console, not started yet; ``None`` takes ``[collect]``
        ``console``.

    Raises
    ------
    ValueError
        On a rank other than 0 without an id.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        run_id: str | None = None,
        kind: str = "train",
        parents: Sequence[Parent] = (),
        tags: Sequence[str] = (),
        config: Mapping[str, Any] | None = None,
        directions: Mapping[str, str] | None = None,
        resumed_from: int = 0,
        rank: int | None = None,
        local_rank: int | None = None,
        provenance: Mapping[str, ProvenanceProvider] | None = None,
        probes: Mapping[str, Probe] | None = None,
        console: Console | None = None,
    ) -> None:
        self.rank = _env_rank("RANK") if rank is None else rank
        self.local_rank = _env_rank("LOCAL_RANK") if local_rank is None else local_rank
        resolved = run_id or os.environ.get(layout().run_id_env)
        if resolved is None and self.rank != 0:
            raise ValueError(f"rank {self.rank} needs a run id (run_id= or ${layout().run_id_env})")
        self.id: str = resolved or new_id()
        self.dir = root_dir(root) / self.id
        self.layout = RunLayout(self.dir)
        self.segment = -1
        self.host = host_name()

        self.kind = kind
        self._parents = list(parents)
        self._tags = list(tags)
        self._config = dict(config or {})
        self._directions = {name: str(Direction(d)) for name, d in (directions or {}).items()}
        self._resumed_from = resumed_from
        self._provenance = provenance
        self._probes = probes
        self._console = console

        self._buffer: list[MetricRecord] = []
        self._summary: Summary = {}
        self._summary_dirty = False
        self._step: int | None = None
        self._status: Status | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._signal: int | None = None
        self._stack: ExitStack | None = None

    @property
    def is_writer(self) -> bool:
        """Whether this process writes the run (global rank 0)."""
        return self.rank == 0

    @property
    def step(self) -> int:
        """The segment's last logged step, else the step it resumed from."""
        return self._step if self._step is not None else self._resumed_from

    # __ Lifecycle _______

    def __enter__(self) -> Self:
        self.layout.logs.mkdir(parents=True, exist_ok=True)
        self.layout.system.mkdir(exist_ok=True)
        with ExitStack() as stack:
            # Unwound in reverse, also when a later step fails: the status before the log closes
            self._handle_sigterm(stack)
            stack.enter_context(self._capturing())
            if self.is_writer:
                self._export_id(stack)
                stack.enter_context(self._writing())
            if self.local_rank == 0:
                probes = system.probes() if self._probes is None else self._probes
                interval = collect().system_interval
                sampler = system.Sampler(self.layout.system_stream(self.host), probes, interval)
                sampler.start()
                stack.callback(sampler.stop)
            self._stack = stack.pop_all()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        assert self._stack is not None
        self._stack.__exit__(exc_type, exc, tb)

    def _outcome(self, exc: BaseException | None) -> tuple[State, str | None, str | None]:
        """The final state, its reason and the traceback of a failure.

        A received signal wins over the exception it raised.

        Parameters
        ----------
        exc : BaseException | None
            What ended the ``with`` block; ``None`` for a normal exit.

        Returns
        -------
        State
            ``finished``, ``interrupted`` or ``failed``.
        str | None
            The signal name, ``KeyboardInterrupt`` or the exception; ``None`` when finished.
        str | None
            The formatted traceback, only when failed.
        """
        if self._signal is not None:
            return State.INTERRUPTED, signal.Signals(self._signal).name, None
        if exc is None or (isinstance(exc, SystemExit) and exc.code in (0, None)):
            return State.FINISHED, None, None
        if isinstance(exc, KeyboardInterrupt):
            return State.INTERRUPTED, "KeyboardInterrupt", None
        text = "".join(traceback.format_exception(exc))
        return State.FAILED, f"{type(exc).__name__}: {exc}", text

    @contextmanager
    def _capturing(self) -> Generator[None]:
        """Tee the console into this rank's log; a failure's traceback goes into the log too.

        Yields
        ------
        None
            While the console is captured.

        Raises
        ------
        BaseException
            Whatever the ``with`` block raised, once the log is closed.
        """
        capture = consoles.console() if self._console is None else self._console
        capture.start(
            self.layout.log(self.host, self.rank), layout().marker(now_iso(), os.getpid())
        )
        error: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            _, _, text = self._outcome(error)
            capture.stop(text)

    @contextmanager
    def _writing(self) -> Generator[None]:
        """Open the segment and flush in the background; write the final status at the end.

        Yields
        ------
        None
            While the flush thread runs.

        Raises
        ------
        BaseException
            Whatever the ``with`` block raised, once the final status is written.
        """
        self._open_segment()
        flusher = threading.Thread(target=self._flush_loop, name="biased-flush", daemon=True)
        flusher.start()
        error: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._stop.set()
            flusher.join()
            self._flush()
            status = self._status
            assert status is not None
            state, reason, text = self._outcome(error)
            status["state"], status["ended"] = state, now_iso()
            status["reason"], status["traceback"] = reason, text
            self._write_status()

    def _export_id(self, stack: ExitStack) -> None:
        """Set the run id variable for child processes until ``stack`` unwinds.

        Parameters
        ----------
        stack : ExitStack
            Unwinding it restores the previous value, or unsets the variable.
        """
        name = layout().run_id_env
        previous = os.environ.get(name)
        os.environ[name] = self.id
        stack.callback(_restore_env, name, previous)

    def _handle_sigterm(self, stack: ExitStack) -> None:
        """Turn SIGTERM into an interrupted run until ``stack`` unwinds; main thread only.

        Parameters
        ----------
        stack : ExitStack
            Unwinding it restores the previous handler.
        """
        if threading.current_thread() is not threading.main_thread():
            return
        previous = signal.signal(signal.SIGTERM, self._on_signal)
        stack.callback(signal.signal, signal.SIGTERM, previous or signal.SIG_DFL)

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        self._signal = signum
        raise SystemExit(128 + signum)

    def _open_segment(self) -> None:
        """Create the run or the next segment of it."""
        run_json = read_json(self.layout.run)
        if run_json is None:
            self._create()
        else:
            self.kind, self._directions = run_json["kind"], run_json["directions"]
        self.segment = len(read_segments(self.layout))
        resumed_from = None if self.segment == 0 else self._resumed_from
        started = now_iso()
        self._write_segment(resumed_from, started)
        self._rebuild_summary()
        self._status = {
            "state": State.RUNNING,
            "segment": self.segment,
            "host": self.host,
            "pid": os.getpid(),
            "started": started,
            "ended": None,
            "reason": None,
            "traceback": None,
            "heartbeat": time.time(),
            "heartbeat_interval": writer().heartbeat_interval,
        }
        self._write_status()

    def _create(self) -> None:
        write_json(
            self.layout.run,
            {
                "format": layout().version,
                "id": self.id,
                "kind": self.kind,
                "created": now_iso(),
                "parents": [asdict(parent) for parent in self._parents],
                "tags": self._tags,
                "directions": self._directions,
            },
        )

    def _write_segment(self, resumed_from: int | None, started: str) -> None:
        """Write ``segments/<n>/``: segment.json, config.yaml and each provider's files.

        Parameters
        ----------
        resumed_from : int | None
            The step of the loaded checkpoint; ``None`` for segment 0.
        started : str
            The segment start, ISO 8601 UTC.
        """
        self.layout.segment_dir(self.segment).mkdir(parents=True, exist_ok=True)
        sources = provenance.providers() if self._provenance is None else self._provenance
        records = provenance.gather(sources, Path.cwd())

        for name, record in records.items():
            for relative, content in record.files.items():
                path = self.layout.provenance_dir(self.segment, name) / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)

        write_text(self.layout.config(self.segment), yaml.safe_dump(self._config, sort_keys=False))
        write_json(
            self.layout.segment(self.segment),
            {
                "segment": self.segment,
                "resumed_from": resumed_from,
                "started": started,
                "provenance": {name: dict(record.values) for name, record in records.items()},
            },
        )

    def _rebuild_summary(self) -> None:
        resumed = resume_steps(read_segments(self.layout))
        records = visible(read_jsonl(self.layout.metrics), resumed)
        self._summary = summarize(records, self._directions)
        write_json(self.layout.summary, self._summary)

    # __ Writes _______

    def _write_status(self) -> None:
        assert self._status is not None
        self._status["heartbeat"] = time.time()
        write_json(self.layout.status, self._status)

    def _flush(self) -> None:
        """Append buffered metrics and replace summary.json if it changed."""
        with self._lock:
            records, self._buffer = self._buffer, []
            summary = self._summary if self._summary_dirty else None
            self._summary_dirty = False
            append_jsonl(self.layout.metrics, records)
            if summary is not None:
                write_json(self.layout.summary, summary)

    def _flush_loop(self) -> None:
        last_heartbeat = time.monotonic()
        while not self._stop.wait(writer().flush_interval):
            try:
                self._flush()
                if time.monotonic() - last_heartbeat >= writer().heartbeat_interval:
                    self._write_status()
                    last_heartbeat = time.monotonic()
            # Any failure is logged and retried, so the heartbeat outlives it
            except Exception:
                logger.exception("biased: cannot write run %s", self.id)

    # __ Public API _______

    def log(self, values: Mapping[str, Any], *, step: int) -> None:
        """Record scalar ``values`` at ``step``; buffered, written by the flush thread.

        Further x-axes (epoch, samples) are plain entries of ``values``.

        Parameters
        ----------
        values : Mapping[str, Any]
            Metric name to a real number or a scalar exposing ``item()``; non-finite values are
            recorded as ``null``.
        step : int
            Completed updates; at least the segment's last logged step.

        Raises
        ------
        ValueError
            When ``step`` is below the segment's last logged step.
        """
        if not self.is_writer:
            return
        if self._step is not None and step < self._step:
            raise ValueError(f"step {step} is below the last logged step {self._step}")
        record: MetricRecord = {
            "segment": self.segment,
            "step": step,
            "time": time.time(),
            "values": {name: plain_value(value) for name, value in values.items()},
        }
        with self._lock:
            self._step = step
            self._buffer.append(record)
            update_summary(self._summary, record, self._directions)
            self._summary_dirty = True

    def staging(self, name: str) -> Path:
        """A path under the run directory, the same on every rank, to write a file to store.

        Parameters
        ----------
        name : str
            A file or directory name.

        Returns
        -------
        Path
            In the staging directory, which exists; the path itself is not created.
        """
        directory = self.layout.staging
        directory.mkdir(parents=True, exist_ok=True)
        return directory / name

    def store(
        self,
        source: str | os.PathLike[str],
        kind: str,
        *,
        name: str | None = None,
        step: int | None = None,
        move: bool = False,
    ) -> str | None:
        """Store a file or directory with the run under ``kind``; it is complete or absent.

        Parameters
        ----------
        source : str | os.PathLike[str]
            The file or directory.
        kind : str
            ``checkpoint``, ``artifact``, ...
        name : str | None
            Its name in the run; defaults to the source's.
        step : int | None
            The step it belongs to; defaults to :attr:`step`.
        move : bool
            Move instead of copy; ``source`` must not be used afterwards.

        Returns
        -------
        str | None
            The stored path relative to the run directory; ``None`` on ranks other than 0.

        Raises
        ------
        FileExistsError
            When this segment already stored ``name`` under ``kind`` at that step.
        """
        if not self.is_writer:
            return None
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
        self._flush()
        record: FileRecord = {
            "segment": self.segment,
            "step": step,
            "time": time.time(),
            "kind": kind,
            "path": str(relative),
        }
        with self._lock:
            append_jsonl(self.layout.files, [record])
        return str(relative)
