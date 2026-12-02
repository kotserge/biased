"""The writer: a run opened as a context manager, one segment per process lifetime."""

import logging
import os
import shutil
import signal
import threading
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, Self

import yaml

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
from biased.core.layout import (
    CONFIG_YAML,
    FILES_DIR,
    FILES_JSONL,
    FORMAT,
    LOCK_DIR,
    LOG_MARKER,
    LOGS_DIR,
    METRICS_JSONL,
    RUN_ID_ENV,
    RUN_JSON,
    SEGMENT_JSON,
    SEGMENTS_DIR,
    SOURCE_PATCH,
    STAGING_DIR,
    STATUS_JSON,
    SUMMARY_JSON,
    SYSTEM_DIR,
    log_name,
    root_dir,
)
from biased.core.rules import (
    HEARTBEAT_INTERVAL,
    Direction,
    State,
    plain_value,
    summarize,
    update_summary,
    visible,
)
from biased.write import provenance
from biased.write.capture import Capture
from biased.write.system import Sampler

logger = logging.getLogger(__name__)

# Seconds between flushes of buffered metrics and summary.json
FLUSH_INTERVAL = 2.0


@dataclass(frozen=True)
class Parent:
    """A run this run builds on, and the file loaded from it (relative to its run directory)."""

    id: str
    file: str | None = None


def _env_rank(name: str) -> int:
    return int(os.environ.get(name, "0"))


class Run:
    """One run, opened with ``with``; opening an existing id resumes it as a new segment.

    Only global rank 0 writes the run; every rank writes its log, and each host's local rank 0
    its system metrics. On other ranks :meth:`log` and :meth:`store` do nothing.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` means ``$BIASED_ROOT``, else ``./runs``.
    id : str | None
        The run to create or resume; ``None`` means ``$BIASED_RUN_ID``, else a new id. A rank
        other than 0 must get its id from one of the two.
    kind, parents, group, tags, directions
        Fixed when the run is created and ignored on resume. ``directions`` maps metric names to
        ``"min"`` or ``"max"``, which decides their best value in the summary.
    config : Mapping[str, Any] | None
        This segment's resolved config, a nested mapping of YAML-safe values.
    resumed_from : int
        On resume, the step of the loaded checkpoint; every earlier record with a larger step is
        hidden. Ignored for a new run.
    rank, local_rank : int | None
        This process's global and per-host rank; ``None`` reads ``RANK`` and ``LOCAL_RANK``.

    Raises
    ------
    ValueError
        On a rank other than 0 without an id.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        id: str | None = None,
        kind: str = "train",
        parents: Sequence[Parent] = (),
        group: str = "",
        tags: Sequence[str] = (),
        config: Mapping[str, Any] | None = None,
        directions: Mapping[str, str] | None = None,
        resumed_from: int = 0,
        rank: int | None = None,
        local_rank: int | None = None,
    ) -> None:
        self.rank = _env_rank("RANK") if rank is None else rank
        self.local_rank = _env_rank("LOCAL_RANK") if local_rank is None else local_rank
        resolved = id or os.environ.get(RUN_ID_ENV)
        if resolved is None and self.rank != 0:
            raise ValueError(f"rank {self.rank} needs a run id (id= or ${RUN_ID_ENV})")
        self.id: str = resolved or new_id()
        self.dir = root_dir(root) / self.id
        self.segment = -1
        self.host = host_name()

        self.kind = kind
        self._parents = list(parents)
        self._group = group
        self._tags = list(tags)
        self._config = dict(config or {})
        self._directions = {name: str(Direction(d)) for name, d in (directions or {}).items()}
        self._resumed_from = resumed_from

        self._buffer: list[dict[str, Any]] = []
        self._summary: dict[str, dict[str, Any]] = {}
        self._summary_dirty = False
        self._step: int | None = None
        self._status: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._flusher: threading.Thread | None = None
        self._capture: Capture | None = None
        self._sampler: Sampler | None = None
        self._signal: int | None = None
        self._previous_handler: Any = None
        self._handler_installed = False
        self._previous_env: str | None = None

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
        (self.dir / LOGS_DIR).mkdir(parents=True, exist_ok=True)
        (self.dir / SYSTEM_DIR).mkdir(exist_ok=True)
        if self.is_writer:
            self._open_segment()
            self._previous_env = os.environ.get(RUN_ID_ENV)
            os.environ[RUN_ID_ENV] = self.id
        self._start_capture()
        if self.local_rank == 0:
            self._sampler = Sampler(self.dir / SYSTEM_DIR / f"{self.host}.jsonl")
            self._sampler.start()
        self._install_signal_handler()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        state, reason = self._exit_state(exc)
        text = "".join(traceback.format_exception(exc)) if state is State.FAILED and exc else None

        if self.is_writer:
            self._stop.set()
            assert self._flusher is not None
            self._flusher.join()
            self._flush()
            self._write_status(state=state, ended=now_iso(), reason=reason, traceback=text)
            self._restore_env()
        if self._sampler is not None:
            self._sampler.stop()
        self._stop_capture(text)
        self._restore_signal_handler()

    def _exit_state(self, exc: BaseException | None) -> tuple[State, str | None]:
        """The final state and its reason; a received signal wins over the exception it raised."""
        if self._signal is not None:
            return State.INTERRUPTED, signal.Signals(self._signal).name
        if exc is None:
            return State.FINISHED, None
        if isinstance(exc, KeyboardInterrupt):
            return State.INTERRUPTED, "KeyboardInterrupt"
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            return State.FINISHED, None
        return State.FAILED, f"{type(exc).__name__}: {exc}"

    def _open_segment(self) -> None:
        """Create the run or the next segment of it, then start the flush thread."""
        run_json = read_json(self.dir / RUN_JSON)
        if run_json is None:
            self._create()
        else:
            self.kind, self._directions = run_json["kind"], run_json["directions"]
        self.segment = len(read_segments(self.dir))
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
        }
        self._write_status()
        self._flusher = threading.Thread(target=self._flush_loop, name="biased-flush", daemon=True)
        self._flusher.start()

    def _create(self) -> None:
        write_json(
            self.dir / RUN_JSON,
            {
                "format": FORMAT,
                "id": self.id,
                "kind": self.kind,
                "created": now_iso(),
                "parents": [asdict(parent) for parent in self._parents],
                "group": self._group,
                "tags": self._tags,
                "directions": self._directions,
            },
        )

    def _write_segment(self, resumed_from: int | None, started: str) -> None:
        """Write ``segments/<n>/``: segment.json, config.yaml, source.patch and lock/."""
        directory = self.dir / SEGMENTS_DIR / str(self.segment)
        directory.mkdir(parents=True, exist_ok=True)
        cwd = Path.cwd()
        git_root = provenance.git_root(cwd)

        # Provenance of the work tree and environment
        git = provenance.git_state(git_root) if git_root else None
        if git_root is not None:
            write_text(directory / SOURCE_PATCH, provenance.source_patch(git_root))
        locks = provenance.lock_files(cwd, git_root)
        if locks:
            (directory / LOCK_DIR).mkdir(exist_ok=True)
        for path in locks:
            shutil.copy2(path, directory / LOCK_DIR / path.name)

        write_text(directory / CONFIG_YAML, yaml.safe_dump(self._config, sort_keys=False))
        write_json(
            directory / SEGMENT_JSON,
            {
                "segment": self.segment,
                "resumed_from": resumed_from,
                "started": started,
                "process": provenance.process(),
                "git": git,
                "packages": provenance.packages(),
            },
        )

    def _rebuild_summary(self) -> None:
        resumed = [segment["resumed_from"] for segment in read_segments(self.dir)]
        records = visible(read_jsonl(self.dir / METRICS_JSONL), resumed)
        self._summary = summarize(records, self._directions)
        write_json(self.dir / SUMMARY_JSON, self._summary)

    def _start_capture(self) -> None:
        marker = LOG_MARKER.format(started=now_iso(), pid=os.getpid())
        self._capture = Capture(self.dir / LOGS_DIR / log_name(self.host, self.rank))
        self._capture.start(marker)

    def _stop_capture(self, text: str | None) -> None:
        assert self._capture is not None
        self._capture.stop()
        if text is not None:
            self._capture.append(text)
        self._capture.close()

    def _install_signal_handler(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        self._previous_handler = signal.signal(signal.SIGTERM, self._on_signal)
        self._handler_installed = True

    def _restore_signal_handler(self) -> None:
        if self._handler_installed:
            signal.signal(signal.SIGTERM, self._previous_handler or signal.SIG_DFL)

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        self._signal = signum
        raise SystemExit(128 + signum)

    def _restore_env(self) -> None:
        if self._previous_env is None:
            os.environ.pop(RUN_ID_ENV, None)
        else:
            os.environ[RUN_ID_ENV] = self._previous_env

    # __ Writes _______

    def _write_status(self, **changes: Any) -> None:
        self._status |= changes
        self._status["heartbeat"] = time.time()
        write_json(self.dir / STATUS_JSON, self._status)

    def _flush(self) -> None:
        """Append buffered metrics and replace summary.json if it changed."""
        with self._lock:
            records, self._buffer = self._buffer, []
            summary = self._summary if self._summary_dirty else None
            self._summary_dirty = False
            append_jsonl(self.dir / METRICS_JSONL, records)
            if summary is not None:
                write_json(self.dir / SUMMARY_JSON, summary)

    def _flush_loop(self) -> None:
        last_heartbeat = time.monotonic()
        while not self._stop.wait(FLUSH_INTERVAL):
            try:
                self._flush()
                if time.monotonic() - last_heartbeat >= HEARTBEAT_INTERVAL:
                    self._write_status()
                    last_heartbeat = time.monotonic()
            except OSError:
                logger.exception("biased: cannot write run %s", self.id)

    # __ Public API _______

    def log(self, values: Mapping[str, Any], *, step: int) -> None:
        """Record scalar ``values`` at ``step``; buffered, written by the flush thread.

        Further x-axes (epoch, samples) are plain entries of ``values``.

        Raises
        ------
        ValueError
            When ``step`` is below the segment's last logged step.
        """
        if not self.is_writer:
            return
        if self._step is not None and step < self._step:
            raise ValueError(f"step {step} is below the last logged step {self._step}")
        record = {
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
        """A path under the run directory, the same on every rank, to write a file to store."""
        directory = self.dir / STAGING_DIR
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
        relative = Path(FILES_DIR, kind, str(self.segment), str(step), name or source.name)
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
        record = {
            "segment": self.segment,
            "step": step,
            "time": time.time(),
            "kind": kind,
            "path": str(relative),
        }
        with self._lock:
            append_jsonl(self.dir / FILES_JSONL, [record])
        return str(relative)
