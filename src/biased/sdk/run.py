"""Writing a run: :func:`start` opens one as a context manager, one segment per process lifetime.

The process policy around :class:`~biased.store.writer.RunWriter`: ranks, the run id of child
processes, SIGTERM and the stop signal, the final state of an exception, a background flush and
heartbeat, and the collectors of :mod:`biased.collect`.
"""

import logging
import os
import signal
import threading
import time
import traceback
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any, Self

from biased.collect import console as consoles
from biased.collect import provenance, system
from biased.collect.api import Console, Probe, ProvenanceProvider
from biased.collect.settings import collect
from biased.core.clock import now_iso
from biased.core.ids import host_name, new_id
from biased.core.layout import layout, root_dir
from biased.core.rules import Direction, FileKind, Keep, State
from biased.core.schema import At, Parent
from biased.sdk.settings import sdk
from biased.store.resume import resolve_parents, resume_point
from biased.store.settings import store
from biased.store.writer import RunWriter, make_run_dir

logger = logging.getLogger(__name__)


def _env_rank(name: str) -> int:
    return int(os.environ.get(name, "0"))


def _restore_env(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


class Run:
    """One run, opened with ``with``; :func:`start` makes one.

    Only global rank 0 writes the run; every rank writes its log, and each host's local rank 0
    its system metrics. On other ranks :meth:`log` and the ``save_*`` methods do nothing.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        The directory of run directories; ``None`` as for :func:`~biased.core.layout.root_dir`.
    run_id : str | None
        The run to create or resume; ``None`` reads the ``[layout]`` ``run_id_env`` variable,
        else takes a new id. A rank other than 0 must get its id from one of the two.
    kind : str
        What the run does, such as ``train``; fixed when the run is created.
    parents : Sequence[str | Parent]
        The runs a new run builds on: ids or unique parts of them, which hand on their latest
        checkpoint, or :class:`~biased.core.schema.Parent` with ``at``; fixed when the run is
        created.
    tags : Sequence[str]
        Free labels; fixed when the run is created.
    config : Mapping[str, Any] | None
        This segment's resolved config, a nested mapping of YAML-safe values.
    directions : Mapping[str, str] | None
        Metric name to ``"min"`` or ``"max"``, which decides its best value in the summary and
        the best checkpoint; fixed when the run is created.
    resume : At
        For an existing run, the checkpoint to continue from; records after its step are
        hidden. Without checkpoints, ``"latest"`` continues from step 0.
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
        On a rank other than 0 without an id, or for a ``resume`` or ``at`` that is not a
        selector.
    LookupError
        When ``resume`` or a parent's ``at`` selects no checkpoint, or a parent's id matches no
        run or several.
    FileNotFoundError
        With parents, when ``root`` does not exist.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        run_id: str | None = None,
        kind: str = "train",
        parents: Sequence[str | Parent] = (),
        tags: Sequence[str] = (),
        config: Mapping[str, Any] | None = None,
        directions: Mapping[str, str] | None = None,
        resume: At = "latest",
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
        self.host = host_name()
        self.writer = RunWriter(self.dir, self.id)
        self.layout = self.writer.layout

        self.kind = kind
        self._parents = resolve_parents(root_dir(root), parents)
        self._tags = list(tags)
        self._config = dict(config or {})
        self._directions = {name: str(Direction(d)) for name, d in (directions or {}).items()}
        point = resume_point(root_dir(root), self.id, resume)
        self._resumed_from = point["step"] if point else 0
        self._resume_checkpoint = self.dir.absolute() / point["path"] if point else None
        self._provenance = provenance
        self._probes = probes
        self._console = console

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._signal: int | None = None
        self._stop_signal: int | None = None
        self._stack: ExitStack | None = None

    @property
    def is_writer(self) -> bool:
        """Whether this process writes the run (global rank 0)."""
        return self.rank == 0

    @property
    def segment(self) -> int:
        """The segment's number, from 0; -1 before ``with`` and on ranks other than 0."""
        return self.writer.segment

    @property
    def step(self) -> int:
        """The segment's last logged step, else the step it resumed from (also before ``with``)."""
        return self.writer.step if self.segment >= 0 else self._resumed_from

    @property
    def stop_requested(self) -> bool:
        """Whether ``[sdk]`` ``stop_signal`` arrived: save a checkpoint and leave the ``with``.

        The run then ends ``interrupted``, with the signal's name as its reason.
        """
        return self._stop_signal is not None

    @property
    def resume_checkpoint(self) -> Path | None:
        """The checkpoint to load to continue; ``None`` for a new run or none to resume from."""
        return self._resume_checkpoint

    @property
    def parents(self) -> dict[str, Path]:
        """Per parent id, the checkpoint it hands on."""
        root = self.dir.absolute().parent
        return {parent: root / parent / file for parent, file in self._parents.items()}

    # __ Lifecycle _______

    def __enter__(self) -> Self:
        make_run_dir(self.dir)
        self.layout.logs.mkdir(exist_ok=True)
        self.layout.system.mkdir(exist_ok=True)
        if self.is_writer:
            # Before the log is touched: another process may still write this run and its log
            self.writer.claim()
        with ExitStack() as stack:
            # Unwound in reverse, also when a later step fails: the status before the log closes
            self._handle_signals(stack)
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

        A received SIGTERM wins over the exception it raised; the stop signal only marks a
        normal exit as interrupted.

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
            if self._stop_signal is not None:
                return State.INTERRUPTED, signal.Signals(self._stop_signal).name, None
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
        sources = provenance.providers() if self._provenance is None else self._provenance
        self.writer.open(
            kind=self.kind,
            parents=self._parents,
            tags=self._tags,
            directions=self._directions,
            config=self._config,
            resumed_from=self._resumed_from,
            provenance=provenance.gather(sources, Path.cwd()),
        )
        self.kind = self.writer.kind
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
            with self._lock:
                self.writer.finish(*self._outcome(error))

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

    def _handle_signals(self, stack: ExitStack) -> None:
        """Until ``stack`` unwinds, handle SIGTERM and the stop signal; main thread only.

        SIGTERM exits at once as an interrupted run; ``[sdk]`` ``stop_signal`` only sets
        :attr:`stop_requested`.

        Parameters
        ----------
        stack : ExitStack
            Unwinding it restores the previous handlers.

        Raises
        ------
        KeyError
            When ``stop_signal`` names no signal.
        """  # noqa: DOC502
        if threading.current_thread() is not threading.main_thread():
            return
        previous = signal.signal(signal.SIGTERM, self._on_sigterm)
        stack.callback(signal.signal, signal.SIGTERM, previous or signal.SIG_DFL)
        stop = signal.Signals[sdk().stop_signal]
        previous = signal.signal(stop, self._on_stop_signal)
        stack.callback(signal.signal, stop, previous or signal.SIG_DFL)

    def _on_sigterm(self, signum: int, frame: FrameType | None) -> None:
        self._signal = signum
        raise SystemExit(128 + signum)

    def _on_stop_signal(self, signum: int, frame: FrameType | None) -> None:
        self._stop_signal = signum

    def _flush_loop(self) -> None:
        last_heartbeat = time.monotonic()
        while not self._stop.wait(sdk().flush_interval):
            try:
                with self._lock:
                    self.writer.flush()
                    if time.monotonic() - last_heartbeat >= store().heartbeat_interval:
                        self.writer.heartbeat()
                        last_heartbeat = time.monotonic()
            # Any failure is logged and retried, so the heartbeat outlives it
            except Exception:
                logger.exception("biased: cannot write run %s", self.id)

    # __ Public API _______

    def log(self, values: Mapping[str, Any], *, step: int) -> None:
        """Record scalar ``values`` at ``step``; buffered, written by the flush thread.

        Further x-axes (epoch, samples) are plain entries of ``values``. Does nothing on ranks
        other than 0.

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
            Outside the ``with`` block.
        ValueError
            When ``step`` is below the segment's last logged step.
        """  # noqa: DOC502
        if not self.is_writer:
            return
        with self._lock:
            self.writer.log(values, step=step)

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
        return self.writer.staging(name)

    def save_checkpoint(
        self,
        source: str | os.PathLike[str],
        *,
        monitor: str | None = None,
        keep: Collection[Keep] | None = None,
        name: str | None = None,
        step: int | None = None,
        move: bool = False,
    ) -> Path | None:
        """Save a checkpoint file or directory with the run; it is complete or absent.

        Then removes the older checkpoints ``keep`` does not retain, except those another run
        names as its parent's; see :meth:`~biased.store.writer.RunWriter.store`.

        Parameters
        ----------
        source : str | os.PathLike[str]
            The file or directory.
        monitor : str | None
            A metric with a direction; its last logged value is recorded with the checkpoint and
            decides ``at="best"``.
        keep : Collection[Keep] | None
            The checkpoints to retain; ``None`` means ``[store]`` ``keep_checkpoints``.
        name : str | None
            Its name in the run; defaults to the source's.
        step : int | None
            The step it belongs to; defaults to :attr:`step`.
        move : bool
            Move instead of copy; ``source`` must not be used afterwards.

        Returns
        -------
        Path | None
            The saved checkpoint; ``None`` on ranks other than 0.

        Raises
        ------
        RuntimeError
            Outside the ``with`` block.
        FileExistsError
            When this segment already saved ``name`` at that step.
        ValueError
            When ``monitor`` has no direction, or ``keep`` is empty.
        """  # noqa: DOC502
        return self._save(
            source,
            FileKind.CHECKPOINT,
            name=name,
            step=step,
            move=move,
            monitor=monitor,
            keep=keep,
        )

    def save_artifact(
        self,
        source: str | os.PathLike[str],
        *,
        name: str | None = None,
        step: int | None = None,
        move: bool = False,
    ) -> Path | None:
        """Save an artifact (a plot, predictions, an export) with the run; all are kept.

        Parameters
        ----------
        source : str | os.PathLike[str]
            The file or directory.
        name : str | None
            Its name in the run, by which it is loaded; defaults to the source's.
        step : int | None
            The step it belongs to; defaults to :attr:`step`.
        move : bool
            Move instead of copy; ``source`` must not be used afterwards.

        Returns
        -------
        Path | None
            The saved artifact; ``None`` on ranks other than 0.

        Raises
        ------
        RuntimeError
            Outside the ``with`` block.
        FileExistsError
            When this segment already saved ``name`` at that step.
        """  # noqa: DOC502
        return self._save(source, FileKind.ARTIFACT, name=name, step=step, move=move)

    def _save(
        self,
        source: str | os.PathLike[str],
        kind: FileKind,
        *,
        name: str | None,
        step: int | None,
        move: bool,
        monitor: str | None = None,
        keep: Collection[Keep] | None = None,
    ) -> Path | None:
        if not self.is_writer:
            return None
        with self._lock:
            relative = self.writer.store(
                source, kind, name=name, step=step, move=move, monitor=monitor, keep=keep
            )
        return self.dir.absolute() / relative


def start(
    root: str | os.PathLike[str] | None = None,
    *,
    run_id: str | None = None,
    kind: str = "train",
    parents: Sequence[str | Parent] = (),
    tags: Sequence[str] = (),
    config: Mapping[str, Any] | None = None,
    directions: Mapping[str, str] | None = None,
    resume: At = "latest",
    rank: int | None = None,
    local_rank: int | None = None,
    provenance: Mapping[str, ProvenanceProvider] | None = None,
    probes: Mapping[str, Probe] | None = None,
    console: Console | None = None,
) -> Run:
    """Create the run ``run_id``, or resume it as a new segment; open it with ``with``.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        As for :class:`Run`.
    run_id : str | None
        As for :class:`Run`.
    kind : str
        As for :class:`Run`.
    parents : Sequence[str | Parent]
        As for :class:`Run`.
    tags : Sequence[str]
        As for :class:`Run`.
    config : Mapping[str, Any] | None
        As for :class:`Run`.
    directions : Mapping[str, str] | None
        As for :class:`Run`.
    resume : At
        As for :class:`Run`.
    rank : int | None
        As for :class:`Run`.
    local_rank : int | None
        As for :class:`Run`.
    provenance : Mapping[str, ProvenanceProvider] | None
        As for :class:`Run`.
    probes : Mapping[str, Probe] | None
        As for :class:`Run`.
    console : Console | None
        As for :class:`Run`.

    Returns
    -------
    Run
        Not open yet.

    Raises
    ------
    ValueError
        As for :class:`Run`.
    LookupError
        As for :class:`Run`.
    """  # noqa: DOC502
    return Run(
        root,
        run_id=run_id,
        kind=kind,
        parents=parents,
        tags=tags,
        config=config,
        directions=directions,
        resume=resume,
        rank=rank,
        local_rank=local_rank,
        provenance=provenance,
        probes=probes,
        console=console,
    )
