"""The Lightning adapter (``biased[lightning]``): logger, checkpoints, resume and parents.

A record's step counts completed optimizer steps (``trainer.global_step``), so a checkpoint
stored at step ``k`` matches the records up to ``k``; Lightning itself logs at ``k - 1``.

Examples
--------
>>> with biased.adapters.lightning.start(root, run_id=run_id, config=config) as session:
...     checkpoint = session.checkpoint(monitor="val/loss")
...     trainer = Trainer(logger=session.logger, callbacks=[checkpoint])
...     trainer.fit(module, ckpt_path=session.resume_checkpoint)
"""

import os
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lightning import LightningModule, Trainer
from lightning.fabric.plugins.environments.slurm import SLURMEnvironment
from lightning.fabric.utilities.rank_zero import rank_zero_only
from lightning.pytorch.callbacks import Checkpoint as LightningCheckpoint
from lightning.pytorch.loggers import Logger as LightningLogger

from biased.core.layout import layout, root_dir
from biased.core.rules import Keep
from biased.core.schema import Parent
from biased.sdk.run import Run
from biased.store.resume import CHECKPOINT, resume_point


def _ranks() -> tuple[int, int]:
    """Global rank as Lightning reads it from the launcher's environment, and the local rank.

    Returns
    -------
    tuple[int, int]
        The global rank, then the rank on this host.
    """
    if SLURMEnvironment.detect():
        local_rank = SLURMEnvironment().local_rank()
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    # Lightning sets `rank` on the decorator at import, from RANK, LOCAL_RANK or SLURM_PROCID
    return getattr(rank_zero_only, "rank", 0), local_rank


class Logger(LightningLogger):
    """Lightning's logger interface over a :class:`~biased.sdk.run.Run`.

    Hyperparameters are not logged: the run records its config per segment.

    Parameters
    ----------
    run : Run
        The open run the metrics go to.
    """

    def __init__(self, run: Run) -> None:
        super().__init__()
        self.run = run

    @property
    def name(self) -> str:
        """The run's kind."""
        return self.run.kind

    @property
    def version(self) -> str:
        """The run id."""
        return self.run.id

    @property
    def save_dir(self) -> None:
        """``None``: Lightning writes nothing into the run directory through the logger."""
        return None

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Log at ``step + 1``, the optimizer steps completed when the values were computed.

        Parameters
        ----------
        metrics : Mapping[str, float]
            Metric name to value.
        step : int | None
            Lightning's step, one below the completed optimizer steps; ``None`` logs at the
            run's last step.
        """
        self.run.log(metrics, step=self.run.step if step is None else step + 1)

    def log_hyperparams(self, params: Any, *args: Any, **kwargs: Any) -> None:
        """Ignored; the config is recorded when the segment opens.

        Parameters
        ----------
        params : Any
            The hyperparameters.
        *args : Any
            Further positional arguments of Lightning's interface.
        **kwargs : Any
            Further keyword arguments of Lightning's interface.
        """


class Checkpoint(LightningCheckpoint):
    """Store a checkpoint every ``every`` optimizer steps, or after each validation of ``monitor``.

    A checkpoint is also stored at the end of training. Every rank must call
    ``trainer.save_checkpoint``; the run's writer stores the file.

    Parameters
    ----------
    run : Run
        The run the checkpoints belong to.
    every : int | None
        Optimizer steps between checkpoints; positive.
    monitor : str | None
        A metric with a direction, logged by validation; a checkpoint follows each validation
        (not the sanity check), so its recorded value is that validation's.
    keep : Collection[Keep] | None
        The checkpoints to retain; ``None`` means ``[store.keep]``.

    Raises
    ------
    ValueError
        When not exactly one of ``every`` and ``monitor`` is given, or ``every`` is not positive.
    """

    def __init__(
        self,
        run: Run,
        every: int | None = None,
        *,
        monitor: str | None = None,
        keep: Collection[Keep] | None = None,
    ) -> None:
        if (every is None) == (monitor is None):
            raise ValueError("give exactly one of every and monitor")
        if every is not None and every <= 0:
            raise ValueError(f"every must be positive, got {every}")
        self.run = run
        self.every = every
        self.monitor = monitor
        self.keep = keep
        self._last = -1

    def _save(self, trainer: Trainer) -> None:
        step = trainer.global_step
        if step == self._last:
            return
        name = f"step-{step}.ckpt"
        path = self.run.staging(name)
        trainer.save_checkpoint(path)
        self.run.store(
            path, CHECKPOINT, name=name, step=step, move=True, monitor=self.monitor, keep=self.keep
        )
        self._last = step

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Store at every multiple of ``every``, when given.

        Parameters
        ----------
        trainer : Trainer
            The trainer; its ``global_step`` counts completed optimizer steps.
        pl_module : LightningModule
            The module trained; unused.
        outputs : Any
            The training step's output; unused.
        batch : Any
            The batch; unused.
        batch_idx : int
            The batch's index in the epoch; unused.
        """
        if self.every is not None and trainer.global_step % self.every == 0:
            self._save(trainer)

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Store after a validation, when ``monitor`` is given; its metrics are logged by now.

        Parameters
        ----------
        trainer : Trainer
            The trainer; its ``global_step`` counts completed optimizer steps.
        pl_module : LightningModule
            The module trained; unused.
        """
        if self.monitor is not None and not trainer.sanity_checking:
            self._save(trainer)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Store the final weights unless just stored.

        Parameters
        ----------
        trainer : Trainer
            The trainer; its ``global_step`` counts completed optimizer steps.
        pl_module : LightningModule
            The module trained; unused.
        """
        self._save(trainer)


@dataclass
class Session:
    """An open run and what the caller loads into Lightning.

    Attributes
    ----------
    run : Run
        The open run.
    logger : Logger
        Pass to the ``Trainer``.
    resume_checkpoint : Path | None
        ``trainer.fit(ckpt_path=...)`` on resume; ``None`` for a new run or without checkpoints.
    parent_checkpoints : dict[str, Path]
        Per parent id, the checkpoint loaded from it; combining them is up to the caller.
    """

    run: Run
    logger: Logger
    resume_checkpoint: Path | None = None
    parent_checkpoints: dict[str, Path] = field(default_factory=dict)

    def checkpoint(
        self,
        every: int | None = None,
        *,
        monitor: str | None = None,
        keep: Collection[Keep] | None = None,
    ) -> Checkpoint:
        """A callback storing checkpoints; see :class:`Checkpoint`.

        Parameters
        ----------
        every : int | None
            Optimizer steps between checkpoints; positive.
        monitor : str | None
            A metric with a direction; a checkpoint follows each validation instead.
        keep : Collection[Keep] | None
            The checkpoints to retain; ``None`` means ``[store.keep]``.

        Returns
        -------
        Checkpoint
            Pass to the ``Trainer``'s ``callbacks``.

        Raises
        ------
        ValueError
            When not exactly one of ``every`` and ``monitor`` is given, or ``every`` is not
            positive.
        """  # noqa: DOC502
        return Checkpoint(self.run, every, monitor=monitor, keep=keep)


@contextmanager
def start(
    root: str | os.PathLike[str] | None = None,
    *,
    run_id: str | None = None,
    kind: str = "train",
    config: Mapping[str, Any] | None = None,
    parents: Sequence[str | Parent] = (),
    resume_from: str | None = None,
    tags: Sequence[str] = (),
    directions: Mapping[str, str] | None = None,
) -> Generator[Session]:
    """Open a run for a Lightning entry point, resuming it when ``run_id`` exists.

    Parameters
    ----------
    root : str | os.PathLike[str] | None
        As for :class:`~biased.sdk.run.Run`.
    run_id : str | None
        As for :class:`~biased.sdk.run.Run`, the run id variable included.
    kind : str
        As for :class:`~biased.sdk.run.Run`.
    config : Mapping[str, Any] | None
        As for :class:`~biased.sdk.run.Run`.
    parents : Sequence[str | Parent]
        Parent run ids, or :class:`~biased.core.schema.Parent` to name the file to load; a bare
        id loads the parent's latest checkpoint.
    resume_from : str | None
        On resume, the checkpoint to load (its path in the run, as in ``files.jsonl``); by
        default the latest.
    tags : Sequence[str]
        As for :class:`~biased.sdk.run.Run`.
    directions : Mapping[str, str] | None
        As for :class:`~biased.sdk.run.Run`.

    Yields
    ------
    Session
        The open run; it closes when the ``with`` block ends.

    Raises
    ------
    LookupError
        When a named checkpoint does not exist, or a parent has no checkpoint.
    """  # noqa: DOC502
    rank, local_rank = _ranks()
    root_path = root_dir(root)
    run_id = run_id or os.environ.get(layout().run_id_env)
    resume = resume_point(root_path, run_id, path=resume_from, kind=CHECKPOINT)
    run = Run(
        root_path,
        run_id=run_id,
        kind=kind,
        parents=parents,
        tags=tags,
        config=config,
        directions=directions,
        resumed_from=resume["step"] if resume else 0,
        rank=rank,
        local_rank=local_rank,
    )
    with run:
        yield Session(
            run=run,
            logger=Logger(run),
            resume_checkpoint=run.dir / resume["path"] if resume else None,
            parent_checkpoints={p.id: root_path / p.id / str(p.file) for p in run.parents},
        )
