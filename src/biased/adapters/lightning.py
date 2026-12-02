"""The Lightning adapter (``biased[lightning]``): logger, checkpoints, resume and parents.

A record's step counts completed optimizer steps (``trainer.global_step``), so a checkpoint
stored at step ``k`` matches the records up to ``k``; Lightning itself logs at ``k - 1``.

Examples
--------
>>> with biased.adapters.lightning.start(root, id=run_id, config=config) as session:
...     trainer = Trainer(logger=session.logger, callbacks=[session.checkpoint(every=1000)])
...     trainer.fit(module, ckpt_path=session.resume_checkpoint)
"""

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lightning import LightningModule, Trainer
from lightning.fabric.plugins.environments.slurm import SLURMEnvironment
from lightning.fabric.utilities.rank_zero import rank_zero_only
from lightning.pytorch.callbacks import Checkpoint as LightningCheckpoint
from lightning.pytorch.loggers import Logger as LightningLogger

from biased.core.layout import RunLayout, layout, root_dir
from biased.core.schema import Parent
from biased.read.stored import StoredRun
from biased.write.run import Run

CHECKPOINT = "checkpoint"


def _ranks() -> tuple[int, int]:
    """Global rank as Lightning reads it from the launcher's environment, and the local rank."""
    if SLURMEnvironment.detect():
        local_rank = SLURMEnvironment().local_rank()
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    # Lightning sets `rank` on the decorator at import, from RANK, LOCAL_RANK or SLURM_PROCID
    return getattr(rank_zero_only, "rank", 0), local_rank


def _checkpoint(run_dir: Path, file: str | None) -> tuple[str, int] | None:
    """The checkpoint ``file`` of a run (its latest when ``None``) and its step.

    Raises
    ------
    LookupError
        When ``file`` is not a visible checkpoint of the run.
    """
    stored = StoredRun(run_dir)
    if file is None:
        record = stored.latest_file(CHECKPOINT)
        return (record["path"], record["step"]) if record else None
    for record in stored.files(CHECKPOINT):
        if record["path"] == file:
            return file, record["step"]
    raise LookupError(f"{run_dir.name} has no checkpoint {file}")


class Logger(LightningLogger):
    """Lightning's logger interface over a :class:`~biased.write.run.Run`.

    Hyperparameters are not logged: the run records its config per segment.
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
        """Log at ``step + 1``, the optimizer steps completed when the values were computed."""
        self.run.log(metrics, step=self.run.step if step is None else step + 1)

    def log_hyperparams(self, params: Any, *args: Any, **kwargs: Any) -> None:
        """Ignored; the config is recorded when the segment opens."""


class Checkpoint(LightningCheckpoint):
    """Store a checkpoint every ``every`` optimizer steps and at the end of training.

    Every rank must call ``trainer.save_checkpoint``; the run's writer stores the file.

    Parameters
    ----------
    run : Run
        The run the checkpoints belong to.
    every : int
        Optimizer steps between checkpoints; positive.
    """

    def __init__(self, run: Run, every: int) -> None:
        if every <= 0:
            raise ValueError(f"every must be positive, got {every}")
        self.run = run
        self.every = every
        self._last = -1

    def _save(self, trainer: Trainer) -> None:
        step = trainer.global_step
        if step == self._last:
            return
        name = f"step-{step}.ckpt"
        path = self.run.staging(name)
        trainer.save_checkpoint(path)
        self.run.store(path, CHECKPOINT, name=name, step=step, move=True)
        self._last = step

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Store at every multiple of ``every``."""
        if trainer.global_step % self.every == 0:
            self._save(trainer)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Store the final weights unless just stored."""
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

    def checkpoint(self, every: int) -> Checkpoint:
        """A callback storing a checkpoint every ``every`` optimizer steps."""
        return Checkpoint(self.run, every)


@contextmanager
def start(
    root: str | os.PathLike[str] | None = None,
    *,
    id: str | None = None,
    kind: str = "train",
    config: Mapping[str, Any] | None = None,
    parents: Sequence[str | Parent] = (),
    resume_from: str | None = None,
    **run_kwargs: Any,
) -> Iterator[Session]:
    """Open a run for a Lightning entry point, resuming it when ``id`` exists.

    Parameters
    ----------
    root, id, kind, config
        As for :class:`~biased.write.run.Run`; ``id`` also comes from ``$BIASED_RUN_ID``.
    parents : Sequence[str | Parent]
        Parent run ids, or :class:`~biased.write.run.Parent` to name the file to load; a bare id
        loads the parent's latest checkpoint.
    resume_from : str | None
        On resume, the checkpoint to load (its path in the run, as in ``files.jsonl``); by
        default the latest.
    **run_kwargs
        Passed to :class:`~biased.write.run.Run` (``group``, ``tags``, ``directions``).

    Raises
    ------
    LookupError
        When a named checkpoint does not exist, or a parent has no checkpoint.
    """
    rank, local_rank = _ranks()
    root_path = root_dir(root)
    run_id = id or os.environ.get(layout().run_id_env)

    # Resume from a checkpoint of this run when it exists
    resume = None
    run_dir = root_path / run_id if run_id else None
    if run_dir is not None and RunLayout(run_dir).run.is_file():
        resume = _checkpoint(run_dir, resume_from)

    # Each parent's checkpoint
    resolved: list[Parent] = []
    for parent in parents:
        parent = Parent(parent) if isinstance(parent, str) else parent
        found = _checkpoint(root_path / parent.id, parent.file)
        if found is None:
            raise LookupError(f"parent {parent.id} has no checkpoint")
        resolved.append(Parent(parent.id, found[0]))

    run = Run(
        root_path,
        id=run_id,
        kind=kind,
        parents=resolved,
        config=config,
        resumed_from=resume[1] if resume else 0,
        rank=rank,
        local_rank=local_rank,
        **run_kwargs,
    )
    with run:
        yield Session(
            run=run,
            logger=Logger(run),
            resume_checkpoint=run.dir / resume[0] if resume else None,
            parent_checkpoints={p.id: root_path / p.id / str(p.file) for p in resolved},
        )
