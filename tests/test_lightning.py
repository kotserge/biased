"""The Lightning adapter: a run, its resume from the latest checkpoint, a child, monitoring."""

import os
import signal
from collections.abc import Sequence
from pathlib import Path

import torch
from lightning import Callback, LightningModule, Trainer
from torch.utils.data import DataLoader, TensorDataset

import biased
from biased.adapters.lightning import start

EVERY = 2


class Toy(LightningModule):
    """A linear layer fit to zero."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        """The mean squared output."""
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("loss", loss)
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Plain SGD."""
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        """Eight batches of two."""
        return DataLoader(TensorDataset(torch.randn(16, 2)), batch_size=2)


def _fit(root: Path, steps: int, run_id: str | None = None, parents: Sequence[str] = ()) -> str:
    with start(root, run_id=run_id, config={"steps": steps}, parents=parents) as session:
        trainer = Trainer(
            max_steps=steps,
            logger=session.logger,
            callbacks=[session.checkpoint(every=EVERY)],
            accelerator="cpu",
            devices=1,
            log_every_n_steps=1,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(Toy(), ckpt_path=session.run.resume_checkpoint)
        return session.run.id


def test_fit_resume_and_child(tmp_path: Path) -> None:
    run_id = _fit(tmp_path, 4, biased.new_id())
    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.FINISHED
    assert list(run.metrics()["step"]) == [1, 2, 3, 4]
    # Nothing monitored: the default retention leaves the latest only
    assert [f.step for f in run.checkpoints()] == [4]

    _fit(tmp_path, 6, run_id)
    run = biased.load(run_id, tmp_path)
    metrics = run.metrics()
    assert list(metrics["step"]) == [1, 2, 3, 4, 5, 6]
    assert set(metrics[metrics["step"] > 4]["segment"]) == {1}
    assert [f.step for f in run.checkpoints()] == [6]

    child = biased.load(_fit(tmp_path, 2, parents=[run_id]), tmp_path)
    assert child.parents == {run_id: run.checkpoint().path}
    assert run.children() == [child.id]


class Validated(Toy):
    """:class:`Toy` with a validation loss over the same data."""

    def validation_step(self, batch: list[torch.Tensor], batch_idx: int) -> None:
        """Log the mean squared output as ``val/loss``."""
        self.log("val/loss", self.layer(batch[0]).pow(2).mean())

    def val_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        """The training data."""
        return self.train_dataloader()


def test_a_monitored_checkpoint_follows_each_validation(tmp_path: Path) -> None:
    directions = {"val/loss": "min"}
    with start(tmp_path, run_id=biased.new_id(), directions=directions) as session:
        trainer = Trainer(
            max_steps=6,
            val_check_interval=EVERY,
            logger=session.logger,
            callbacks=[session.checkpoint(monitor="val/loss", keep=[biased.Keep.ALL])],
            accelerator="cpu",
            devices=1,
            log_every_n_steps=1,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(Validated())
        run_id = session.run.id

    run = biased.load(run_id, tmp_path)
    metrics = run.metrics().dropna(subset=["val/loss"]).set_index("step")["val/loss"]
    files = run.checkpoints()
    assert [f.step for f in files] == [2, 4, 6]
    # Each checkpoint records the validation of its own step
    assert [f.value for f in files] == [metrics[f.step] for f in files]
    assert run.checkpoint(at="best").value == metrics.min()


class StopAt(Callback):
    """Send this process the stop signal after optimizer step ``step``."""

    def __init__(self, step: int) -> None:
        self.step = step

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        """Signal once ``trainer.global_step`` reaches ``step``."""
        if trainer.global_step == self.step:
            os.kill(os.getpid(), signal.SIGUSR1)


def test_a_stop_signal_saves_and_stops_after_the_batch(tmp_path: Path) -> None:
    with start(tmp_path, run_id=biased.new_id()) as session:
        trainer = Trainer(
            max_steps=6,
            logger=session.logger,
            callbacks=[StopAt(3), session.checkpoint(every=EVERY)],
            accelerator="cpu",
            devices=1,
            log_every_n_steps=1,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(Toy())
        run_id = session.run.id

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.INTERRUPTED
    assert run.reason == "SIGUSR1"
    assert list(run.metrics()["step"]) == [1, 2, 3]
    assert [f.step for f in run.checkpoints()] == [3]
