"""The store writer on its own: plain calls, no threads, signals, collectors or environment."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from biased.core.rules import FileKind, Keep, State, heartbeat_timeout
from biased.core.schema import Provenance
from biased.store.reader import RunReader
from biased.store.writer import RunWriter

NEW_RUN: dict[str, Any] = {
    "kind": "train",
    "parents": {"base": "files/checkpoint/0/3/last.ckpt"},
    "tags": ["small"],
    "directions": {"loss": "min"},
    "config": {"lr": 0.1},
    "resumed_from": 0,
}


def lines(path: Path) -> list[dict[str, Any]]:
    """The records of a JSONL file."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_segment_records_metrics_files_and_its_end(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "r1", "r1")
    provenance = {"tool": Provenance({"version": 1}, {"a/b.txt": b"x"})}
    assert writer.open(**NEW_RUN, provenance=provenance) == 0
    assert json.loads(writer.layout.status.read_text())["state"] == State.RUNNING

    writer.log({"loss": 2.0}, step=1)
    writer.log({"loss": 1.0}, step=2)
    with pytest.raises(ValueError, match="below the last logged step"):
        writer.log({"loss": 0.5}, step=1)
    assert not writer.layout.metrics.exists()
    source = tmp_path / "model.pt"
    source.write_text("weights")
    assert writer.store(source, FileKind.CHECKPOINT) == "files/checkpoint/0/2/model.pt"
    writer.finish(State.FINISHED, None, None)

    layout = writer.layout
    assert [record["step"] for record in lines(layout.metrics)] == [1, 2]
    assert json.loads(layout.summary.read_text())["loss"]["best"] == 1.0
    assert lines(layout.files)[0]["path"] == "files/checkpoint/0/2/model.pt"
    assert json.loads(layout.segment(0).read_text())["provenance"] == {"tool": {"version": 1}}
    assert (layout.provenance_dir(0, "tool") / "a" / "b.txt").read_bytes() == b"x"
    assert json.loads(layout.status.read_text())["state"] == State.FINISHED


def test_a_resumed_segment_keeps_the_identity(tmp_path: Path) -> None:
    first = RunWriter(tmp_path / "r1", "r1")
    first.open(**NEW_RUN, provenance={})
    first.finish(State.INTERRUPTED, "SIGTERM", None)

    second = RunWriter(tmp_path / "r1", "r1")
    resumed = NEW_RUN | {"kind": "other", "tags": [], "resumed_from": 5}
    assert second.open(**resumed, provenance={}) == 1
    assert (second.kind, second.step) == ("train", 5)
    meta = json.loads(second.layout.run.read_text())
    assert (meta["tags"], meta["parents"][0]["id"]) == (["small"], "base")
    assert json.loads(second.layout.segment(1).read_text())["resumed_from"] == 5


def test_a_stale_writer_is_taken_over_after_the_heartbeat_timeout(tmp_path: Path) -> None:
    killed = RunWriter(tmp_path / "r1", "r1")
    killed.open(**NEW_RUN, provenance={})
    # No finish and no further heartbeat, as after SIGKILL
    timeout = heartbeat_timeout(json.loads(killed.layout.status.read_text()))
    started = time.monotonic()
    assert RunWriter(tmp_path / "r1", "r1").open(**NEW_RUN, provenance={}) == 1
    # It waited for the heartbeat to go stale; the first open's write took part of the timeout
    assert time.monotonic() - started >= timeout / 2


def store_losses(writer: RunWriter, losses: list[float], tmp_path: Path) -> list[str]:
    """Log ``loss`` and store a checkpoint monitoring it at steps 1, 2, ...; the stored paths."""
    stored = []
    for step, loss in enumerate(losses, 1):
        writer.log({"loss": loss}, step=step)
        source = tmp_path / f"step-{step}.ckpt"
        source.write_text("weights")
        stored.append(writer.store(source, FileKind.CHECKPOINT, monitor="loss"))
    return stored


def visible_paths(writer: RunWriter) -> list[str]:
    """The checkpoint paths a reader shows."""
    reader = RunReader(writer.dir)
    reader.refresh()
    return [record["path"] for record in reader.files(FileKind.CHECKPOINT)]


def test_the_default_keeps_the_latest_and_the_best_checkpoint(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "r1", "r1")
    writer.open(**NEW_RUN, provenance={})
    first, best, latest = store_losses(writer, [3.0, 1.0, 2.0], tmp_path)
    source = tmp_path / "plot.png"
    source.write_text("pixels")
    writer.store(source, FileKind.ARTIFACT, step=1)
    writer.store(source, FileKind.ARTIFACT, step=2)

    assert visible_paths(writer) == [best, latest]
    assert not (writer.dir / first).exists()
    # The step directory of the removed file goes with it
    assert not (writer.dir / first).parent.exists()
    removals = [record for record in lines(writer.layout.files) if record.get("removed")]
    assert [record["path"] for record in removals] == [first]
    # Artifacts are all kept
    reader = RunReader(writer.dir)
    reader.refresh()
    assert len(reader.files(FileKind.ARTIFACT)) == 2


def test_keep_all_and_a_bad_policy(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "r1", "r1")
    writer.open(**NEW_RUN, provenance={})
    source = tmp_path / "model.pt"
    source.write_text("weights")
    writer.store(source, FileKind.CHECKPOINT, step=1, keep=[Keep.ALL])
    writer.store(source, FileKind.CHECKPOINT, step=2, keep=[Keep.ALL])
    assert len(visible_paths(writer)) == 2

    with pytest.raises(ValueError, match="no direction"):
        writer.store(source, FileKind.CHECKPOINT, step=3, monitor="accuracy")
    with pytest.raises(ValueError, match="names no files"):
        writer.store(source, FileKind.CHECKPOINT, step=3, keep=[])


def test_a_checkpoint_a_child_names_is_kept(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "r1", "r1")
    writer.open(**NEW_RUN, provenance={})
    (handed_on,) = store_losses(writer, [1.0], tmp_path)
    child = RunWriter(tmp_path / "r2", "r2")
    named: dict[str, Any] = NEW_RUN | {"parents": {"r1": handed_on}}
    child.open(**named, provenance={})

    source = tmp_path / "model.pt"
    source.write_text("weights")
    latest = writer.store(source, FileKind.CHECKPOINT, step=2, keep=[Keep.LATEST])
    assert visible_paths(writer) == [handed_on, latest]


def test_files_a_resume_superseded_are_removed(tmp_path: Path) -> None:
    first = RunWriter(tmp_path / "r1", "r1")
    first.open(**NEW_RUN, provenance={})
    resumed_from, _ = store_losses(first, [2.0, 1.0], tmp_path)
    first.finish(State.INTERRUPTED, "SIGTERM", None)

    second = RunWriter(tmp_path / "r1", "r1")
    resumed: dict[str, Any] = NEW_RUN | {"resumed_from": 1}
    second.open(**resumed, provenance={})
    source = tmp_path / "model.pt"
    source.write_text("weights")
    latest = second.store(source, FileKind.CHECKPOINT, step=2)
    # The best (step 2 of segment 0) was superseded by the resume from step 1
    assert visible_paths(second) == [latest]
    assert not (second.dir / resumed_from).exists()
