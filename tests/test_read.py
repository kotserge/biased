"""The readers: incremental refresh, and runs of another format version."""

import json
from pathlib import Path

import pytest

import biased
from biased.core.rules import State
from biased.core.schema import Provenance
from biased.store.reader import Index, RunReader
from biased.store.writer import RunWriter


def test_other_format_versions_are_refused_or_skipped(tmp_path: Path) -> None:
    with biased.Run(tmp_path) as run:
        run.log({"loss": 1.0}, step=1)
    meta = json.loads(run.layout.run.read_text())
    run.layout.run.write_text(json.dumps(meta | {"format": meta["format"] + 1}))

    with pytest.raises(ValueError, match="this reader reads"):
        biased.load(run.id, tmp_path)
    index = Index(tmp_path)
    index.refresh()
    assert index.entries == {}
    assert index.incompatible == {run.id}


def test_a_reader_refresh_reads_only_what_was_appended(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "r1", "r1")
    writer.open(
        kind="train",
        parents={},
        tags=[],
        directions={},
        config={"lr": 0.1},
        resumed_from=0,
        provenance={"tool": Provenance({"version": 1})},
    )
    writer.log({"loss": 2.0}, step=1)
    writer.flush()

    reader = RunReader(writer.dir)
    assert reader.refresh()
    assert [r["step"] for r in reader.metric_records()] == [1]
    assert not reader.refresh()

    writer.log({"loss": 1.0}, step=2)
    writer.finish(State.FINISHED, None, None)
    assert reader.refresh()
    assert [r["step"] for r in reader.metric_records()] == [1, 2]
    assert (reader.state, reader.config()) == (State.FINISHED, {"lr": 0.1})
    assert biased.load("r1", tmp_path).metrics()["loss"].tolist() == [2.0, 1.0]
