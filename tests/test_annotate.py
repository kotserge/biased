"""Tags and notes edited after a run was created."""

import json
from pathlib import Path

import pytest
import yaml

import biased
from biased.cli import main as cli_main
from biased.store.reader import Index


def test_tags_and_note_are_edited_after_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with biased.start(tmp_path, tags=["baseline"]) as run:
        run.log({"loss": 1.0}, step=1)
    root = ["--root", str(tmp_path)]
    index = Index(tmp_path)
    index.refresh()
    assert index.entries[run.id].tags == ["baseline"]

    cli_main(["tag", run.id[-6:], "good", "baseline", *root])
    assert capsys.readouterr().out == f"{run.id}: baseline,good\n"
    cli_main(["tag", "-d", run.id, "baseline", *root])
    cli_main(["note", run.id, "lr too high after 5k steps", *root])
    capsys.readouterr()

    stored = biased.load(run.id, tmp_path)
    assert (stored.tags, stored.note) == (["good"], "lr too high after 5k steps")
    assert biased.runs(tmp_path)["note"].tolist() == ["lr too high after 5k steps"]
    cli_main(["show", run.id, *root])
    assert yaml.safe_load(capsys.readouterr().out)["tags"] == ["good"]
    # The index sees the edit on its next refresh; run.json is never rewritten
    assert index.refresh()
    assert index.entries[run.id].tags == ["good"]
    assert not index.refresh()
    assert json.loads((tmp_path / run.id / "run.json").read_text())["tags"] == ["baseline"]

    cli_main(["note", run.id, "", *root])
    assert biased.load(run.id, tmp_path).note == ""
    with pytest.raises(SystemExit, match="0 runs match"):
        cli_main(["tag", "nope", "x", *root])
