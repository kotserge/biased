"""The lineage of runs as trees."""

from pathlib import Path

import pytest

import biased
from biased.cli import main as cli_main
from biased.sdk.lineage import tree_rows

PARENTS = {
    "base": [],
    "ft1": ["base"],
    "ft2": ["base"],
    "ft1a": ["ft1"],
    "other": [],
    # Its parent was deleted, so it is a root
    "orphan": ["gone"],
}


def test_tree_rows_draw_every_root_with_its_descendants() -> None:
    assert tree_rows(PARENTS) == [
        ("", "base"),
        ("|-- ", "ft1"),
        ("|   `-- ", "ft1a"),
        ("`-- ", "ft2"),
        ("", "other"),
        ("", "orphan"),
    ]


def test_a_focus_draws_only_the_trees_of_its_roots() -> None:
    assert [run_id for _, run_id in tree_rows(PARENTS, "ft1a")] == ["base", "ft1", "ft1a", "ft2"]
    assert tree_rows(PARENTS, "other") == [("", "other")]


def test_cli_tree_marks_the_run_asked_about(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with biased.start(tmp_path, tags=["base"]) as base:
        base.log({"loss": 1.0}, step=1)
        path = base.staging("w.pt")
        path.write_bytes(b"w")
        base.save_checkpoint(path, move=True)
    with biased.start(tmp_path, kind="finetune", parents=[base.id]) as child:
        pass
    with biased.start(tmp_path) as other:
        pass

    cli_main(["tree", "--root", str(tmp_path)])
    assert capsys.readouterr().out.splitlines() == [
        f"{base.id}  train  finished  [base]",
        f"`-- {child.id}  finetune  finished",
        f"{other.id}  train  finished",
    ]
    cli_main(["tree", child.id[-6:], "--root", str(tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[1].endswith("finished  <-")
