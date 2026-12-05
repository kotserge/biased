"""Copying runs from another root with rsync."""

import shutil
from pathlib import Path

import pytest

import biased
from biased.cli import main as cli_main
from biased.store.writer import ROOT_GITIGNORE

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")


def _run(root: Path) -> str:
    with biased.start(root) as run:
        run.log({"loss": 1.0}, step=1)
        checkpoint = run.staging("weights.pt")
        checkpoint.write_bytes(b"w")
        run.save_checkpoint(checkpoint, move=True)
        run.staging("leftover.pt").write_bytes(b"partial")
    return run.id


def test_sync_copies_new_and_changed_runs_and_never_deletes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    remote, local = tmp_path / "remote", tmp_path / "local"
    first = _run(remote)
    (remote / ".gitignore").write_text("remote\n")

    cli_main(["sync", str(remote), "--no-files", "--root", str(local)])
    assert capsys.readouterr().out == f"1 runs under {local}, 1 new\n"
    assert (local / ".gitignore").read_text() == ROOT_GITIGNORE
    assert biased.load(first, local).metrics()["loss"].tolist() == [1.0]
    assert not (local / first / "files").exists()

    second = _run(remote)
    biased.load(first, local).dir.joinpath("kept.txt").write_text("local only")
    cli_main(["sync", str(remote), "--root", str(local)])
    assert capsys.readouterr().out == f"2 runs under {local}, 1 new\n"
    assert biased.load(second, local).checkpoint().path.read_bytes() == b"w"
    # Staging leftovers stay behind; local files stay
    assert not (local / second / "files" / ".staging").exists()
    assert (local / first / "kept.txt").exists()

    with pytest.raises(SystemExit, match="failed"):
        cli_main(["sync", str(tmp_path / "missing"), "--root", str(local)])
