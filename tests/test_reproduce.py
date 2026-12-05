"""Reproducing a run's source in a git worktree."""

import subprocess
from pathlib import Path

import pytest

import biased
from biased.cli import main as cli_main


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    result = subprocess.run(
        ["git", *identity, *args], cwd=repo, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def test_reproduce_checks_out_the_commit_with_the_uncommitted_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "proj"
    (repo / "src").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "src" / "train.py").write_text("lr = 1\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD")

    # The run sees an edit and an untracked file, then the repo moves on
    (repo / "src" / "train.py").write_text("lr = 2\n")
    (repo / "src" / "extra.py").write_text("x = 1\n")
    monkeypatch.chdir(repo / "src")
    with biased.start(repo / "runs") as run:
        pass
    _git(repo, "add", "src")
    _git(repo, "commit", "-q", "-m", "later")
    (repo / "src" / "train.py").write_text("lr = 3\n")

    cli_main(["reproduce", run.id[-6:], "--root", str(repo / "runs")])
    worktree = tmp_path / f"proj-{run.id[-8:]}"
    out = capsys.readouterr().out
    assert f"worktree: {worktree} at {sha[:12]}, uncommitted changes applied" in out
    assert f"cd {worktree / 'src'}\n" in out
    assert _git(worktree, "rev-parse", "HEAD") == sha
    assert (worktree / "src" / "train.py").read_text() == "lr = 2\n"
    assert (worktree / "src" / "extra.py").read_text() == "x = 1\n"

    with pytest.raises(SystemExit, match="exists"):
        cli_main(["reproduce", run.id, "--root", str(repo / "runs")])
    with pytest.raises(SystemExit, match="has no segment 3"):
        cli_main(["reproduce", run.id, "--segment", "3", "--dir", "elsewhere", "--root", "../runs"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="inside the run's git repository"):
        cli_main(["reproduce", run.id, "--root", str(repo / "runs")])
