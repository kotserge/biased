"""Disk usage of runs and the cleanup of what they leave behind."""

from pathlib import Path

import pytest

import biased
from biased.cli import main as cli_main
from biased.cli.common import human_size
from biased.store.maintain import Reason, garbage, usage


def _save(run: biased.Run, name: str, size: int) -> None:
    path = run.staging(name)
    path.write_bytes(bytes(size))
    run.save_checkpoint(path, move=True, keep=[biased.Keep.ALL])


def test_human_sizes_use_binary_units() -> None:
    assert [human_size(n) for n in (0, 1023, 1024, 1536)] == ["0 B", "1023 B", "1.0 KiB", "1.5 KiB"]
    assert human_size(3 * 2**50) == "3072.0 TiB"


def test_du_counts_each_run_by_part(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with biased.start(tmp_path) as run:
        run.log({"loss": 1.0}, step=1)
        _save(run, "w.pt", 4096)
        print("hello", flush=True)
    parts = usage(run.dir)
    assert parts["checkpoint"] == 4096 and parts["artifact"] == 0
    assert parts["logs"] > 0 and parts["other"] > 0

    capsys.readouterr()
    cli_main(["du", "--root", str(tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["ID", "TOTAL", "CHECKPOINT", "ARTIFACT", "LOGS", "OTHER"]
    assert lines[1].split()[0] == run.id and lines[2].split()[0] == "total"
    assert lines[1].split()[3:5] == ["4.0", "KiB"]


def test_gc_deletes_staged_orphaned_and_failed_files_but_not_handed_on_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(RuntimeError), biased.start(tmp_path) as failed:
        failed.log({"loss": 1.0}, step=1)
        _save(failed, "a.pt", 10)
        failed.log({"loss": 1.0}, step=2)
        _save(failed, "b.pt", 10)
        failed.staging("leftover.pt").write_bytes(bytes(5))
        raise RuntimeError("boom")
    with biased.start(tmp_path, parents=[biased.Parent(failed.id, at=1)]):
        pass
    orphan = failed.dir / "files" / "checkpoint" / "0" / "9" / "lost.pt"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(bytes(7))
    root = ["--root", str(tmp_path)]

    reasons = [item.reason for item in garbage(failed.dir, failed=False)]
    assert reasons == [Reason.STAGED, Reason.ORPHAN]

    with biased.start(tmp_path) as running:
        running.staging("busy.pt").write_bytes(b"x")
        monkeypatch.setattr("builtins.input", lambda _: "n")
        with pytest.raises(SystemExit, match="nothing deleted"):
            cli_main(["gc", "--failed", *root])
        assert orphan.exists()
        cli_main(["gc", "--failed", "--yes", *root])
        # A running run is left alone
        assert (running.dir / "files" / ".staging" / "busy.pt").exists()
    out = capsys.readouterr().out
    assert "leftover.pt" in out and "lost.pt" in out and "b.pt" in out and "a.pt" not in out
    # The child's checkpoint stays; the other is recorded as removed
    assert [f.step for f in biased.load(failed.id, tmp_path).checkpoints()] == [1]
    assert not orphan.parent.exists() and not (failed.dir / "files" / ".staging").exists()

    cli_main(["gc", "--yes", *root])
    assert not (running.dir / "files" / ".staging").exists()
    cli_main(["gc", *root])
    assert capsys.readouterr().out.endswith("nothing to delete\n")
