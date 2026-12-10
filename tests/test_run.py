"""The toy script's runs, read back through files and the read API."""

import json
import os
import re
import signal
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from toyrun import WAIT, start_toy, wait_for_line

import biased
from biased.cli import main as cli_main
from biased.collect.system import Sampler
from biased.core.ids import host_name
from biased.core.rules import heartbeat_timeout, resolve_state
from biased.store.reader import read_run
from biased.store.writer import ROOT_GITIGNORE


def test_finished_run_is_plain_files(tmp_path: Path) -> None:
    run_id = biased.new_id()
    assert start_toy(tmp_path, run_id, 12, "finish").wait() == 0

    directory = tmp_path / run_id
    for path in directory.rglob("*.json"):
        json.loads(path.read_text())
    for path in directory.rglob("*.jsonl"):
        for line in path.read_text().splitlines():
            json.loads(line)
    assert yaml.safe_load((directory / "segments/0/config.yaml").read_text())["lr"] == 1e-3

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.FINISHED
    assert list(run.metrics()["step"]) == list(range(1, 13))
    assert run.summary()["loss"].get("best_step") == 12
    # Nothing monitored: the default retention leaves the latest only
    assert [f.step for f in run.checkpoints()] == [10]
    assert run.checkpoint().path.read_text() == "weights at 10\n"
    assert run.checkpoint(at=10) == run.checkpoint()
    with pytest.raises(LookupError, match=r"checkpoint: none at 5 among the stored steps \[10\]"):
        run.checkpoint(at=5)
    assert "segment 0 from step 0" in run.logs()[0].read_text()
    assert len(run.system()[host_name()]) >= 2
    # Times are UTC timestamps, as runs() gives the creation time
    created = biased.runs(tmp_path)["created"].dtype
    assert run.metrics()["time"].dtype == run.system()[host_name()]["time"].dtype == created


def test_exception_is_failed_with_traceback(tmp_path: Path) -> None:
    run_id = biased.new_id()
    assert start_toy(tmp_path, run_id, 3, "raise").wait() != 0

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.FAILED
    assert "RuntimeError: toy failure" in (run.traceback or "")
    assert "RuntimeError: toy failure" in run.logs()[0].read_text()


def test_sigterm_is_interrupted(tmp_path: Path) -> None:
    run_id = biased.new_id()
    process = start_toy(tmp_path, run_id, 3, "hang")
    wait_for_line(process, "hanging")
    process.send_signal(signal.SIGTERM)
    assert process.wait(WAIT) == 128 + signal.SIGTERM

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.INTERRUPTED
    assert run.reason == "SIGTERM"


def test_stop_signal_saves_and_is_interrupted(tmp_path: Path) -> None:
    run_id = biased.new_id()
    process = start_toy(tmp_path, run_id, 3, "stop")
    wait_for_line(process, "waiting")
    process.send_signal(signal.SIGUSR1)
    assert process.wait(WAIT) == 0

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.INTERRUPTED
    assert run.reason == "SIGUSR1"
    assert run.checkpoint().path.read_text() == "weights at 3\n"


def test_sigkill_is_dead_after_the_heartbeat_timeout(tmp_path: Path) -> None:
    run_id = biased.new_id()
    process = start_toy(tmp_path, run_id, 3, "hang")
    wait_for_line(process, "hanging")
    process.kill()
    process.wait(WAIT)

    status = read_run(tmp_path / run_id).status
    assert status is not None
    assert resolve_state(status) is biased.State.RUNNING
    later = status["heartbeat"] + heartbeat_timeout(status) + 1
    assert resolve_state(status, now=later) is biased.State.DEAD


def test_resume_hides_records_after_the_checkpoint(tmp_path: Path) -> None:
    run_id = biased.new_id()
    first = start_toy(tmp_path, run_id, 13, "hang")
    wait_for_line(first, "hanging")
    # Kill only once the flush thread wrote all 13 steps, past the checkpoint at 10
    deadline = time.monotonic() + WAIT
    while len(biased.load(run_id, tmp_path).metrics()) < 13:
        assert time.monotonic() < deadline
        time.sleep(0.2)
    first.kill()
    first.wait(WAIT)

    assert start_toy(tmp_path, run_id, 15, "finish").wait() == 0

    run = biased.load(run_id, tmp_path)
    metrics = run.metrics()
    assert list(metrics["step"]) == list(range(1, 16))
    assert set(metrics[metrics["step"] > 10]["segment"]) == {1}
    assert run.summary()["loss"]["last_step"] == 15
    assert [f.step for f in run.checkpoints()] == [15]
    log = run.logs()[0].read_text()
    assert log.count("--- biased start") == 2


def test_parallel_runs_do_not_interfere(tmp_path: Path) -> None:
    ids = [biased.new_id() for _ in range(2)]
    processes = [start_toy(tmp_path, run_id, 40, "finish") for run_id in ids]
    assert [process.wait(WAIT) for process in processes] == [0, 0]

    table = biased.runs(tmp_path)
    assert sorted(table["id"]) == sorted(ids)
    assert set(table["state"]) == {"finished"}
    assert list(table["summary.loss.last_step"]) == [40, 40]
    assert table["config.model.width"].tolist() == [8, 8]


def test_step_below_the_last_fails(tmp_path: Path) -> None:
    with biased.Run(tmp_path) as run:
        run.log({"loss": 1.0}, step=3)
        with pytest.raises(ValueError, match="below the last logged step"):
            run.log({"loss": 1.0}, step=2)


def test_logging_or_saving_outside_the_with_block_fails(tmp_path: Path) -> None:
    source = tmp_path / "plot.png"
    source.write_text("plot")
    run = biased.Run(tmp_path / "runs", probes={})
    with pytest.raises(RuntimeError, match="is not open"):
        run.log({"loss": 1.0}, step=1)
    with run:
        run.log({"loss": 1.0}, step=1)
    with pytest.raises(RuntimeError, match="is not open"):
        run.log({"loss": 0.5}, step=2)
    with pytest.raises(RuntimeError, match="is not open"):
        run.save_artifact(source)
    assert list(biased.load(run.id, tmp_path / "runs").metrics()["step"]) == [1]


def test_a_root_the_run_creates_is_ignored_by_git(tmp_path: Path) -> None:
    with biased.start(tmp_path / "runs", probes={}):
        pass
    with biased.start(tmp_path, probes={}):
        pass
    assert (tmp_path / "runs" / ".gitignore").read_text() == ROOT_GITIGNORE
    assert not (tmp_path / ".gitignore").exists()
    assert len(biased.runs(tmp_path / "runs")) == 1


def test_reading_a_missing_root_names_it(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match=re.escape(f"no run directory at {missing}")):
        biased.runs(missing)
    with pytest.raises(FileNotFoundError, match="no run directory"):
        biased.load("a1", missing)


def test_cli_lists_and_shows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_id = biased.new_id()
    assert start_toy(tmp_path, run_id, 5, "finish").wait() == 0

    cli_main(["ls", "--root", str(tmp_path)])
    assert run_id in capsys.readouterr().out
    cli_main(["show", run_id[-8:], "--root", str(tmp_path)])
    shown = yaml.safe_load(capsys.readouterr().out)
    assert shown["state"] == "finished"
    assert shown["config"]["model"]["depth"] == 2
    # A failed lookup exits with its message rather than a traceback
    with pytest.raises(SystemExit, match=r"^biased: 0 runs match 'nope'"):
        cli_main(["show", "nope", "--root", str(tmp_path)])
    with pytest.raises(SystemExit, match=r"^biased: no run directory"):
        cli_main(["ls", "--root", str(tmp_path / "missing")])


def test_cli_ls_filters_and_sorts_by_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = []
    for lr, loss in ((1e-2, 0.5), (1e-3, 0.2), (1e-4, 0.3)):
        with biased.start(tmp_path, config={"lr": lr}, directions={"loss": "min"}) as run:
            run.log({"loss": loss}, step=1)
        ids.append(run.id)
    root = ["--root", str(tmp_path)]

    cli_main(["ls", "--where", "config.lr<5e-3", "--sort", "summary.loss.best", *root])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[-1] == "SUMMARY.LOSS.BEST"
    assert [line.split()[0] for line in lines[1:]] == [ids[1], ids[2]]
    assert lines[1].split()[-1] == "0.2"
    cli_main(["ls", "-s", "config.lr", "-r", *root])
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()[1:]] == ids


def test_cli_rm_deletes_after_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parent = biased.new_id()
    assert start_toy(tmp_path, parent, 12, "finish").wait() == 0
    with biased.start(tmp_path, parents=[parent]) as child:
        root = ["--root", str(tmp_path)]
        # A live run and a parent whose child stays are refused before anything is asked
        with pytest.raises(SystemExit, match=f"{child.id} is running"):
            cli_main(["rm", child.id, *root])
    with pytest.raises(SystemExit, match=f"hands checkpoints on to {child.id}"):
        cli_main(["rm", parent, *root])

    monkeypatch.setattr("builtins.input", lambda _: "n")
    with pytest.raises(SystemExit, match="nothing deleted"):
        cli_main(["rm", parent, child.id, *root])
    assert (tmp_path / parent).is_dir()

    monkeypatch.setattr("builtins.input", lambda _: "y")
    cli_main(["rm", parent[-8:], child.id, *root])
    assert not (tmp_path / parent).exists() and not (tmp_path / child.id).exists()

    # --force deletes a parent and leaves its child
    parent = biased.new_id()
    assert start_toy(tmp_path, parent, 12, "finish").wait() == 0
    with biased.start(tmp_path, parents=[parent]) as kept:
        pass
    cli_main(["rm", parent, "--force", "--yes", *root])
    assert not (tmp_path / parent).exists() and (tmp_path / kept.id).is_dir()
    capsys.readouterr()
    cli_main(["ls", *root])
    assert parent not in capsys.readouterr().out


def test_a_failed_start_restores_the_console_and_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: Sampler) -> None:
        raise RuntimeError("no sampler")

    monkeypatch.setattr(Sampler, "start", broken)
    stdout = os.fstat(1).st_ino
    run = biased.Run(tmp_path)
    with pytest.raises(RuntimeError, match="no sampler"), run:
        pass
    assert os.fstat(1).st_ino == stdout
    stored = biased.load(run.id, tmp_path)
    assert stored.state is biased.State.FAILED
    assert "no sampler" in run.layout.log(run.host, 0).read_text()


def test_a_live_run_refuses_a_second_writer(tmp_path: Path) -> None:
    run_id = biased.new_id()
    process = start_toy(tmp_path, run_id, 3, "hang")
    wait_for_line(process, "hanging")
    try:
        with (
            pytest.raises(RuntimeError, match="is being written by"),
            biased.Run(tmp_path, run_id=run_id),
        ):
            pass
        # The refused writer left the live run's log alone
        log = biased.load(run_id, tmp_path).logs()[0].read_text()
        assert log.count("hanging") == 1 and len(read_run(tmp_path / run_id).segments) == 1
    finally:
        process.kill()
        process.wait(WAIT)


def test_parents_hand_on_the_checkpoint_at_selects(tmp_path: Path) -> None:
    parent = biased.new_id()
    assert start_toy(tmp_path, parent, 12, "finish").wait() == 0
    checkpoint = tmp_path / parent / "files/checkpoint/0/10/step-10.txt"
    run = biased.start(tmp_path, parents=[parent])
    assert run.parents == {parent: checkpoint}
    assert biased.start(tmp_path, parents=[biased.Parent(parent, at=10)]).parents == run.parents
    assert biased.start(tmp_path, parents=[parent[-8:]]).parents == run.parents
    with pytest.raises(LookupError, match="none at 5"):
        biased.start(tmp_path, parents=[biased.Parent(parent, at=5)])
    first: Any = "first"
    with pytest.raises(ValueError, match="unsupported at"):
        biased.start(tmp_path, parents=[biased.Parent(parent, at=first)])
    with pytest.raises(LookupError, match="0 runs match 'nope'"):
        biased.start(tmp_path, parents=["nope"])


def test_load_takes_an_id_or_a_unique_part_of_one(tmp_path: Path) -> None:
    ids = ["run-a1", "run-a12", "run-b2"]
    for run_id in ids:
        with biased.start(tmp_path, run_id=run_id, probes={}):
            pass
    assert biased.load("run-a1", tmp_path).id == "run-a1"
    assert biased.load("b2", tmp_path).id == "run-b2"
    with pytest.raises(LookupError, match="2 runs match 'a1'"):
        biased.load("a1", tmp_path)


def test_checkpoints_artifacts_and_resume_select_with_at(tmp_path: Path) -> None:
    source = tmp_path / "w.pt"
    source.write_text("w")
    with biased.start(tmp_path / "runs", directions={"loss": "min"}, probes={}) as run:
        for step, loss in enumerate([3.0, 1.0, 2.0], 1):
            run.log({"loss": loss}, step=step)
            run.save_checkpoint(source, monitor="loss")
            run.save_artifact(source, name="plot.png")
    stored = biased.load(run.id, tmp_path / "runs")
    assert [f.step for f in stored.checkpoints()] == [2, 3]
    assert (stored.checkpoint(at="best").step, stored.checkpoint(at="best").value) == (2, 1.0)
    assert [f.step for f in stored.artifacts()] == [1, 2, 3]
    assert stored.artifact("plot.png").step == 3
    assert stored.artifact("plot.png", at=1).path.name == "plot.png"
    best: Any = "best"
    with pytest.raises(ValueError, match="artifacts have no best"):
        stored.artifact("plot.png", at=best)
    with pytest.raises(LookupError, match=r"artifact other\.png"):
        stored.artifact("other.png")

    resumed = biased.start(tmp_path / "runs", run_id=run.id, resume="best")
    assert (resumed.step, resumed.resume_checkpoint) == (2, stored.checkpoint(at="best").path)
    with pytest.raises(LookupError, match="none at 1"):
        biased.start(tmp_path / "runs", run_id=run.id, resume=1)
    assert biased.start(tmp_path / "runs").resume_checkpoint is None
