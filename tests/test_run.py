"""Stage v0: the toy script's runs, read back through files and the read API."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import biased
from biased.cli import main as cli_main
from biased.core.ids import host_name
from biased.core.rules import heartbeat_timeout, resolve_state
from biased.write.system import Sampler

TOY = Path(__file__).with_name("toy.py")
# Seconds to wait for a toy run to reach a state
WAIT = 20.0


def _toy(root: Path, run_id: str, steps: int, mode: str, *extra: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(TOY), str(root), run_id, str(steps), mode, *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _wait_for_line(process: subprocess.Popen[str], text: str) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        if text in line:
            return
    raise AssertionError(f"process ended without printing {text!r}")


def test_finished_run_is_plain_files(tmp_path: Path) -> None:
    run_id = biased.new_id()
    assert _toy(tmp_path, run_id, 12, "finish").wait() == 0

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
    assert [f["step"] for f in run.files("checkpoint")] == [5, 10]
    assert (directory / run.files()[0]["path"]).read_text() == "weights at 5\n"
    assert "segment 0 from step 0" in run.logs()[0].read_text()
    assert len(run.system()[host_name()]) >= 2


def test_exception_is_failed_with_traceback(tmp_path: Path) -> None:
    run_id = biased.new_id()
    assert _toy(tmp_path, run_id, 3, "raise").wait() != 0

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.FAILED
    assert run.status is not None
    assert "RuntimeError: toy failure" in (run.status["traceback"] or "")
    assert "RuntimeError: toy failure" in run.logs()[0].read_text()


def test_sigterm_is_interrupted(tmp_path: Path) -> None:
    run_id = biased.new_id()
    process = _toy(tmp_path, run_id, 3, "hang")
    _wait_for_line(process, "hanging")
    process.send_signal(signal.SIGTERM)
    assert process.wait(WAIT) == 128 + signal.SIGTERM

    run = biased.load(run_id, tmp_path)
    assert run.state is biased.State.INTERRUPTED
    assert run.status is not None
    assert run.status["reason"] == "SIGTERM"


def test_sigkill_is_dead_after_the_heartbeat_timeout(tmp_path: Path) -> None:
    run_id = biased.new_id()
    process = _toy(tmp_path, run_id, 3, "hang")
    _wait_for_line(process, "hanging")
    process.kill()
    process.wait(WAIT)

    status = biased.load(run_id, tmp_path).status
    assert status is not None
    assert resolve_state(status) is biased.State.RUNNING
    later = status["heartbeat"] + heartbeat_timeout(status) + 1
    assert resolve_state(status, now=later) is biased.State.DEAD


def test_resume_hides_records_after_the_checkpoint(tmp_path: Path) -> None:
    run_id = biased.new_id()
    first = _toy(tmp_path, run_id, 13, "hang")
    _wait_for_line(first, "hanging")
    # Kill only once the flush thread wrote all 13 steps, past the checkpoint at 10
    deadline = time.monotonic() + WAIT
    while len(biased.load(run_id, tmp_path).metric_records()) < 13:
        assert time.monotonic() < deadline
        time.sleep(0.2)
    first.kill()
    first.wait(WAIT)

    assert _toy(tmp_path, run_id, 15, "finish", "resume").wait() == 0

    run = biased.load(run_id, tmp_path)
    metrics = run.metrics()
    assert run.resumed_from == [None, 10]
    assert list(metrics["step"]) == list(range(1, 16))
    assert set(metrics[metrics["step"] > 10]["segment"]) == {1}
    assert run.summary()["loss"]["last_step"] == 15
    assert [f["step"] for f in run.files("checkpoint")] == [5, 10, 15]
    log = run.logs()[0].read_text()
    assert log.count("--- biased start") == 2


def test_parallel_runs_do_not_interfere(tmp_path: Path) -> None:
    ids = [biased.new_id() for _ in range(2)]
    processes = [_toy(tmp_path, run_id, 40, "finish") for run_id in ids]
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


def test_cli_lists_and_shows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_id = biased.new_id()
    assert _toy(tmp_path, run_id, 5, "finish").wait() == 0

    cli_main(["ls", "--root", str(tmp_path)])
    assert run_id in capsys.readouterr().out
    cli_main(["show", run_id[-8:], "--root", str(tmp_path)])
    shown = yaml.safe_load(capsys.readouterr().out)
    assert shown["state"] == "finished"
    assert shown["config"]["model"]["depth"] == 2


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
