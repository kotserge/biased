"""Stage v2: the explorer over toy runs, driven by Textual's pilot."""

import json
import time
from pathlib import Path

import pytest
from test_run import WAIT, _toy, _wait_for_line
from textual.widgets import DataTable, Log, Static, TabbedContent
from textual_plotext import PlotextPlot

import biased
from biased import format as fmt
from biased.tui.app import Explorer
from biased.tui.data import Index, as_terminal_shows

SIZE = (180, 50)


def _text(app: Explorer, selector: str) -> str:
    return str(app.query_one(selector, Static).render())


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}


@pytest.fixture
def two_runs(tmp_path: Path) -> list[str]:
    ids = [biased.new_id(), biased.new_id()]
    for run_id, steps in zip(ids, (12, 20), strict=True):
        assert _toy(tmp_path, run_id, steps, "finish").wait(WAIT) == 0
    return ids


async def test_views_and_keys(tmp_path: Path, two_runs: list[str]) -> None:
    before = _snapshot(tmp_path)
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        table = app.query_one("#runs", DataTable)
        assert table.row_count == 2
        # The newest run is listed first and highlighted
        assert app.highlighted == two_runs[1]
        assert "metrics 1-2 of 2" in _text(app, "#metrics-info")

        await pilot.press("space", "down", "space")
        assert app.selected == [two_runs[1], two_runs[0]]
        assert "runs: 2" in _text(app, "#metrics-info")
        await pilot.press("x")
        assert app.axis == "time"
        await pilot.press("x")
        assert app.axis == "epoch"

        await pilot.press("plus", "right_square_bracket")
        assert len(app.query_one("#metric-grid").query(PlotextPlot)) == 9

        await pilot.press("f", *"loss", "enter")
        assert "metrics 1-1 of 1" in _text(app, "#metrics-info")

        await pilot.press("2")
        assert app.query_one("#views", TabbedContent).active == "system"
        assert "of 3" in _text(app, "#system-info")

        await pilot.press("3")
        await pilot.pause()
        log = app.query_one("#log", Log)
        assert any("biased start" in line and "segment 0" in line for line in log.lines)

        await pilot.press("4")
        assert two_runs[0] in _text(app, "#overview-text")

        await pilot.press("slash", *two_runs[1][-6:], "enter")
        assert table.row_count == 1
    assert _snapshot(tmp_path) == before


async def test_live_run_updates_and_dies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        assert app.query_one("#runs", DataTable).row_count == 0

        run_id = biased.new_id()
        process = _toy(tmp_path, run_id, 13, "hang")
        _wait_for_line(process, "hanging")
        # The flush thread writes within its interval
        deadline = time.monotonic() + WAIT
        while len(biased.load(run_id, tmp_path).metric_records()) < 13:
            assert time.monotonic() < deadline
            time.sleep(0.2)
        app.poll()
        await pilot.pause()
        assert app.highlighted == run_id
        assert app.streams[run_id].visible()[-1]["step"] == 13

        # A resume from the checkpoint at 10 redraws without the superseded steps
        process.kill()
        process.wait(WAIT)
        assert _toy(tmp_path, run_id, 11, "finish", "resume").wait(WAIT) == 0
        app.poll()
        assert [r["step"] for r in app.streams[run_id].visible()] == list(range(1, 12))

        # SIGKILL leaves a stale heartbeat
        second = biased.new_id()
        process = _toy(tmp_path, second, 3, "hang")
        _wait_for_line(process, "hanging")
        process.kill()
        process.wait(WAIT)
        monkeypatch.setattr(fmt, "HEARTBEAT_TIMEOUT", 0.5)
        time.sleep(1.0)
        app.poll()
        await pilot.pause()
        table = app.query_one("#runs", DataTable)
        assert str(table.get_row(second)[2]) == "dead"


def _fake_runs(root: Path, count: int) -> None:
    for _ in range(count):
        run_id = fmt.new_id()
        directory = root / run_id
        directory.mkdir(parents=True)
        meta = {"format": fmt.FORMAT, "id": run_id, "kind": "train", "created": fmt.now_iso()}
        meta |= {"parents": [], "group": "g", "tags": [], "directions": {}}
        (directory / fmt.RUN_JSON).write_text(json.dumps(meta))
        status = {"state": "finished", "heartbeat": time.time()}
        (directory / fmt.STATUS_JSON).write_text(json.dumps(status))
        (directory / fmt.SUMMARY_JSON).write_text("{}")


async def test_a_thousand_runs_open_within_a_second(tmp_path: Path) -> None:
    _fake_runs(tmp_path, 1000)

    start = time.perf_counter()
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        elapsed = time.perf_counter() - start
        assert app.query_one("#runs", DataTable).row_count == 1000
    assert elapsed < 1.0, elapsed


def test_index_reads_only_unfinished_statuses(tmp_path: Path) -> None:
    _fake_runs(tmp_path, 3)
    index = Index(tmp_path)
    assert index.refresh()
    assert not index.refresh()


def test_logs_show_what_a_terminal_shows() -> None:
    text = "a 10%\r a 50%\r a 100%\n\x1b[Ab\x1b[0m\n\r\n"
    assert as_terminal_shows(text) == " a 100%\nb\n\n"
