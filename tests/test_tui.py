"""The explorer over toy runs, driven by Textual's pilot."""

import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from textual import events
from textual.geometry import Offset, Region
from textual.selection import Selection
from textual.widgets import Input, Label, Static
from toyrun import WAIT, start_toy, wait_for_line

import biased
from biased.core import settings
from biased.core.clock import now_iso
from biased.core.ids import new_id
from biased.core.layout import RunLayout, layout
from biased.core.schema import RunMeta, Status
from biased.store.reader import Index
from biased.tui.app import Explorer, terminal_theme
from biased.tui.logtext import as_terminal_shows
from biased.tui.series import aggregate, smoothed
from biased.tui.settings import tui
from biased.tui.views.compare import CompareTable, CompareView, compared
from biased.tui.views.metrics import MetricsView, groups
from biased.tui.views.overview import OverviewText, OverviewView, section, shorten
from biased.tui.views.system import SystemView
from biased.tui.widgets import (
    Chart,
    ChartGrid,
    HelpScreen,
    LogView,
    Marker,
    RunsTable,
    Scale,
    ScrollPane,
    plotext_colour,
)

SIZE = (180, 50)
DEMO = Path(__file__).with_name("demo.py")


def _text(app: Explorer, selector: str, width: int = SIZE[0]) -> str:
    console = Console(width=width, file=io.StringIO(), record=True)
    console.print(app.query_one(selector, Static).content)
    return console.export_text()


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}


@pytest.fixture
def two_runs(tmp_path: Path) -> list[str]:
    ids = [biased.new_id(), biased.new_id()]
    for run_id, steps in zip(ids, (12, 20), strict=True):
        assert start_toy(tmp_path, run_id, steps, "finish").wait(WAIT) == 0
    return ids


def _header(app: Explorer) -> str:
    return _text(app, "#main-header")


async def test_views_and_vim_keys(
    tmp_path: Path, two_runs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("COLORFGBG", raising=False)
    before = _snapshot(tmp_path)
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        table = app.query_one(RunsTable)
        assert table.row_count == 2
        # The newest run is listed first and highlighted; the overview opens first
        assert app.highlighted == two_runs[1]
        assert isinstance(app.view, OverviewView)
        overview = app.query_one(OverviewText)
        assert two_runs[1] in overview.text(overview.size.width).plain

        # The overview's text can be selected and copied, such as the run id
        lines = overview.text(overview.size.width).plain.splitlines()
        row = next(n for n, line in enumerate(lines) if two_runs[1] in line)
        column = lines[row].index(two_runs[1])
        end = Offset(column + len(two_runs[1]), row)
        app.screen.selections = {overview: Selection(Offset(column, row), end)}
        await pilot.press("ctrl+c")
        assert app.clipboard == two_runs[1]

        # A double-click selects the word under it, not the whole overview
        app.screen.clear_selection()
        x, y = overview.region.x + column + 1, overview.region.y + row
        overview.post_message(
            events.Click(overview, column + 1, row, 0, 0, 1, False, False, False, x, y, chain=2)
        )
        await pilot.pause()
        assert app.screen.get_selected_text() == two_runs[1]

        await pilot.press("tab", "tab")
        assert isinstance(app.view, MetricsView)
        assert "[1-2 of 2]" in _header(app)
        await pilot.press("space", "j", "space")
        # The rows the cursor moved between are restyled before they are redrawn
        state = [
            table.get_row(run_id)[3].get_style_at_offset(app.console, 1) for run_id in two_runs
        ]
        assert [style.dim for style in state] == [False, True]
        # Each selected run takes the first palette colour free, in its mark and its lines
        colours = list(zip(two_runs[::-1], tui().palette[:2], strict=True))
        assert list(app.selected.items()) == colours
        assert app.highlighted == two_runs[0]
        await pilot.press("ctrl+x", "ctrl+x")
        assert app.axis == "epoch"
        await pilot.press("ctrl+shift+x")
        assert app.axis == "time"
        await pilot.press("ctrl+x")

        # Two metrics take two rows of one chart, until the grid is resized
        grid = app.query_one("#metrics ChartGrid", ChartGrid)
        assert grid.shape() == (2, 1)
        assert [chart.display for chart in grid.charts] == [True] * 2 + [False] * 7
        await pilot.press("c", "r")
        assert grid.shape() == (3, 2) and len(grid.charts) == 6

        # Two metrics in a 3x2 grid: right moves, down meets an empty slot and stays
        await pilot.press("enter", "l", "j")
        assert app.focused is grid.charts[1]
        await pilot.press("slash", *"loss", "enter")
        assert "[1-1 of 1 filtered from 2 total]" in _header(app)
        # Resizing replaces the focused chart; the focus stays on the charts, not the filter
        await pilot.press("C")
        assert app.focused is grid.charts[0]
        # A filter that matches nothing says so; reopening the filter selects its text
        await pilot.press("slash", "z", "enter")
        assert 'No metrics match "z" (2 in the shown runs)' in _text(app, "#metrics Placeholder")
        await pilot.press("slash", "backspace", "enter")
        assert not app.query_one("#metrics Placeholder").has_class("-shown")
        # The filter is a regular expression; one that does not compile matches literally
        field = app.query_one("#metrics Input", Input)
        field.value = "^(epoch|lr)$"
        await pilot.pause()
        assert "[1-1 of 1 filtered from 2 total]" in _header(app)
        field.value = "loss("
        await pilot.pause()
        assert 'No metrics match "loss("' in _text(app, "#metrics Placeholder")
        field.value = ""
        await pilot.pause()

        # The overview scrolls with vim keys once it is taller than the terminal
        await pilot.resize_terminal(SIZE[0], 12)
        await pilot.press("shift+tab", "shift+tab", "j", "j")
        assert app.query_one(ScrollPane).scroll_y == 2
        assert "[3-" in _header(app)
        # Only the metric charts use the x-axis
        assert "[x:" not in _text(app, "#status-left")
        await pilot.resize_terminal(*SIZE)

        await pilot.press("tab", "tab", "tab")
        assert isinstance(app.view, SystemView)
        assert "of 3]" in _header(app)
        await pilot.press("tab")
        await pilot.pause()
        log = app.query_one(LogView)
        assert any("biased start" in line and "segment 0" in line for line in log.lines)
        await pilot.press("tab")
        assert isinstance(app.view, OverviewView)

        await pilot.press("question_mark")
        assert isinstance(app.screen, HelpScreen)
        assert {"c/C", "j/k", "tab/shift+tab"} <= {
            keys for _, rows in app.screen.sections for keys, _ in rows
        }
        await pilot.press("question_mark")
        assert not isinstance(app.screen, HelpScreen)

        assert app.theme == "ansi-dark"
        await pilot.press("t")
        assert app.theme == "ansi-light"
        marks = [str(table.get_row(run_id)[0]).strip() for run_id in two_runs]
        assert marks == [tui().runs.selected] * 2
        await pilot.press("u")
        mark = table.get_row(two_runs[0])[0]
        assert str(mark).strip() == tui().runs.unselected and not mark.style

        await pilot.press("escape", "slash", *two_runs[1][-6:], "enter")
        assert table.row_count == 1
        await pilot.press("left_square_bracket")
        assert not app.query_one("#runs-pane").display
    assert _snapshot(tmp_path) == before


def test_compared_keeps_the_fields_that_differ() -> None:
    runs = [{"id": "a", "lr": 0.1, "depth": 2}, {"id": "b", "lr": 0.2, "depth": 2, "seed": 1}]
    assert compared(runs, differing_only=True) == [
        ("id", ["a", "b"]),
        ("lr", [0.1, 0.2]),
        ("seed", [None, 1]),
    ]
    assert len(compared(runs, differing_only=False)) == 4
    # One run has nothing to differ from, so every field shows
    assert len(compared(runs[:1], differing_only=True)) == 3


async def test_compare_shows_the_selected_runs_side_by_side_and_sorts_them(
    tmp_path: Path, two_runs: list[str]
) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("space", "j", "space", "tab")
        assert isinstance(app.view, CompareView)
        table = app.query_one(CompareTable)
        columns = [str(column.label) for column in table.ordered_columns]
        assert columns == ["field", *(run_id[-8:] for run_id in two_runs[::-1])]
        rows = [str(row.key.value) for row in table.ordered_rows]
        # The runs share their config, so only identity and summary differ
        assert "summary.loss.last" in rows and "config.lr" not in rows
        assert "2 runs" in _header(app)

        # s sorts the runs by the field under the cursor, again reverses
        await pilot.press("enter")
        table.move_cursor(row=rows.index("summary.loss.last"))
        await pilot.press("s")
        assert [c.key.value for c in table.ordered_columns][1:] == two_runs[::-1]
        await pilot.press("s")
        assert [c.key.value for c in table.ordered_columns][1:] == two_runs
        assert "sorted by summary.loss.last desc" in _header(app)
        assert table.cursor_row == rows.index("summary.loss.last")

        await pilot.press("a")
        assert "config.lr" in [str(row.key.value) for row in table.ordered_rows]


async def test_compare_keeps_its_scroll_across_redraws(tmp_path: Path, two_runs: list[str]) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.press("space", "j", "space", "tab", "a", "enter")
        table = app.query_one(CompareTable)
        await pilot.pause()
        assert table.max_scroll_x > 0 and table.max_scroll_y > 0
        table.scroll_to(table.max_scroll_x, table.max_scroll_y, animate=False)
        await pilot.pause()
        before = table.scroll_offset

        app.redraw()
        await pilot.pause()
        assert table.scroll_offset == before


def test_aggregate_averages_lines_within_their_own_range() -> None:
    xs, mean, std = aggregate([([0, 2], [0.0, 2.0]), ([1, 2, 3], [3.0, 4.0, 5.0]), ([], [])])
    assert xs == [0, 1, 2, 3]
    # At x=1 the first line is interpolated to 1.0; at 0 and 3 one line counts
    assert mean == [0.0, 2.0, 3.0, 5.0]
    assert std == [0.0, 1.0, 1.0, 0.0]
    assert aggregate([]) == ([], [], [])


def test_groups_ignore_the_named_config_keys() -> None:
    configs = {
        "a": {"id": "a", "config.lr": 0.1, "config.seed": 1},
        "b": {"id": "b", "config.lr": 0.1, "config.seed": 2},
        "c": {"id": "c", "config.lr": 0.2, "config.seed": 1},
    }
    assert groups(configs, ["seed"]) == [["a", "b"], ["c"]]
    assert groups(configs, []) == [["a"], ["b"], ["c"]]


async def test_m_averages_runs_that_differ_only_in_their_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for lr, seed in ((0.1, 1), (0.1, 2), (0.2, 1)):
        with biased.start(tmp_path, config={"lr": lr, "seed": seed}) as run:
            for step in range(1, 6):
                run.log({"loss": lr * seed / step}, step=step)
    markers: list[Marker] = []
    line = Chart.line

    def record(chart: Chart, *args: Any) -> None:
        markers.append(args[5] if len(args) > 5 else Marker.SOLID)
        line(chart, *args)

    monkeypatch.setattr(Chart, "line", record)
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("space", "j", "space", "j", "space", "tab", "tab")
        assert isinstance(app.view, MetricsView)
        markers.clear()
        await pilot.press("m")
        assert "[grouped]" in _text(app, "#status-left")
        assert "2 groups of 3 runs" in _header(app)
        # Selected newest first: the single run draws its line, the pair its spread and mean
        assert markers == [Marker.SOLID, Marker.DOTTED, Marker.DOTTED, Marker.SOLID]
        await pilot.press("m")
        assert "[grouped]" not in _text(app, "#status-left")


async def test_the_overview_draws_the_lineage_of_a_run_with_relatives(tmp_path: Path) -> None:
    with biased.start(tmp_path) as base:
        path = base.staging("w.pt")
        path.write_bytes(b"w")
        base.save_checkpoint(path, move=True)
    with biased.start(tmp_path, kind="finetune", parents=[base.id]) as child:
        pass
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert app.highlighted == child.id
        overview = app.query_one(OverviewText)
        text = overview.text(overview.size.width).plain
        assert "Lineage [2 items]" in text
        assert f"`-- {child.id[-8:]}" in text and "finetune finished  (this run)" in text


async def test_y_switches_the_charts_to_a_log_scale_without_values_up_to_zero(
    tmp_path: Path, two_runs: list[str]
) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("tab", "tab")
        assert isinstance(app.view, MetricsView)
        assert "[y: linear]" in _text(app, "#status-left")

        # The toy's epoch starts at 0, which a log chart cannot draw
        await pilot.press("y")
        await pilot.pause()
        assert app.scale is Scale.LOG
        assert "[y: log]" in _text(app, "#status-left")
        grid = app.query_one("#metrics ChartGrid", ChartGrid)
        shown = [chart for chart in grid.charts if chart.display]
        assert "epoch" in [str(chart.query_one(Label).content) for chart in shown]
        # The app has painted them once; a repaint builds them again
        for chart in shown:
            chart.plot.render()

        await pilot.press("Y")
        assert app.scale is Scale.LINEAR


async def test_x_cycles_the_smoothing_of_every_chart_line(
    tmp_path: Path, two_runs: list[str]
) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("tab", "tab")
        assert "[smoothing: 0]" in _text(app, "#status-left")
        await pilot.press("x", "x")
        assert app.smoothing == tui().smoothing[2]
        assert f"[smoothing: {tui().smoothing[2]:g}]" in _text(app, "#status-left")
        # Back from the first wraps around to the last
        await pilot.press("X", "X", "X")
        assert app.smoothing == tui().smoothing[-1]


def test_smoothing_averages_the_past_without_bias_towards_zero() -> None:
    assert smoothed([1.0, 2.0, 3.0], 0.0) == [1.0, 2.0, 3.0]
    assert smoothed([4.0, 4.0], 0.9) == pytest.approx([4.0, 4.0])
    assert smoothed([0.0, 1.0], 0.5) == pytest.approx([0.0, 2 / 3])
    # A non-finite value stays, and the average goes on past it
    out = smoothed([1.0, math.nan, 1.0], 0.5)
    assert math.isnan(out[1]) and out[2] == pytest.approx(1.0)


def test_overview_sections_count_their_items_and_blank_none() -> None:
    assert section("Status", {"reason": None}, 40).plain == "Status [1 item]\nreason  \n\n"
    assert section("Run", {"tags": ["a", "b"], "segments": 2}, 40).plain.startswith(
        "Run [2 items]\ntags      a, b\n"
    )


def test_long_overview_values_wrap_in_their_column() -> None:
    lines = section("Run", {"argv": "word " * 30}, 60).plain.splitlines()
    rows = lines[1:-1]
    assert len(rows) > 1
    assert all(len(line) <= 60 for line in lines)
    assert rows[0].startswith("argv  word")
    assert all(line.startswith(" " * len("argv  ")) for line in rows[1:])


def test_long_overview_keys_keep_both_ends() -> None:
    assert shorten("optimizer.scheduler.warmup_steps", 40) == "optimizer.scheduler.warmup_steps"
    assert shorten("optimizer.optimizer.lr", 15) == "optimi...zer.lr"


async def test_a_long_status_line_ends_in_an_ellipsis_apart_from_the_help(tmp_path: Path) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=(40, 10)) as pilot:
        await pilot.pause()
        status = app.query_one("#status-left", Static)
        line = status.render_lines(Region(0, 0, status.outer_size.width, 1))[0].text
        assert line.endswith("\u2026  ")


def test_the_demo_records_a_sweep_a_failure_and_a_finetune(tmp_path: Path) -> None:
    subprocess.run([sys.executable, str(DEMO), str(tmp_path)], check=True, capture_output=True)
    table = biased.runs(tmp_path)
    assert list(table["state"]) == ["finished"] * 3 + ["failed", "finished"]
    finetune = table.iloc[-1]
    assert finetune["kind"] == "finetune" and finetune["parents"] == [table["id"].iloc[0]]


def test_charts_draw_runs_in_their_terminal_colour_numbers() -> None:
    # plotext would draw the name "yellow" in bright blue
    assert [plotext_colour(c) for c in ("blue", "yellow", "bright_yellow")] == [4, 3, 11]
    with pytest.raises(ValueError, match="not a terminal colour"):
        plotext_colour("#ff0000")


def test_the_theme_follows_the_terminal_background() -> None:
    assert terminal_theme({}) == "ansi-dark"
    assert terminal_theme({"COLORFGBG": "0;15"}) == "ansi-light"
    assert terminal_theme({"COLORFGBG": "15;default;0"}) == "ansi-dark"


async def test_narrow_terminals_hide_the_runs(tmp_path: Path) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        assert not app.query_one("#runs-pane").display


async def test_live_run_updates_and_dies(tmp_path: Path) -> None:
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        assert app.query_one(RunsTable).row_count == 0

        run_id = biased.new_id()
        process = start_toy(tmp_path, run_id, 13, "hang")
        wait_for_line(process, "hanging")
        # The flush thread writes within its interval
        deadline = time.monotonic() + WAIT
        while len(biased.load(run_id, tmp_path).metrics()) < 13:
            assert time.monotonic() < deadline
            time.sleep(0.2)
        app.poll()
        await pilot.pause()
        assert app.highlighted == run_id
        # The poll after the run appears reads the highlighted run's streams
        app.poll()
        assert app.streams[run_id].metric_records()[-1]["step"] == 13

        # A resume from the checkpoint at 10 redraws without the superseded steps
        process.kill()
        process.wait(WAIT)
        assert start_toy(tmp_path, run_id, 11, "finish").wait(WAIT) == 0
        app.poll()
        assert [r["step"] for r in app.streams[run_id].metric_records()] == list(range(1, 12))

        # SIGKILL leaves a stale heartbeat
        second = biased.new_id()
        process = start_toy(tmp_path, second, 3, "hang")
        wait_for_line(process, "hanging")
        process.kill()
        process.wait(WAIT)
        time.sleep(1.5)
        app.poll()
        await pilot.pause()
        table = app.query_one(RunsTable)
        assert str(table.get_row(second)[3]).strip() == "dead"


def _fake_runs(root: Path, count: int) -> None:
    for _ in range(count):
        run_id = new_id()
        directory = root / run_id
        directory.mkdir(parents=True)
        run = RunLayout(directory)
        meta: RunMeta = {
            "format": layout().version,
            "id": run_id,
            "kind": "train",
            "created": now_iso(),
            "parents": [],
            "tags": [],
            "directions": {},
        }
        run.run.write_text(json.dumps(meta))
        status: Status = {
            "state": "finished",
            "segment": 0,
            "host": "h",
            "pid": 1,
            "started": meta["created"],
            "ended": meta["created"],
            "reason": None,
            "traceback": None,
            "heartbeat": time.time(),
            "heartbeat_interval": 5.0,
        }
        run.status.write_text(json.dumps(status))
        run.summary.write_text("{}")


async def test_a_thousand_runs_open_within_two_seconds(tmp_path: Path) -> None:
    _fake_runs(tmp_path, 1000)

    start = time.perf_counter()
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        elapsed = time.perf_counter() - start
        assert app.query_one(RunsTable).row_count == 1000
    assert elapsed < 2.0, elapsed


async def test_rebuilding_the_run_list_never_shows_another_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_runs(tmp_path, 2)
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        app.query_one(RunsTable).move_cursor(row=1)
        await pilot.pause()
        second = app.highlighted

        # A heartbeat rebuilds the list; a redraw of the top run would reset the chart page
        drawn: list[str | None] = []
        redraw = app.redraw
        monkeypatch.setattr(app, "redraw", lambda: (drawn.append(app.highlighted), redraw()))
        app._fill_table()
        await pilot.pause()
        assert drawn == []
        assert app.highlighted == second

        # Filtering the highlighted run out highlights the run that is left
        first = next(run_id for run_id in app.index.entries if run_id != second)
        app.query_one("#runs-filter", Input).value = first
        await pilot.pause()
        assert app.highlighted == first

        # Field terms filter on the config and summary
        app.query_one("#runs-filter", Input).value = "summary.loss.last<0 state=finished"
        await pilot.pause()
        assert app.query_one(RunsTable).row_count == 0
        app.query_one("#runs-filter", Input).value = "state=finished"
        await pilot.pause()
        assert app.query_one(RunsTable).row_count == 2


async def test_a_poll_after_the_app_closes_does_nothing(tmp_path: Path) -> None:
    _fake_runs(tmp_path, 2)
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
    # The interval timer can queue a poll that runs once the widgets are gone
    app.poll()


def test_index_reads_only_unfinished_statuses(tmp_path: Path) -> None:
    _fake_runs(tmp_path, 3)
    index = Index(tmp_path)
    assert index.refresh()
    assert not index.refresh()


def test_logs_show_what_a_terminal_shows() -> None:
    text = "a 10%\r a 50%\r a 100%\n\x1b[Ab\x1b[0m\n\r\n"
    assert as_terminal_shows(text) == " a 100%\nb\n\n"


async def test_the_keymap_rebinds_keys_and_the_help_shows_them(
    tmp_path: Path, test_settings: Path
) -> None:
    with test_settings.open("a") as file:
        file.write('[tui.keymap]\nnext-view = "w"\n')
    settings.reload()
    app = Explorer(tmp_path)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("w", "w")
        assert isinstance(app.view, MetricsView)
        await pilot.press("question_mark")
        assert isinstance(app.screen, HelpScreen)
        assert "w/shift+tab" in {keys for _, rows in app.screen.sections for keys, _ in rows}
