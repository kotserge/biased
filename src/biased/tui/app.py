"""The Textual app: a run panel on the left, one view of the highlighted run on the right.

Polls the files it shows every :data:`POLL_INTERVAL` seconds and writes nothing.
"""

import math
from pathlib import Path
from typing import ClassVar

import yaml
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Input, Log, Static, TabbedContent, TabPane
from textual_plotext import PlotextPlot

from biased import format as fmt
from biased.read import StoredRun, describe, log_files
from biased.tui.data import (
    LOG_TAIL_BYTES,
    STEP,
    Index,
    Streams,
    as_terminal_shows,
    label_markers,
)

POLL_INTERVAL = 2.0
# Runs table rows are rebuilt at least every this many polls, to update ages
REBUILD_EVERY = 15
# Points per line; longer series are thinned evenly before plotting
MAX_POINTS = 2000
VIEWS = ("metrics", "system", "logs", "overview")
SHORT_ID = 8
# Run panel columns and their widths; fixed widths spare measuring every cell
COLUMNS = ((" ", 1), ("kind", 9), ("state", 11), ("age", 4), ("group", 14), ("id", SHORT_ID))


def _thin(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    stride = math.ceil(len(xs) / MAX_POINTS) if xs else 1
    return xs[::stride], ys[::stride]


class Explorer(App[None]):
    """Browse the runs under ``root``.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    """

    TITLE = "biased"
    CSS = """
    #left { width: 58; }
    #views { width: 1fr; }
    #runs { height: 1fr; }
    .grid { height: 1fr; grid-size: 2 2; }
    .info { height: 1; color: $text-muted; }
    #log { height: 1fr; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "quit", "Quit"),
        Binding("slash", "focus_search", "Search"),
        Binding("escape", "focus_runs", "Runs", show=False),
        Binding("space", "toggle_select", "Select"),
        Binding("c", "clear_selection", "Clear"),
        Binding("1", "view('metrics')", "Metrics"),
        Binding("2", "view('system')", "System"),
        Binding("3", "view('logs')", "Logs"),
        Binding("4", "view('overview')", "Overview"),
        Binding("x", "cycle_axis", "X-axis"),
        Binding("f", "focus_filter", "Filter"),
        Binding("plus", "resize(0, 1)", "Cols+"),
        Binding("minus", "resize(0, -1)", "Cols-"),
        Binding("right_square_bracket", "resize(1, 0)", "Rows+"),
        Binding("left_square_bracket", "resize(-1, 0)", "Rows-"),
        Binding("n", "page(1)", "Next"),
        Binding("p", "page(-1)", "Prev"),
        Binding("r", "cycle_log", "Rank/host"),
    ]

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.index = Index(root)
        self.streams: dict[str, Streams] = {}
        self.highlighted: str | None = None
        self.selected: list[str] = []
        self.search = ""
        self.metric_filter = ""
        self.axis = STEP
        self.rows, self.cols = 2, 2
        self.page = 0
        self.log_choice = 0
        self._log_tail: fmt.Tail | None = None
        self._polls = 0

    # __ Layout _______

    def compose(self) -> ComposeResult:
        """The run panel, the four views and the key footer."""
        with Horizontal():
            with Vertical(id="left"):
                yield Input(placeholder="search id, kind, group, tags  (/)", id="search")
                yield DataTable(id="runs", cursor_type="row", zebra_stripes=True)
            with TabbedContent(id="views", initial="metrics"):
                with TabPane("Metrics", id="metrics"):
                    yield Input(placeholder="filter metrics  (f)", id="metric-filter")
                    yield Static(id="metrics-info", classes="info")
                    yield Grid(*self._new_plots(), id="metric-grid", classes="grid")
                with TabPane("System", id="system"):
                    yield Static(id="system-info", classes="info")
                    yield Grid(*self._new_plots(), id="system-grid", classes="grid")
                with TabPane("Logs", id="logs"):
                    yield Static(id="log-info", classes="info")
                    yield Log(id="log", max_lines=20000)
                with TabPane("Overview", id="overview"):
                    with VerticalScroll():
                        yield Static(id="overview-text")
        yield Footer()

    def on_mount(self) -> None:
        """Read the runs and start polling."""
        table = self.query_one("#runs", DataTable)
        for label, width in COLUMNS:
            table.add_column(label, width=width)
        self.index.refresh()
        self._fill_table()
        table.focus()
        self.set_interval(POLL_INTERVAL, self.poll)

    def _new_plots(self) -> list[PlotextPlot]:
        return [PlotextPlot() for _ in range(self.rows * self.cols)]

    async def _build_grids(self) -> None:
        for grid in self.query(".grid").results(Grid):
            await grid.remove_children()
            grid.styles.grid_size_columns = self.cols
            grid.styles.grid_size_rows = self.rows
            await grid.mount_all(self._new_plots())

    # __ Run panel _______

    def _fill_table(self) -> None:
        table = self.query_one("#runs", DataTable)
        table.clear()
        entries = [e for e in self.index.entries.values() if e.matches(self.search)]
        for entry in reversed(entries):
            meta = entry.meta
            cells = (
                "*" if entry.id in self.selected else " ",
                meta["kind"],
                str(entry.state()),
                fmt.age(meta["created"]),
                meta["group"],
                entry.id[-SHORT_ID:],
            )
            # Text cells skip Rich's markup parsing, the bulk of filling 1000 rows
            table.add_row(*map(Text, cells), key=entry.id)
        if self.highlighted is not None and self.highlighted in table.rows:
            table.move_cursor(row=table.get_row_index(self.highlighted))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Show the highlighted run in the main window."""
        run_id = event.row_key.value
        if run_id == self.highlighted:
            return
        self.highlighted = run_id
        self.log_choice = 0
        self._log_tail = None
        self.redraw()

    def on_input_changed(self, event: Input.Changed) -> None:
        """Apply the run search or the metric filter as it is typed."""
        if event.input.id == "search":
            self.search = event.value
            self._fill_table()
        else:
            self.metric_filter = event.value
            self.page = 0
            self.redraw()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter in either input returns to the run panel."""
        self.action_focus_runs()

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        """Draw the view that became visible."""
        self.page = 0
        self.redraw()

    # __ Actions _______

    def action_focus_search(self) -> None:
        """Focus the run search."""
        self.query_one("#search", Input).focus()

    def action_focus_runs(self) -> None:
        """Focus the run panel."""
        self.query_one("#runs", DataTable).focus()

    def action_focus_filter(self) -> None:
        """Show the metrics view and focus its filter."""
        self.query_one("#views", TabbedContent).active = "metrics"
        self.query_one("#metric-filter", Input).focus()

    def action_toggle_select(self) -> None:
        """Add the highlighted run to the overlaid runs, or remove it."""
        if self.highlighted is None:
            return
        if self.highlighted in self.selected:
            self.selected.remove(self.highlighted)
        else:
            self.selected.append(self.highlighted)
        table = self.query_one("#runs", DataTable)
        mark = "*" if self.highlighted in self.selected else " "
        table.update_cell(self.highlighted, table.ordered_columns[0].key, mark)
        self.redraw()

    def action_clear_selection(self) -> None:
        """Overlay no runs but the highlighted one."""
        self.selected.clear()
        self._fill_table()
        self.redraw()

    def action_view(self, view: str) -> None:
        """Switch the main window to ``view``."""
        if view not in VIEWS:
            raise ValueError(f"unsupported view: {view}")
        self.query_one("#views", TabbedContent).active = view

    def action_cycle_axis(self) -> None:
        """Plot metrics against the next x-axis."""
        axes = list(dict.fromkeys(a for run_id in self._shown() for a in self._load(run_id).axes()))
        axes = axes or [STEP]
        self.axis = axes[(axes.index(self.axis) + 1) % len(axes)] if self.axis in axes else STEP
        self.redraw()

    async def action_resize(self, rows: int, cols: int) -> None:
        """Change the chart grid by ``rows`` and ``cols``, each kept in 1..6."""
        self.rows = min(max(self.rows + rows, 1), 6)
        self.cols = min(max(self.cols + cols, 1), 6)
        self.page = 0
        await self._build_grids()
        self.redraw()

    def action_page(self, delta: int) -> None:
        """Show the next or previous page of charts."""
        self.page = max(self.page + delta, 0)
        self.redraw()

    def action_cycle_log(self) -> None:
        """Show the log of the next rank or host."""
        self.log_choice += 1
        self._log_tail = None
        self.redraw()

    # __ Data _______

    def _shown(self) -> list[str]:
        """The runs overlaid in the metrics view: the selection, else the highlighted run."""
        if self.selected:
            return list(self.selected)
        return [self.highlighted] if self.highlighted else []

    def _load(self, run_id: str) -> Streams:
        if run_id not in self.streams:
            self.streams[run_id] = Streams(self.root / run_id)
            self.streams[run_id].refresh()
        return self.streams[run_id]

    def poll(self) -> None:
        """Read what changed on disk and redraw the visible view if needed."""
        self._polls += 1
        changed = self.index.refresh()
        if changed or self._polls % REBUILD_EVERY == 0:
            self._fill_table()
        for run_id in set(self._shown()) | ({self.highlighted} - {None}):
            assert run_id is not None
            changed |= self._load(run_id).refresh()
        if self._view() == "logs":
            self._append_log()
        elif changed:
            self.redraw()

    def _view(self) -> str:
        return self.query_one("#views", TabbedContent).active

    # __ Views _______

    def redraw(self) -> None:
        """Draw the active view from what is already read."""
        match self._view():
            case "metrics":
                self._draw_metrics()
            case "system":
                self._draw_system()
            case "logs":
                self._append_log()
            case "overview":
                self._draw_overview()
            case view:
                raise ValueError(f"unsupported view: {view}")

    def _page(self, count: int) -> tuple[int, int]:
        """The first and last index shown of ``count`` charts; clamps :attr:`page`."""
        per_page = self.rows * self.cols
        self.page = min(self.page, max(math.ceil(count / per_page) - 1, 0))
        start = self.page * per_page
        return start, min(start + per_page, count)

    def _plots(self, grid_id: str) -> list[PlotextPlot]:
        return list(self.query_one(grid_id, Grid).query(PlotextPlot).results(PlotextPlot))

    def _draw_metrics(self) -> None:
        runs = self._shown()
        names = list(dict.fromkeys(n for run_id in runs for n in self._load(run_id).metric_names()))
        names = [name for name in names if self.metric_filter.lower() in name.lower()]
        start, end = self._page(len(names))
        info = f"x: {self.axis}   runs: {len(runs)}   metrics {start + 1}-{end} of {len(names)}"
        self.query_one("#metrics-info", Static).update(info)

        shown = names[start:end]
        for slot, plot in enumerate(self._plots("#metric-grid")):
            plt = plot.plt
            plt.clear_figure()
            if slot < len(shown):
                plt.title(shown[slot])
                plt.xlabel("time [min]" if self.axis == "time" else self.axis)
                for run_id in runs:
                    created = fmt.parse_iso(self.index.entries[run_id].meta["created"])
                    xs, ys = _thin(*self._load(run_id).series(shown[slot], self.axis, created))
                    if xs:
                        plt.plot(xs, ys, label=run_id[-SHORT_ID:] if len(runs) > 1 else None)
            plot.refresh()

    def _draw_system(self) -> None:
        plots = self._plots("#system-grid")
        charts: list[tuple[str, str]] = []
        streams = self._load(self.highlighted) if self.highlighted else None
        if streams is not None:
            for host, samples in streams.system.items():
                quantities = dict.fromkeys(q for sample in samples for q in sample["values"])
                charts += [(host, quantity) for quantity in quantities]
        start, end = self._page(len(charts))
        self.query_one("#system-info", Static).update(f"charts {start + 1}-{end} of {len(charts)}")

        shown = charts[start:end]
        for slot, plot in enumerate(plots):
            plt = plot.plt
            plt.clear_figure()
            if streams is not None and slot < len(shown):
                host, quantity = shown[slot]
                samples = streams.system[host]
                origin = samples[0]["time"]
                points = [(s["time"], s["values"].get(quantity)) for s in samples]
                xs = [(t - origin) / 60 for t, v in points if v is not None]
                ys = [v for _, v in points if v is not None]
                plt.title(f"{host} {quantity}")
                plt.xlabel("time [min]")
                plt.plot(*_thin(xs, ys))
            plot.refresh()

    def _append_log(self) -> None:
        log = self.query_one("#log", Log)
        if self.highlighted is None:
            return
        if self._log_tail is None:
            log.clear()
            files = log_files(self.root / self.highlighted)
            if not files:
                self.query_one("#log-info", Static).update("no logs yet")
                return
            path = files[self.log_choice % len(files)]
            self.query_one("#log-info", Static).update(
                f"{path.name}   ({len(files)} logs, r for the next)"
            )
            self._log_tail = fmt.Tail(path, max(path.stat().st_size - LOG_TAIL_BYTES, 0))
        text = self._log_tail.read_bytes().decode(errors="replace")
        if text:
            log.write(label_markers(as_terminal_shows(text), self._load(self.highlighted).segments))

    def _draw_overview(self) -> None:
        widget = self.query_one("#overview-text", Static)
        if self.highlighted is None:
            widget.update("no run")
            return
        description = describe(
            StoredRun(self.root / self.highlighted), self.index.children(self.highlighted)
        )
        traceback = description.pop("traceback")
        text = yaml.safe_dump(description, sort_keys=False)
        if traceback:
            text += "traceback:\n" + traceback
        widget.update(Text(text))
