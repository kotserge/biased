"""The explorer's building blocks: run list, chart grid, log, scroll pane, help screen.

Widgets bind the vim keys that move within them; bindings sharing a description are listed
together in the help (``j/k``: "Down/up").
"""

import math
from collections.abc import Callable, Iterable
from typing import ClassVar, Protocol

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Grid, Vertical, VerticalScroll
from textual.coordinate import Coordinate
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import DataTable, Label, Log, Static
from textual_plotext import PlotextPlot

# Run colours as terminal (ANSI) colour names, so they follow the terminal's colour scheme
PALETTE = (
    "blue",
    "yellow",
    "green",
    "red",
    "magenta",
    "cyan",
    "bright_blue",
    "bright_yellow",
    "bright_green",
    "bright_red",
    "bright_magenta",
    "bright_cyan",
)
# Points per line; longer series are thinned evenly before plotting
MAX_POINTS = 2000
# Grid rows and columns stay within 1..MAX_GRID
MAX_GRID = 6
# Textual key names shown as typed
KEY_NAMES = {"question_mark": "?", "slash": "/", "escape": "esc", "left_square_bracket": "["}

# Descriptions shared by every pane, so the help lists their keys once
DOWN_UP = "Down/up: next run, chart or line"
TOP_BOTTOM = "First/last run, or top/bottom of the pane"
PAGE_DOWN_UP = "Page down/up"
NEXT_PREVIOUS = "Next/previous chart page; in Logs, next/previous rank"


def run_colour(position: int) -> str:
    """The Rich colour name of the run at ``position`` in the run list; neighbours differ."""
    return PALETTE[position % len(PALETTE)]


def plotext_colour(colour: str) -> str:
    """The plotext name of a :data:`PALETTE` colour (plotext writes ``bright_x`` as ``x+``)."""
    return colour.removeprefix("bright_") + "+" if colour.startswith("bright_") else colour


def thin(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """At most :data:`MAX_POINTS` evenly spaced points of a series."""
    stride = math.ceil(len(xs) / MAX_POINTS) if xs else 1
    return xs[::stride], ys[::stride]


def help_rows(bindings: Iterable[BindingType]) -> list[tuple[str, str]]:
    """``(keys, description)`` per distinct description, its keys joined by ``/`` in order."""
    rows: dict[str, list[str]] = {}
    for binding in bindings:
        assert isinstance(binding, Binding)
        keys = rows.setdefault(binding.description, [])
        name = KEY_NAMES.get(binding.key, binding.key)
        if name not in keys:
            keys.append(name)
    return [("/".join(keys), description) for description, keys in rows.items()]


class Cells(Protocol):
    """A builder of run list rows."""

    def __call__(self, run_id: str, *, on_cursor: bool) -> list[Text]:
        """The cells of ``run_id``, styled for the cursor row or not."""
        ...


class RunsTable(DataTable[Text]):
    """The run list, one row per run; :attr:`cells` restyles the rows the cursor moves between."""

    DEFAULT_CSS = """
    RunsTable { background: transparent; overflow-x: hidden; }
    RunsTable > .datatable--cursor, RunsTable:focus > .datatable--cursor {
        background: $block-cursor-background; color: $block-cursor-foreground; text-style: none;
    }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("j", "cursor_down", DOWN_UP),
        Binding("k", "cursor_up", DOWN_UP),
        Binding("g", "first", TOP_BOTTOM),
        Binding("G", "last", TOP_BOTTOM),
        Binding("ctrl+d", "page_down", PAGE_DOWN_UP),
        Binding("ctrl+u", "page_up", PAGE_DOWN_UP),
        Binding("enter", "app.focus_main", "Move the focus from the runs into the view"),
    ]

    cells: Cells | None = None

    def watch_cursor_coordinate(
        self, old_coordinate: Coordinate, new_coordinate: Coordinate
    ) -> None:
        """Restyle the rows the cursor leaves and enters before they are redrawn."""
        if old_coordinate.row != new_coordinate.row:
            self.restyle(old_coordinate.row)
            self.restyle(new_coordinate.row)
        super().watch_cursor_coordinate(old_coordinate, new_coordinate)

    def restyle(self, row: int) -> None:
        """Rebuild the cells of ``row``, if it exists, for whether the cursor is on it."""
        if self.cells is None or not 0 <= row < self.row_count:
            return
        key = self.ordered_rows[row].key
        assert key.value is not None
        cells = self.cells(key.value, on_cursor=row == self.cursor_row)
        for column, cell in zip(self.ordered_columns, cells, strict=True):
            self.update_cell(key, column.key, cell)

    def action_first(self) -> None:
        """Highlight the first run."""
        self.move_cursor(row=0)

    def action_last(self) -> None:
        """Highlight the last run."""
        self.move_cursor(row=self.row_count - 1)


class Chart(Vertical):
    """One focusable chart: its title on the first line, the plot below."""

    DEFAULT_CSS = """
    Chart { border: round $border-blurred; padding: 0 1; }
    Chart:focus { border: round $foreground; }
    Chart.-empty { visibility: hidden; }
    Chart > Label { text-style: bold; width: 1fr; }
    Chart > PlotextPlot { height: 1fr; }
    """
    can_focus = True

    def compose(self) -> ComposeResult:
        """The title and the plot."""
        yield Label()
        plot = PlotextPlot()
        # Plotext's "clear" theme draws on the terminal's own background
        plot.theme = "clear"
        yield plot

    @property
    def plot(self) -> PlotextPlot:
        """The plot widget."""
        return self.query_one(PlotextPlot)

    def set_title(self, title: str) -> None:
        """Show ``title`` above the plot."""
        self.query_one(Label).update(Text(title))


type Draw = Callable[[Chart, str], None]


class ChartGrid(Grid):
    """A paged grid of charts, one per name; ``h``/``j``/``k``/``l`` move between charts.

    Parameters
    ----------
    rows, cols : int
        The initial grid size.
    """

    DEFAULT_CSS = """
    ChartGrid { height: 1fr; grid-gutter: 1 2; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("h", "move(0, -1)", "Chart to the left/right"),
        Binding("l", "move(0, 1)", "Chart to the left/right"),
        Binding("j", "move(1, 0)", DOWN_UP),
        Binding("k", "move(-1, 0)", DOWN_UP),
        Binding("n", "page(1)", NEXT_PREVIOUS),
        Binding("N", "page(-1)", NEXT_PREVIOUS),
    ]

    class Paged(Message):
        """The grid showed another page."""

    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.rows, self.cols = rows, cols
        self.page = 0
        self.info = ""
        self._names: list[str] = []
        self._draw: Draw | None = None

    def compose(self) -> ComposeResult:
        """The charts of one page."""
        yield from self._new_charts()

    def on_mount(self) -> None:
        """Size the grid."""
        self._apply_size()

    def _new_charts(self) -> list[Chart]:
        return [Chart() for _ in range(self.rows * self.cols)]

    def _apply_size(self) -> None:
        self.styles.grid_size_columns = self.cols
        self.styles.grid_size_rows = self.rows

    @property
    def charts(self) -> list[Chart]:
        """The chart widgets, in reading order."""
        return list(self.query_children(Chart).results(Chart))

    async def resize(self, rows: int, cols: int) -> None:
        """Change the grid by ``rows`` and ``cols``, each kept within 1..:data:`MAX_GRID`."""
        self.rows = min(max(self.rows + rows, 1), MAX_GRID)
        self.cols = min(max(self.cols + cols, 1), MAX_GRID)
        self.page = 0
        await self.remove_children()
        self._apply_size()
        await self.mount_all(self._new_charts())
        self._render_page()

    def show(self, names: list[str], draw: Draw) -> None:
        """Chart ``names`` with ``draw``, one page at a time."""
        self._names, self._draw = names, draw
        self._render_page()

    def _render_page(self) -> None:
        per_page = self.rows * self.cols
        pages = max(math.ceil(len(self._names) / per_page), 1)
        self.page = min(self.page, pages - 1)
        start = self.page * per_page
        shown = self._names[start : start + per_page]
        for slot, chart in enumerate(self.charts):
            plt = chart.plot.plt
            plt.clear_figure()
            # The chart's border frames the plot; plotext's own frame would double it
            plt.frame(False)
            chart.set_title(shown[slot] if slot < len(shown) else "")
            chart.set_class(slot >= len(shown), "-empty")
            if slot < len(shown) and self._draw is not None:
                self._draw(chart, shown[slot])
            chart.plot.refresh()

        self.info = f"{start + 1 if shown else 0}-{start + len(shown)} of {len(self._names)}"
        if pages > 1:
            self.info += f"  p.{self.page + 1}/{pages}"

    def action_move(self, rows: int, cols: int) -> None:
        """Focus the neighbouring chart, unless that slot shows no metric."""
        charts = self.charts
        focused = self.screen.focused
        index = charts.index(focused) if isinstance(focused, Chart) and focused in charts else 0
        row = min(max(index // self.cols + rows, 0), self.rows - 1)
        col = min(max(index % self.cols + cols, 0), self.cols - 1)
        target = charts[row * self.cols + col]
        if not target.has_class("-empty"):
            target.focus()

    def action_page(self, delta: int) -> None:
        """Show the next or previous page."""
        self.page = max(self.page + delta, 0)
        self._render_page()
        self.post_message(self.Paged())


class LogView(Log):
    """A console log, scrolled with vim keys; ``n``/``N`` switch to another rank or host."""

    DEFAULT_CSS = """
    LogView { background: transparent; height: 1fr; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("j", "scroll_down", DOWN_UP),
        Binding("k", "scroll_up", DOWN_UP),
        Binding("g", "scroll_home", TOP_BOTTOM),
        Binding("G", "scroll_end", TOP_BOTTOM),
        Binding("ctrl+d", "page_down", PAGE_DOWN_UP),
        Binding("ctrl+u", "page_up", PAGE_DOWN_UP),
        Binding("n", "app.cycle_log(1)", NEXT_PREVIOUS),
        Binding("N", "app.cycle_log(-1)", NEXT_PREVIOUS),
    ]


class ScrollPane(VerticalScroll):
    """A scrolled text pane with vim keys."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("j", "scroll_down", DOWN_UP),
        Binding("k", "scroll_up", DOWN_UP),
        Binding("g", "scroll_home", TOP_BOTTOM),
        Binding("G", "scroll_end", TOP_BOTTOM),
        Binding("ctrl+d", "page_down", PAGE_DOWN_UP),
        Binding("ctrl+u", "page_up", PAGE_DOWN_UP),
    ]


class Placeholder(Static):
    """Why a view shows nothing; it takes the focus so the view keeps it."""

    can_focus = True


class HelpScreen(ModalScreen[None]):
    """The key bindings in sections; ``?``, ``q`` or ``esc`` closes it.

    Parameters
    ----------
    sections : list[tuple[str, list[tuple[str, str]]]]
        Section titles and their ``(keys, description)`` rows.
    """

    DEFAULT_CSS = """
    HelpScreen { align: center middle; }
    HelpScreen > VerticalScroll {
        width: auto; max-width: 90%; height: auto; max-height: 90%;
        border: round $border-blurred; padding: 1 2; background: $surface;
    }
    HelpScreen Static { width: auto; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("question_mark", "close", "Close help"),
        Binding("escape", "close", "Close help"),
        Binding("q", "close", "Close help"),
    ]

    def __init__(self, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        super().__init__()
        self.sections = sections

    def compose(self) -> ComposeResult:
        """The key table."""
        width = max(len(keys) for _, rows in self.sections for keys, _ in rows) + 2
        text = Text()
        for title, rows in self.sections:
            text.append(f"{title}\n", style="bold")
            for keys, description in rows:
                text.append(f"  {keys:<{width}}", style="bold")
                text.append(f"{description}\n", style="dim")
            text.append("\n")
        text.rstrip()
        yield VerticalScroll(Static(text))

    def action_close(self) -> None:
        """Close the help."""
        self.dismiss()
