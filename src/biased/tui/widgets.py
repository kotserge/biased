"""The explorer's building blocks: run list, chart grid, log, scroll pane, help screen.

Widgets bind the vim keys that move within them; bindings sharing a description are listed
together in the help (``j/k``: "Down/up").
"""

import math
from collections.abc import Callable, Collection, Iterable, Mapping
from enum import StrEnum
from typing import ClassVar, Protocol, cast

from rich.color import Color
from rich.text import Text
from textual.app import ComposeResult, RenderResult
from textual.binding import Binding, BindingType
from textual.containers import Grid, Vertical, VerticalScroll
from textual.coordinate import Coordinate
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import DataTable, Label, Log, Static
from textual_plotext import PlotextPlot

from biased.tui.series import smoothed
from biased.tui.settings import tui

# The help lists the bindings of classes in modules under this prefix
PACKAGE = "biased."

# Descriptions shared by every pane, so the help lists their keys once
DOWN_UP = "Down/up: next run, chart or line"
TOP_BOTTOM = "First/last run, or top/bottom of the pane"
PAGE_DOWN_UP = "Page down/up"
NEXT_PREVIOUS = "Next/previous chart page; in Logs, next/previous rank"

# Vim keys of the scrolled panes
SCROLL_BINDINGS: list[BindingType] = [
    Binding("j", "scroll_down", DOWN_UP, id="down"),
    Binding("k", "scroll_up", DOWN_UP, id="up"),
    Binding("g", "scroll_home", TOP_BOTTOM, id="top"),
    Binding("G", "scroll_end", TOP_BOTTOM, id="bottom"),
    Binding("ctrl+d", "page_down", PAGE_DOWN_UP, id="page-down"),
    Binding("ctrl+u", "page_up", PAGE_DOWN_UP, id="page-up"),
]


class Marker(StrEnum):
    """How a chart line draws its points: a plotext marker name, or the character drawn."""

    SOLID = "braille"
    DOTTED = "."


class Scale(StrEnum):
    """The y-axis scale of the charts; the values are plotext's names."""

    LINEAR = "linear"
    LOG = "log"


def free_colour(taken: Collection[str]) -> str:
    """The first ``[tui]`` ``palette`` colour not in ``taken``.

    Parameters
    ----------
    taken : Collection[str]
        The colours in use.

    Returns
    -------
    str
        A palette name; once all are taken, the palette cycles on.
    """
    palette = tui().palette
    cycled = palette[len(taken) % len(palette)]
    return next((colour for colour in palette if colour not in taken), cycled)


def plotext_colour(colour: str) -> int:
    """The plotext colour of a ``palette`` colour: its terminal colour number.

    plotext's own names differ from Rich's (``orange`` is Rich's ``yellow``) and it draws an
    unknown name in another colour, so it gets the number instead.

    Parameters
    ----------
    colour : str
        A Rich colour name of a terminal colour, such as ``bright_yellow``.

    Returns
    -------
    int
        0 to 255; 0 to 15 follow the terminal's colour scheme.

    Raises
    ------
    ValueError
        For a colour without a terminal number, such as ``#ff0000``.
    """
    number = Color.parse(colour).number
    if number is None:
        raise ValueError(f"palette colour {colour!r} is not a terminal colour")
    return number


def thin(xs: list[float], ys: list[float]) -> tuple[list[float], list[float]]:
    """At most ``[tui]`` ``max_points`` evenly spaced points of a series.

    Parameters
    ----------
    xs : list[float]
        The x values.
    ys : list[float]
        The y values; as many as ``xs``.

    Returns
    -------
    tuple[list[float], list[float]]
        The kept x and y values, every n-th point from the first.
    """
    stride = math.ceil(len(xs) / tui().max_points) if xs else 1
    return xs[::stride], ys[::stride]


def help_rows(
    bindings: Iterable[BindingType], keymap: Mapping[str, str], display: Callable[[Binding], str]
) -> list[tuple[str, str]]:
    """``(keys, description)`` per distinct description, its keys joined by ``/`` in order.

    Parameters
    ----------
    bindings : Iterable[BindingType]
        :class:`~textual.binding.Binding` objects; their keys may be comma-separated.
    keymap : Mapping[str, str]
        Binding id to comma-separated keys that replace the binding's own.
    display : Callable[[Binding], str]
        A key as typed (``App.get_key_display``).

    Returns
    -------
    list[tuple[str, str]]
        ``(keys, description)`` in order of first appearance.
    """
    rows: dict[str, list[str]] = {}
    for binding in bindings:
        assert isinstance(binding, Binding)
        keys = rows.setdefault(binding.description, [])
        typed = keymap.get(binding.id or "", binding.key)
        for key in typed.split(","):
            name = display(Binding(key.strip(), binding.action))
            if name not in keys:
                keys.append(name)
    return [("/".join(keys), description) for description, keys in rows.items()]


def own_bindings(widgets: Iterable[object]) -> list[BindingType]:
    """The bindings the classes of ``widgets`` declare in this package, each class once.

    Parameters
    ----------
    widgets : Iterable[object]
        The widgets; their base classes count too.

    Returns
    -------
    list[BindingType]
        The ``BINDINGS`` each class defines itself, classes in order of first appearance.
    """
    classes = dict.fromkeys(
        base
        for widget in widgets
        for base in type(widget).__mro__
        if base.__module__.startswith(PACKAGE)
    )
    return [binding for cls in classes for binding in vars(cls).get("BINDINGS", [])]


class Cells(Protocol):
    """A builder of run list rows."""

    def __call__(self, run_id: str, *, on_cursor: bool) -> list[Text]:
        """The cells of ``run_id``, styled for the cursor row or not.

        Parameters
        ----------
        run_id : str
            A run of the index.
        on_cursor : bool
            Whether the row is under the cursor.

        Returns
        -------
        list[Text]
            One cell per column.
        """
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
        Binding("j", "cursor_down", DOWN_UP, id="down"),
        Binding("k", "cursor_up", DOWN_UP, id="up"),
        Binding("g", "first", TOP_BOTTOM, id="top"),
        Binding("G", "last", TOP_BOTTOM, id="bottom"),
        Binding("ctrl+d", "page_down", PAGE_DOWN_UP, id="page-down"),
        Binding("ctrl+u", "page_up", PAGE_DOWN_UP, id="page-up"),
        Binding(
            "enter", "app.focus_main", "Move the focus from the runs into the view", id="focus-main"
        ),
    ]

    cells: Cells | None = None

    def watch_cursor_coordinate(
        self, old_coordinate: Coordinate, new_coordinate: Coordinate
    ) -> None:
        """Restyle the rows the cursor leaves and enters before they are redrawn.

        Parameters
        ----------
        old_coordinate : Coordinate
            The cell the cursor leaves.
        new_coordinate : Coordinate
            The cell the cursor enters.
        """
        if old_coordinate.row != new_coordinate.row:
            self.restyle(old_coordinate.row)
            self.restyle(new_coordinate.row)
        super().watch_cursor_coordinate(old_coordinate, new_coordinate)

    def restyle(self, row: int) -> None:
        """Rebuild the cells of ``row``, if it exists, for whether the cursor is on it.

        Parameters
        ----------
        row : int
            The row index; out of range does nothing.
        """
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


class _Monitor(Protocol):
    """The private per-figure state of plotext that :class:`LogSafePlot` copies."""

    # Per y-axis side, "linear" or "log"
    yscale: list[str]

    def copy(self) -> "_Monitor":
        """A deep copy."""
        ...


class _Figure(Protocol):
    """A plotext figure as :class:`LogSafePlot` uses it; its type stubs omit ``monitor``."""

    monitor: _Monitor


class LogSafePlot(PlotextPlot):
    """A plot that draws the same log-scale chart on every repaint.

    plotext's ``build`` replaces a log-scale figure's data with its logarithm, so a second build
    takes the logarithm again (plotext 5.3).
    """

    def render(self) -> RenderResult:
        """Build the plot from a copy of a log-scale figure's state.

        Returns
        -------
        RenderResult
            The rendered plot.
        """
        figure = cast(_Figure, self.plt)
        if Scale.LOG.value not in figure.monitor.yscale:
            return super().render()
        # HACK: swaps plotext's private per-figure state for a copy while it builds
        kept = figure.monitor
        figure.monitor = kept.copy()
        try:
            return super().render()
        finally:
            figure.monitor = kept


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
        """The title and the plot.

        Returns
        -------
        ComposeResult
            A label, then the plot.
        """  # noqa: DOC402, DOC404
        yield Label()
        plot = LogSafePlot()
        # Plotext's "clear" theme draws on the terminal's own background
        plot.theme = "clear"
        yield plot

    @property
    def plot(self) -> PlotextPlot:
        """The plot widget."""
        return self.query_one(PlotextPlot)

    def set_title(self, title: str) -> None:
        """Show ``title`` above the plot.

        Parameters
        ----------
        title : str
            The text; empty for an empty slot.
        """
        self.query_one(Label).update(Text(title))

    def line(
        self,
        xs: list[float],
        ys: list[float],
        colour: str,
        scale: Scale,
        smoothing: float,
        marker: Marker = Marker.SOLID,
    ) -> None:
        """Plot a series, smoothed by :func:`smoothed`, then thinned by :func:`thin`.

        On :attr:`Scale.LOG` only the points with a smoothed ``y > 0`` are plotted, and a
        series without any plots nothing.

        Parameters
        ----------
        xs : list[float]
            The x values.
        ys : list[float]
            The y values; as many as ``xs``.
        colour : str
            A ``[tui]`` ``palette`` name.
        scale : Scale
            The y-axis scale of the whole chart.
        smoothing : float
            The weight of the past in the moving average, in ``[0, 1)``.
        marker : Marker
            Solid for a series, dotted for the spread around a mean.
        """
        ys = smoothed(ys, smoothing)
        if scale is Scale.LOG:
            points = [(x, y) for x, y in zip(xs, ys, strict=True) if y > 0]
            xs, ys = [x for x, _ in points], [y for _, y in points]
        # plotext fails to build a log chart without points
        if not xs:
            return
        plt = self.plot.plt
        # plotext tests the scale with `is` against its own literal; an enum member reads as linear
        plt.yscale(scale.value)
        plt.plot(*thin(xs, ys), marker=marker.value, color=plotext_colour(colour))


type Draw = Callable[[Chart, str], None]


class ChartGrid(Grid):
    """A paged grid of charts, one per name; ``h``/``j``/``k``/``l`` move between charts.

    Until :meth:`resize`, charts that fit on one page take only the rows and columns they need,
    rows first.

    Parameters
    ----------
    rows : int
        The number of chart rows on a page.
    cols : int
        The number of chart columns on a page.
    """

    DEFAULT_CSS = """
    ChartGrid { height: 1fr; grid-gutter: 1 2; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("h", "move(0, -1)", "Chart to the left/right", id="left"),
        Binding("l", "move(0, 1)", "Chart to the left/right", id="right"),
        Binding("j", "move(1, 0)", DOWN_UP, id="down"),
        Binding("k", "move(-1, 0)", DOWN_UP, id="up"),
        Binding("n", "page(1)", NEXT_PREVIOUS, id="next-page"),
        Binding("N", "page(-1)", NEXT_PREVIOUS, id="previous-page"),
    ]

    class Paged(Message):
        """The grid showed another page."""

    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.rows, self.cols = rows, cols
        self.fit = True
        self.page = 0
        self.info = ""
        self._names: list[str] = []
        self._draw: Draw | None = None

    def compose(self) -> ComposeResult:
        """The charts of one page.

        Returns
        -------
        ComposeResult
            ``rows * cols`` charts.
        """  # noqa: DOC402, DOC404
        yield from self._new_charts()

    def on_mount(self) -> None:
        """Size the grid."""
        self._apply_shape()

    def _new_charts(self) -> list[Chart]:
        return [Chart() for _ in range(self.rows * self.cols)]

    def shape(self) -> tuple[int, int]:
        """The rows and columns shown.

        Returns
        -------
        tuple[int, int]
            While fitting, as few as hold the charts of a single page, rows before columns so
            that charts stay wide; else :attr:`rows` and :attr:`cols`.
        """
        count = max(len(self._names), 1)
        if not self.fit or count >= self.rows * self.cols:
            return self.rows, self.cols
        cols = math.ceil(count / min(self.rows, count))
        return math.ceil(count / cols), cols

    def _apply_shape(self) -> None:
        """Show the grid in :meth:`shape`, hiding the charts outside it."""
        rows, cols = self.shape()
        self.styles.grid_size_columns = cols
        self.styles.grid_size_rows = rows
        for slot, chart in enumerate(self.charts):
            chart.display = slot < rows * cols

    @property
    def charts(self) -> list[Chart]:
        """The chart widgets, in reading order."""
        return list(self.query_children(Chart).results(Chart))

    async def resize(self, rows: int, cols: int) -> None:
        """Change the shown grid by ``rows`` and ``cols``, each within 1..``[tui]`` ``max_grid``.

        The grid stops fitting the charts.

        Parameters
        ----------
        rows : int
            Rows to add; negative removes.
        cols : int
            Columns to add; negative removes.
        """
        limit = tui().max_grid
        shown_rows, shown_cols = self.shape()
        self.rows = min(max(shown_rows + rows, 1), limit)
        self.cols = min(max(shown_cols + cols, 1), limit)
        self.fit = False
        self.page = 0
        await self.remove_children()
        await self.mount_all(self._new_charts())
        self._render_page()

    def show(self, names: list[str], draw: Draw) -> None:
        """Chart ``names`` with ``draw``, one page at a time.

        Parameters
        ----------
        names : list[str]
            One chart per name, in reading order.
        draw : Draw
            Plots a name into its chart.
        """
        self._names, self._draw = names, draw
        self._render_page()

    def _render_page(self) -> None:
        self._apply_shape()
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
        """Focus the neighbouring chart, unless that slot shows no metric.

        Parameters
        ----------
        rows : int
            Rows to move; negative moves up.
        cols : int
            Columns to move; negative moves left.
        """
        charts = self.charts
        shown_rows, shown_cols = self.shape()
        focused = self.screen.focused
        index = charts.index(focused) if isinstance(focused, Chart) and focused in charts else 0
        row = min(max(index // shown_cols + rows, 0), shown_rows - 1)
        col = min(max(index % shown_cols + cols, 0), shown_cols - 1)
        target = charts[row * shown_cols + col]
        if not target.has_class("-empty"):
            target.focus()

    def action_page(self, delta: int) -> None:
        """Show the next or previous page.

        Parameters
        ----------
        delta : int
            Pages to move: 1 next, -1 previous.
        """
        self.page = max(self.page + delta, 0)
        self._render_page()
        self.post_message(self.Paged())


class LogView(Log):
    """A console log, scrolled with vim keys."""

    DEFAULT_CSS = """
    LogView { background: transparent; height: 1fr; }
    """
    BINDINGS: ClassVar[list[BindingType]] = SCROLL_BINDINGS


class ScrollPane(VerticalScroll):
    """A scrolled text pane with vim keys."""

    BINDINGS: ClassVar[list[BindingType]] = SCROLL_BINDINGS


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
        Binding("question_mark,escape,q", "close", "Close help", id="close-help"),
    ]

    def __init__(self, sections: list[tuple[str, list[tuple[str, str]]]]) -> None:
        super().__init__()
        self.sections = sections

    def compose(self) -> ComposeResult:
        """The key table.

        Returns
        -------
        ComposeResult
            A scroll pane holding the table.
        """  # noqa: DOC402, DOC404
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
