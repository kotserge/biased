"""The views of the main pane, cycled with ``tab``; a new view is a :class:`View` in :data:`VIEWS`.

Views read through a :class:`Context` the app builds for each redraw and write nothing.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widget import Widget
from textual.widgets import Input, Static

from biased.core.clock import parse_iso
from biased.core.io import Tail
from biased.core.layout import RunLayout
from biased.read.live import Index, Streams
from biased.read.stored import StoredRun, describe, flatten
from biased.tui.logtext import LOG_TAIL_BYTES, as_terminal_shows, label_markers
from biased.tui.widgets import (
    Chart,
    ChartGrid,
    LogView,
    Placeholder,
    ScrollPane,
    plotext_colour,
    thin,
)

# Overview key columns fit their section's longest key, up to this many characters
MAX_KEY_WIDTH = 40
ELLIPSIS = "..."


@dataclass
class Context:
    """What views draw from.

    Attributes
    ----------
    root : Path
        The directory of run directories.
    index : Index
        Every run's ``run.json`` and ``status.json``.
    highlighted : str | None
        The run under the cursor.
    shown : list[str]
        The runs overlaid in charts: the selection, else the highlighted run.
    axis : str
        The metric charts' x-axis.
    load : Callable[[str], Streams]
        A run's streams, read so far.
    colour : Callable[[str], str]
        A run's colour, a :data:`~biased.tui.widgets.PALETTE` name.
    """

    root: Path
    index: Index
    highlighted: str | None
    shown: list[str]
    axis: str
    load: Callable[[str], Streams]
    colour: Callable[[str], str]


class View(Vertical):
    """One view of the main pane.

    Subclasses set :attr:`title`, compose their widgets and implement :meth:`draw`.
    """

    DEFAULT_CSS = """
    View > Placeholder { display: none; text-style: dim; padding: 1 0; }
    View > Placeholder.-shown { display: block; }
    """

    title: ClassVar[str]
    # Whether the view plots against the x-axis `x` cycles
    uses_axis: ClassVar[bool] = False
    info = ""

    def __init__(self) -> None:
        super().__init__(id=self.title.lower())

    @property
    def filter(self) -> Input | None:
        """The view's filter field, if it filters."""
        fields = self.query_children(Input)
        return fields.first() if fields else None

    @property
    def grid(self) -> ChartGrid | None:
        """The view's chart grid, if it has one."""
        grids = self.query_children(ChartGrid)
        return grids.first() if grids else None

    def body(self) -> Widget:
        """The widget focused when the view gets focus.

        The first chart shown, else the placeholder saying why none is; views without charts
        override this.
        """
        assert self.grid is not None
        shown = [chart for chart in self.grid.charts if not chart.has_class("-empty")]
        return shown[0] if shown else self.query_one(Placeholder)

    def draw(self, context: Context) -> None:
        """Draw from ``context``; may be called on every poll."""
        raise NotImplementedError

    def reset(self) -> None:
        """Forget what was drawn for the previous highlighted run."""

    def position(self) -> str:
        """Where the view is scrolled to, if it scrolls; else empty."""
        return ""

    def _filtered(self, names: list[str], *, noun: str, source: str) -> list[str]:
        """The ``names`` the filter keeps; says in the placeholder why none are, if so."""
        text = self.filter.value if self.filter else ""
        kept = [name for name in names if text.lower() in name.lower()]
        self.info = "" if len(kept) == len(names) else f" filtered from {len(names)} total"

        placeholder = self.query_one(Placeholder)
        if not names:
            placeholder.update(f"No {noun} in {source} yet")
        elif not kept:
            placeholder.update(f'No {noun} match "{text}" ({len(names)} in {source})')
        placeholder.set_class(not kept, "-shown")
        return kept


class MetricsView(View):
    """One chart per metric, the shown runs overlaid against the x-axis."""

    title = "Metrics"
    uses_axis = True

    def compose(self) -> ComposeResult:
        """A filter and a 3x3 grid."""
        yield Input(placeholder="filter metrics", classes="filter")
        yield Placeholder()
        yield ChartGrid(3, 3)

    def draw(self, context: Context) -> None:
        """Chart every metric of the shown runs."""
        runs = context.shown
        names = list(dict.fromkeys(n for r in runs for n in context.load(r).metric_names()))
        kept = self._filtered(names, noun="metrics", source="the shown runs")

        def plot(chart: Chart, name: str) -> None:
            for run_id in runs:
                created = parse_iso(context.index.entries[run_id].meta["created"])
                xs, ys = thin(*context.load(run_id).series(name, context.axis, created))
                if xs:
                    colour = plotext_colour(context.colour(run_id))
                    chart.plot.plt.plot(xs, ys, marker="braille", color=colour)

        assert self.grid is not None
        self.grid.show(kept, plot)
        self.info = self.grid.info + self.info


class SystemView(View):
    """One chart per host and quantity of the highlighted run, against minutes."""

    title = "System"

    def compose(self) -> ComposeResult:
        """A filter and a 2x3 grid."""
        yield Input(placeholder="filter system metrics", classes="filter")
        yield Placeholder()
        yield ChartGrid(2, 3)

    def draw(self, context: Context) -> None:
        """Chart every quantity of every host."""
        run_id = context.highlighted
        streams = context.load(run_id) if run_id else None
        charts: dict[str, tuple[str, str]] = {}
        for host, samples in (streams.system if streams else {}).items():
            for quantity in dict.fromkeys(q for sample in samples for q in sample["values"]):
                charts[f"{host} {quantity}"] = (host, quantity)
        kept = self._filtered(list(charts), noun="system metrics", source="the highlighted run")

        def plot(chart: Chart, name: str) -> None:
            assert streams is not None and run_id is not None
            host, quantity = charts[name]
            samples = streams.system[host]
            origin = samples[0]["time"]
            points = [(s["time"], s["values"].get(quantity)) for s in samples]
            xs = [(t - origin) / 60 for t, v in points if v is not None]
            ys = [v for _, v in points if v is not None]
            colour = plotext_colour(context.colour(run_id))
            chart.plot.plt.plot(*thin(xs, ys), marker="braille", color=colour)

        assert self.grid is not None
        self.grid.show(kept, plot)
        self.info = self.grid.info + self.info


class LogsView(View):
    """The console log of one rank of the highlighted run, following its end."""

    title = "Logs"

    def __init__(self) -> None:
        super().__init__()
        self.choice = 0
        self._tail: Tail | None = None

    def compose(self) -> ComposeResult:
        """The log."""
        yield LogView(max_lines=20000)

    def body(self) -> Widget:
        """The log."""
        return self.query_one(LogView)

    def position(self) -> str:
        """The visible line range of the log."""
        return line_range(self.body())

    def reset(self) -> None:
        """Reread the log from its tail on the next draw."""
        self._tail = None

    def cycle(self, delta: int) -> None:
        """Switch to the next or previous log file."""
        self.choice += delta
        self.reset()

    def draw(self, context: Context) -> None:
        """Append what the log gained since the last draw."""
        log = self.query_one(LogView)
        run_id = context.highlighted
        if run_id is None:
            return
        if self._tail is None:
            log.clear()
            files = RunLayout(context.root / run_id).log_files()
            if not files:
                self.info = "no logs yet"
                return
            path = files[self.choice % len(files)]
            self.info = f"{path.name}  {self.choice % len(files) + 1} of {len(files)}"
            self._tail = Tail(path, max(path.stat().st_size - LOG_TAIL_BYTES, 0))
        text = self._tail.read_bytes().decode(errors="replace")
        if text:
            log.write(label_markers(as_terminal_shows(text), context.load(run_id).segments))


def shorten(key: str, width: int) -> str:
    """``key`` cut to ``width`` characters by dropping its middle, keeping both ends."""
    if len(key) <= width:
        return key
    tail = (width - len(ELLIPSIS)) // 2
    head = width - len(ELLIPSIS) - tail
    return key[:head] + ELLIPSIS + key[len(key) - tail :]


def line_range(widget: Widget) -> str:
    """``first-last of total`` lines of ``widget`` in view, or empty if all of them are."""
    total, height = widget.virtual_size.height, widget.size.height
    # A pane not laid out yet has no height
    if height == 0 or total <= height:
        return ""
    top = round(widget.scroll_y)
    return f"{top + 1}-{min(top + height, total)} of {total}"


def _section(title: str, values: Mapping[str, Any]) -> list[RenderableType]:
    """A section header and its key-value grid; long values wrap within their column."""
    header = Text(title, style="bold")
    header.append(f" [{len(values)} items]", style="dim")
    width = min(max((len(key) for key in values), default=0), MAX_KEY_WIDTH)
    grid = Table.grid(padding=(0, 2))
    grid.add_column(width=width, no_wrap=True, style="dim")
    grid.add_column(overflow="fold")
    for key, value in values.items():
        shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        grid.add_row(shorten(key, width), Text(shown))
    return [header, grid, Text()]


class OverviewView(View):
    """The highlighted run: state and identity, then provenance, summary, files and config."""

    title = "Overview"

    def compose(self) -> ComposeResult:
        """The overview text, scrolled."""
        with ScrollPane():
            yield Static(id="overview-text")

    def body(self) -> Widget:
        """The scroll pane."""
        return self.query_one(ScrollPane)

    def position(self) -> str:
        """The visible line range of the overview."""
        return line_range(self.body())

    def draw(self, context: Context) -> None:
        """Describe the highlighted run in key-value sections."""
        widget = self.query_one("#overview-text", Static)
        if context.highlighted is None:
            widget.update("no run")
            return
        run = StoredRun(context.root / context.highlighted)
        description = describe(run, context.index.children(context.highlighted))
        traceback = description.pop("traceback")
        files = description.pop("files")

        run_values = {k: v for k, v in description.items() if not isinstance(v, dict)}
        run_values["parents"] = [parent["id"] for parent in run_values["parents"]]
        parts = _section("Run", run_values)
        for key, value in description.items():
            if isinstance(value, dict):
                parts += _section(key.capitalize(), flatten(value))
        parts += _section("Files", {str(n): path for n, path in enumerate(files)})
        if traceback:
            parts += [Text("Traceback", style="bold"), Text(traceback, style="red")]
        widget.update(Group(*parts))
        self.info = context.highlighted


VIEWS: tuple[type[View], ...] = (OverviewView, MetricsView, SystemView, LogsView)
