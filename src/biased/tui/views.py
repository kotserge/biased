"""The views of the main pane, cycled with ``tab``; a new view is a :class:`View` in :data:`VIEWS`.

Views read through a :class:`Context` the app builds for each redraw and write nothing.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widget import Widget
from textual.widgets import Input, Static

from biased import format as fmt
from biased.read import StoredRun, describe, flatten, log_files
from biased.tui.data import LOG_TAIL_BYTES, Index, Streams, as_terminal_shows, label_markers
from biased.tui.widgets import Chart, ChartGrid, LogView, ScrollPane, plotext_colour, thin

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

    title: ClassVar[str]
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
        """The widget focused when the view gets focus."""
        raise NotImplementedError

    def draw(self, context: Context) -> None:
        """Draw from ``context``; may be called on every poll."""
        raise NotImplementedError

    def reset(self) -> None:
        """Forget what was drawn for the previous highlighted run."""

    def _filtered(self, names: list[str]) -> list[str]:
        text = self.filter.value.lower() if self.filter else ""
        kept = [name for name in names if text in name.lower()]
        self.info = "" if len(kept) == len(names) else f" filtered from {len(names)} total"
        return kept


class MetricsView(View):
    """One chart per metric, the shown runs overlaid against the x-axis."""

    title = "Metrics"

    def compose(self) -> ComposeResult:
        """A filter and a 3x3 grid."""
        yield Input(placeholder="filter metrics", classes="filter")
        yield ChartGrid(3, 3)

    def body(self) -> Widget:
        """The first chart."""
        assert self.grid is not None
        return self.grid.charts[0]

    def draw(self, context: Context) -> None:
        """Chart every metric of the shown runs."""
        runs = context.shown
        names = list(dict.fromkeys(n for r in runs for n in context.load(r).metric_names()))
        kept = self._filtered(names)

        def plot(chart: Chart, name: str) -> None:
            for run_id in runs:
                created = fmt.parse_iso(context.index.entries[run_id].meta["created"])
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
        yield ChartGrid(2, 3)

    def body(self) -> Widget:
        """The first chart."""
        assert self.grid is not None
        return self.grid.charts[0]

    def draw(self, context: Context) -> None:
        """Chart every quantity of every host."""
        run_id = context.highlighted
        streams = context.load(run_id) if run_id else None
        charts: dict[str, tuple[str, str]] = {}
        for host, samples in (streams.system if streams else {}).items():
            for quantity in dict.fromkeys(q for sample in samples for q in sample["values"]):
                charts[f"{host} {quantity}"] = (host, quantity)
        kept = self._filtered(list(charts))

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
        self._tail: fmt.Tail | None = None

    def compose(self) -> ComposeResult:
        """The log."""
        yield LogView(max_lines=20000)

    def body(self) -> Widget:
        """The log."""
        return self.query_one(LogView)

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
            files = log_files(context.root / run_id)
            if not files:
                self.info = "no logs yet"
                return
            path = files[self.choice % len(files)]
            self.info = f"{path.name}  {self.choice % len(files) + 1} of {len(files)}"
            self._tail = fmt.Tail(path, max(path.stat().st_size - LOG_TAIL_BYTES, 0))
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


def _section(text: Text, title: str, values: Mapping[str, Any]) -> None:
    text.append(title, style="bold")
    text.append(f" [{len(values)} items]\n", style="dim")
    width = min(max((len(key) for key in values), default=0), MAX_KEY_WIDTH)
    for key, value in values.items():
        text.append(f"{shorten(key, width):<{width}}  ", style="dim")
        text.append(f"{', '.join(map(str, value)) if isinstance(value, list) else value}\n")
    text.append("\n")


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

        text = Text()
        run_values = {k: v for k, v in description.items() if not isinstance(v, dict)}
        run_values["parents"] = [parent["id"] for parent in run_values["parents"]]
        _section(text, "Run", run_values)
        for key, value in description.items():
            if isinstance(value, dict):
                _section(text, key.capitalize(), flatten(value))
        _section(text, "Files", {str(n): path for n, path in enumerate(files)})
        if traceback:
            text.append("Traceback\n", style="bold")
            text.append(traceback, style="red")
        widget.update(text)
        self.info = context.highlighted


VIEWS: tuple[type[View], ...] = (OverviewView, MetricsView, SystemView, LogsView)
