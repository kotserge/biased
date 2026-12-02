"""The logs view."""

from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.widget import Widget

from biased.core.io import Tail
from biased.core.layout import RunLayout
from biased.tui.logtext import as_terminal_shows, label_markers
from biased.tui.settings import tui
from biased.tui.views.base import Context, View, line_range
from biased.tui.widgets import NEXT_PREVIOUS, LogView


class LogsView(View):
    """The console log of one rank of the highlighted run, following its end."""

    title = "Logs"
    follows = True
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("n", "cycle(1)", NEXT_PREVIOUS, id="next-log"),
        Binding("N", "cycle(-1)", NEXT_PREVIOUS, id="previous-log"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.choice = 0
        self._tail: Tail | None = None

    def compose(self) -> ComposeResult:
        """The log.

        Returns
        -------
        ComposeResult
            The log widget.
        """  # noqa: DOC402, DOC404
        yield LogView(max_lines=tui().logs.max_lines)

    def body(self) -> Widget:
        """The log.

        Returns
        -------
        Widget
            The log widget.
        """
        return self.query_one(LogView)

    def position(self) -> str:
        """The visible line range of the log.

        Returns
        -------
        str
            As from :func:`~biased.tui.views.base.line_range`.
        """
        return line_range(self.body())

    def reset(self) -> None:
        """Reread the log from its tail on the next draw."""
        self._tail = None

    def action_cycle(self, delta: int) -> None:
        """Switch to the log of the next or previous rank or host.

        Parameters
        ----------
        delta : int
            Logs to move: 1 next, -1 previous; wraps around.
        """
        self.choice += delta
        self.reset()
        self.post_message(self.Redraw())

    def draw(self, context: Context) -> None:
        """Append what the log gained since the last draw.

        Parameters
        ----------
        context : Context
            What the app has read so far.
        """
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
            self._tail = Tail(path, max(path.stat().st_size - tui().logs.tail_bytes, 0))
        text = self._tail.read_bytes().decode(errors="replace")
        if text:
            log.write(label_markers(as_terminal_shows(text), context.load(run_id).segments))
