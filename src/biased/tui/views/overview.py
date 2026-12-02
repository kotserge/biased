"""The overview."""

from collections.abc import Mapping
from typing import Any

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text
from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import Static

from biased.read.stored import StoredRun, describe, flatten
from biased.tui.settings import tui
from biased.tui.views.base import Context, View, line_range
from biased.tui.widgets import ScrollPane

ELLIPSIS = "..."


def shorten(key: str, width: int) -> str:
    """``key`` cut to ``width`` characters by dropping its middle, keeping both ends.

    Parameters
    ----------
    key : str
        The text to cut.
    width : int
        The most characters kept; must exceed the ellipsis length when ``key`` is longer.

    Returns
    -------
    str
        ``key`` itself when it fits.
    """
    if len(key) <= width:
        return key
    tail = (width - len(ELLIPSIS)) // 2
    head = width - len(ELLIPSIS) - tail
    return key[:head] + ELLIPSIS + key[len(key) - tail :]


def section(title: str, values: Mapping[str, Any]) -> list[RenderableType]:
    """A section header and its key-value grid; long values wrap within their column.

    Key columns fit the longest key, up to ``[tui.overview]`` ``max_key_width``.

    Parameters
    ----------
    title : str
        The section header.
    values : Mapping[str, Any]
        Key to value; list values are shown comma-separated.

    Returns
    -------
    list[RenderableType]
        The header, the grid and a blank line.
    """
    header = Text(title, style="bold")
    header.append(f" [{len(values)} items]", style="dim")
    width = min(max((len(key) for key in values), default=0), tui().overview.max_key_width)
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
        """The overview text, scrolled.

        Returns
        -------
        ComposeResult
            A scroll pane holding the text.
        """  # noqa: DOC402, DOC404
        with ScrollPane():
            yield Static(id="overview-text")

    def body(self) -> Widget:
        """The scroll pane.

        Returns
        -------
        Widget
            The scroll pane of the text.
        """
        return self.query_one(ScrollPane)

    def position(self) -> str:
        """The visible line range of the overview.

        Returns
        -------
        str
            As from :func:`~biased.tui.views.base.line_range`.
        """
        return line_range(self.body())

    def draw(self, context: Context) -> None:
        """Describe the highlighted run in key-value sections.

        Parameters
        ----------
        context : Context
            What the app has read so far.
        """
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
        parts = section("Run", run_values)
        for key, value in description.items():
            if isinstance(value, dict):
                parts += section(key.capitalize(), flatten(value))
        parts += section("Files", {str(n): path for n, path in enumerate(files)})
        if traceback:
            parts += [Text("Traceback", style="bold"), Text(traceback, style="red")]
        widget.update(Group(*parts))
        self.info = context.highlighted
