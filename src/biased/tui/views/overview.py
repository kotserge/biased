"""The overview."""

import re
import textwrap
from collections.abc import Mapping
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.geometry import Offset, Size
from textual.selection import Selection
from textual.widget import Widget

from biased.sdk.lineage import tree_rows
from biased.sdk.query import describe, flatten
from biased.tui.settings import tui
from biased.tui.views.base import Context, View, line_range
from biased.tui.widgets import ScrollPane

ELLIPSIS = "..."
# Columns between a key and its value
GAP = 2
# Values fold to at least this many columns, however narrow the pane
MIN_VALUE_WIDTH = 10
DOUBLE_CLICK = 2
WORD = re.compile(r"\S+")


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


def fold(text: str, width: int) -> list[str]:
    """The lines of ``text``, each folded to ``width`` characters at spaces, else mid-word.

    Parameters
    ----------
    text : str
        The text; its own line breaks and indentation are kept.
    width : int
        The most characters per line; positive.

    Returns
    -------
    list[str]
        At least one line.
    """
    lines = []
    for line in text.splitlines() or [""]:
        lines += textwrap.wrap(line, width, break_on_hyphens=False) or [""]
    return lines


def shown(value: Any) -> str:
    """A value as the overview shows it.

    Parameters
    ----------
    value : Any
        A plain value.

    Returns
    -------
    str
        A list comma-separated, ``None`` blank, anything else as ``str`` gives it.
    """
    match value:
        case None:
            return ""
        case list():
            return ", ".join(map(str, value))
        case _:
            return str(value)


def section(title: str, values: Mapping[str, Any], width: int) -> Text:
    """A section header, its keys and values, and a blank line, as lines of at most ``width``.

    Key columns fit the longest key, up to ``[tui.overview]`` ``max_key_width``; values fold
    within their column.

    Parameters
    ----------
    title : str
        The section header.
    values : Mapping[str, Any]
        Key to value, as :func:`shown` shows it.
    width : int
        The columns available.

    Returns
    -------
    Text
        One line per row; a folded value continues under its first line.
    """
    text = Text(title, style="bold")
    noun = "item" if len(values) == 1 else "items"
    text.append(f" [{len(values)} {noun}]\n", style="dim")
    key_width = min(max((len(key) for key in values), default=0), tui().overview.max_key_width)
    value_width = max(width - key_width - GAP, MIN_VALUE_WIDTH)
    for key, value in values.items():
        first, *rest = fold(shown(value), value_width)
        text.append(shorten(key, key_width).ljust(key_width), style="dim")
        text.append(" " * GAP + first + "\n")
        for line in rest:
            text.append(" " * (key_width + GAP) + line + "\n")
    text.append("\n")
    return text


class OverviewText(Widget):
    """The overview's sections, folded to the widget's width; its text can be selected.

    The text is plain lines rather than a Rich table, as Textual only selects in text.

    Parameters
    ----------
    id : str
        The widget id.
    """

    DEFAULT_CSS = "OverviewText { height: auto; }"

    def __init__(self, *, id: str) -> None:  # noqa: A002
        super().__init__(id=id)
        self._sections: list[tuple[str, Mapping[str, Any]]] = []
        self._traceback: str | None = None

    def show(self, sections: list[tuple[str, Mapping[str, Any]]], traceback: str | None) -> None:
        """Show ``sections``, then ``traceback`` if any; no sections shows ``no run``.

        Parameters
        ----------
        sections : list[tuple[str, Mapping[str, Any]]]
            Titles and their key-value rows.
        traceback : str | None
            A failed run's traceback.
        """
        self._sections, self._traceback = sections, traceback
        self.refresh(layout=True)

    def text(self, width: int) -> Text:
        """The overview as lines of at most ``width`` characters.

        Parameters
        ----------
        width : int
            The columns available.

        Returns
        -------
        Text
            Without trailing line break; ``no run`` without sections.
        """
        if not self._sections:
            return Text("no run")
        text = Text()
        for title, values in self._sections:
            text += section(title, values, width)
        if self._traceback:
            text.append("Traceback\n", style="bold")
            lines = fold(self._traceback, max(width, MIN_VALUE_WIDTH))
            text.append("\n".join(lines), style="red")
        text.rstrip()
        return text

    def on_click(self, event: events.Click) -> None:
        """Select the word under a double-click, where Textual selects the whole widget.

        A double-click on blank space keeps Textual's selection of the whole text.

        Parameters
        ----------
        event : events.Click
            The click; only the second of a chain acts.
        """
        offset = event.get_content_offset(self)
        if event.chain != DOUBLE_CLICK or offset is None:
            return
        lines = self.text(self.size.width).plain.splitlines()
        if offset.y >= len(lines):
            return
        for word in WORD.finditer(lines[offset.y]):
            if word.start() <= offset.x < word.end():
                start, end = Offset(word.start(), offset.y), Offset(word.end(), offset.y)
                self.screen.selections = {self: Selection(start, end)}
                event.prevent_default()
                return

    def render(self) -> Text:
        """The overview at the widget's width.

        Returns
        -------
        Text
            As from :meth:`text`.
        """
        return self.text(self.size.width)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """The overview's lines at ``width``.

        Parameters
        ----------
        container : Size
            The container's size; unused.
        viewport : Size
            The viewport's size; unused.
        width : int
            The content width.

        Returns
        -------
        int
            The number of lines.
        """
        return len(self.text(width).plain.splitlines())


def lineage(context: Context, run_id: str) -> dict[str, str]:
    """The trees holding ``run_id``: per run, its branches and short id, and its kind and state.

    Parameters
    ----------
    context : Context
        What the app has read so far.
    run_id : str
        The run whose trees are drawn; marked ``(this run)``.

    Returns
    -------
    dict[str, str]
        In tree order; a run under several parents shows once, at its last place.
    """
    entries = context.index.entries
    parents = {key: [p["id"] for p in e.meta["parents"]] for key, e in entries.items()}
    rows = {}
    for prefix, other in tree_rows(parents, run_id):
        entry = entries[other]
        mark = "  (this run)" if other == run_id else ""
        rows[prefix + other[-8:]] = f"{entry.meta['kind']} {entry.state()}{mark}"
    return rows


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
            yield OverviewText(id="overview-text")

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
        widget = self.query_one(OverviewText)
        if context.highlighted is None:
            widget.show([], None)
            return
        run = context.load(context.highlighted)
        description = describe(run, context.index.children(context.highlighted))
        traceback = description.pop("traceback")
        files = description.pop("files")

        run_values = {k: v for k, v in description.items() if not isinstance(v, dict)}
        run_values["parents"] = [parent["id"] for parent in run_values["parents"]]
        sections: list[tuple[str, Mapping[str, Any]]] = [("Run", run_values)]
        if run_values["parents"] or run_values["children"]:
            sections.append(("Lineage", lineage(context, context.highlighted)))
        for key, value in description.items():
            if isinstance(value, dict):
                sections.append((key.capitalize(), flatten(value)))
        sections.append(("Files", {str(n): path for n, path in enumerate(files)}))
        widget.show(sections, traceback)
        self.info = context.highlighted
