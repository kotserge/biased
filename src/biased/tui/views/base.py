"""The base of the main pane's views, and what they draw from.

Views read through a :class:`Context` the app builds for each redraw and write nothing.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from textual.containers import Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Input

from biased.sdk.search import RunFields
from biased.store.reader import Index, RunReader
from biased.tui.widgets import ChartGrid, Scale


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
    scale : Scale
        Every chart's y-axis scale.
    smoothing : float
        Every chart line's moving average weight, one of ``[tui]`` ``smoothing``.
    grouped : bool
        Whether the metric charts average groups of runs; see ``[tui]`` ``group_ignore``.
    load : Callable[[str], RunReader]
        A run's streams, read so far.
    colour : Callable[[str], str]
        A run's colour, a ``[tui]`` ``palette`` name: its own while selected, else the first.
    fields : RunFields
        The runs' fields, as queries name them.
    """

    root: Path
    index: Index
    highlighted: str | None
    shown: list[str]
    axis: str
    scale: Scale
    smoothing: float
    grouped: bool
    load: Callable[[str], RunReader]
    colour: Callable[[str], str]
    fields: RunFields


class View(Vertical):
    """One view of the main pane; a new view subclasses this and joins :data:`VIEWS`.

    Subclasses set :attr:`title`, compose their widgets and implement :meth:`body` and
    :meth:`draw`. Their ``BINDINGS`` apply while the focus is inside them and are listed in the
    help.
    """

    DEFAULT_CSS = """
    View > Placeholder { display: none; text-style: dim; padding: 1 0; }
    View > Placeholder.-shown { display: block; }
    """

    title: ClassVar[str]
    # The widget id and settings key: the title in lower case
    key: ClassVar[str]
    # Whether the view plots against the x-axis `x` cycles
    uses_axis: ClassVar[bool] = False
    # Whether every poll redraws the view, not only polls that read new records
    follows: ClassVar[bool] = False
    info = ""

    class Redraw(Message):
        """The view changed what it shows; the app redraws it."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "title" in vars(cls):
            cls.key = cls.title.lower()

    def __init__(self) -> None:
        super().__init__(id=self.key)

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

        Returns
        -------
        Widget
            A child of the view.

        Raises
        ------
        NotImplementedError
            In a view that does not override it.
        """
        raise NotImplementedError

    def draw(self, context: Context) -> None:
        """Draw from ``context``; may be called on every poll.

        Parameters
        ----------
        context : Context
            What the app has read so far.

        Raises
        ------
        NotImplementedError
            In a view that does not override it.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Forget what was drawn for the previous highlighted run."""

    def position(self) -> str:
        """Where the view is scrolled to, if it scrolls; else empty.

        Returns
        -------
        str
            Shown in the header, as from :func:`line_range`.
        """
        return ""


def line_range(widget: Widget) -> str:
    """``first-last of total`` lines of ``widget`` in view, or empty if all of them are.

    Parameters
    ----------
    widget : Widget
        A scrolled widget; before layout it counts as showing everything.

    Returns
    -------
    str
        One-based line numbers, as ``3-12 of 40``.
    """
    total, height = widget.virtual_size.height, widget.size.height
    # A pane not laid out yet has no height
    if height == 0 or total <= height:
        return ""
    top = round(widget.scroll_y)
    return f"{top + 1}-{min(top + height, total)} of {total}"
