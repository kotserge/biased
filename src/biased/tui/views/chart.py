"""Views of a filtered, paged grid of charts."""

from typing import ClassVar

from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import Input

from biased.sdk.search import matcher
from biased.tui.settings import tui
from biased.tui.views.base import Context, View
from biased.tui.widgets import Chart, ChartGrid, Placeholder


class ChartView(View):
    """One chart per name, filtered by name; the grid size is ``[tui.grids]`` of :attr:`key`.

    Subclasses set :attr:`noun` and :attr:`source` and implement :meth:`names` and :meth:`plot`.
    """

    # What the charts show ("metrics") and of what ("the shown runs"), for the placeholder
    noun: ClassVar[str]
    source: ClassVar[str]

    def compose(self) -> ComposeResult:
        """A filter, the placeholder and the grid.

        Returns
        -------
        ComposeResult
            The filter field, the placeholder, then the chart grid.
        """  # noqa: DOC402, DOC404
        rows, cols = tui().grids[self.key]
        yield Input(placeholder=f"filter {self.noun}: regex", classes="filter")
        yield Placeholder()
        yield ChartGrid(rows, cols)

    def body(self) -> Widget:
        """The first chart shown, else the placeholder saying why none is.

        Returns
        -------
        Widget
            A chart or the placeholder.
        """
        assert self.grid is not None
        shown = [chart for chart in self.grid.charts if not chart.has_class("-empty")]
        return shown[0] if shown else self.query_one(Placeholder)

    def names(self, context: Context) -> list[str]:
        """The name of every chart, in order.

        Parameters
        ----------
        context : Context
            What the app has read so far.

        Returns
        -------
        list[str]
            Unique names, before the filter.

        Raises
        ------
        NotImplementedError
            In a view that does not override it.
        """
        raise NotImplementedError

    def plot(self, chart: Chart, name: str, context: Context) -> None:
        """Plot ``name`` into ``chart``.

        Parameters
        ----------
        chart : Chart
            Cleared, with its title set.
        name : str
            One of :meth:`names`.
        context : Context
            What the app has read so far.

        Raises
        ------
        NotImplementedError
            In a view that does not override it.
        """
        raise NotImplementedError

    def draw(self, context: Context) -> None:
        """Chart the names the filter keeps.

        Parameters
        ----------
        context : Context
            What the app has read so far.
        """
        kept = self._filtered(self.names(context))
        assert self.grid is not None
        self.grid.show(kept, lambda chart, name: self.plot(chart, name, context))
        self.info = self.grid.info + self.info

    def _filtered(self, names: list[str]) -> list[str]:
        """The ``names`` the filter keeps; says in the placeholder why none are, if so.

        Parameters
        ----------
        names : list[str]
            Every name; the filter is a regular expression searched in each, case ignored.

        Returns
        -------
        list[str]
            The kept names, in order.
        """
        field = self.query_one(Input)
        text = field.value
        match = matcher(text)
        kept = [name for name in names if match(name)]
        self.info = "" if len(kept) == len(names) else f" filtered from {len(names)} total"

        placeholder = self.query_one(Placeholder)
        if not names:
            placeholder.update(f"No {self.noun} in {self.source} yet")
        elif not kept:
            placeholder.update(f'No {self.noun} match "{text}" ({len(names)} in {self.source})')
        placeholder.set_class(not kept, "-shown")
        return kept
