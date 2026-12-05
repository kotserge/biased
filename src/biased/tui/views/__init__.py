"""The views of the main pane, cycled with ``tab`` in the order of ``[tui]`` ``views``.

A new view subclasses :class:`~biased.tui.views.base.View` (or
:class:`~biased.tui.views.chart.ChartView` for a grid of charts) in its own module and joins
:data:`VIEWS`, or registers under the entry point group ``biased.views`` (see
:mod:`biased.core.plugins`); either way it is named by its ``key`` in ``[tui]`` ``views``. A
chart view also needs its grid size in ``[tui.grids]``.
"""

from biased.core import plugins
from biased.tui.settings import tui
from biased.tui.views.base import View
from biased.tui.views.compare import CompareView
from biased.tui.views.logs import LogsView
from biased.tui.views.metrics import MetricsView
from biased.tui.views.overview import OverviewView
from biased.tui.views.system import SystemView

VIEWS: dict[str, type[View]] = {
    view.key: view for view in (OverviewView, CompareView, MetricsView, SystemView, LogsView)
}


def views() -> list[type[View]]:
    """The views ``[tui]`` ``views`` names, in that order.

    Returns
    -------
    list[type[View]]
        Built-in or installed view classes.
    """
    return list(plugins.resolve("views", tui().views, VIEWS).values())
