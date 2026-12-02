"""The views of the main pane, cycled with ``tab`` in the order of :data:`VIEWS`.

A new view subclasses :class:`~biased.tui.views.base.View` (or
:class:`~biased.tui.views.chart.ChartView` for a grid of charts) in its own module and joins
:data:`VIEWS`; a chart view also needs its grid size in ``[tui.grids]``.
"""

from biased.tui.views.base import View
from biased.tui.views.logs import LogsView
from biased.tui.views.metrics import MetricsView
from biased.tui.views.overview import OverviewView
from biased.tui.views.system import SystemView

VIEWS: tuple[type[View], ...] = (OverviewView, MetricsView, SystemView, LogsView)
