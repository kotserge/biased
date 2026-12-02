"""The metrics view."""

from biased.core.clock import parse_iso
from biased.tui.views.base import Context
from biased.tui.views.chart import ChartView
from biased.tui.widgets import Chart, plotext_colour, thin


class MetricsView(ChartView):
    """One chart per metric, the shown runs overlaid against the x-axis."""

    title = "Metrics"
    noun = "metrics"
    source = "the shown runs"
    uses_axis = True

    def names(self, context: Context) -> list[str]:
        """Every metric of the shown runs.

        Parameters
        ----------
        context : Context
            What the app has read so far.

        Returns
        -------
        list[str]
            Metric names in order of first appearance.
        """
        streams = [context.load(run_id) for run_id in context.shown]
        return list(dict.fromkeys(name for s in streams for name in s.metric_names()))

    def plot(self, chart: Chart, name: str, context: Context) -> None:
        """Each shown run's ``name`` against the x-axis.

        Parameters
        ----------
        chart : Chart
            Cleared, with its title set.
        name : str
            The metric.
        context : Context
            What the app has read so far.
        """
        for run_id in context.shown:
            created = parse_iso(context.index.entries[run_id].meta["created"])
            xs, ys = thin(*context.load(run_id).series(name, context.axis, created))
            if xs:
                colour = plotext_colour(context.colour(run_id))
                chart.plot.plt.plot(xs, ys, marker="braille", color=colour)
