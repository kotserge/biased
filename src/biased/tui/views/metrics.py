"""The metrics view."""

from collections.abc import Collection, Mapping
from typing import Any

from biased.core.clock import parse_iso
from biased.tui.series import aggregate, metric_names, series, smoothed
from biased.tui.settings import tui
from biased.tui.views.base import Context
from biased.tui.views.chart import ChartView
from biased.tui.widgets import Chart, Marker

CONFIG = "config."


def groups(configs: Mapping[str, Mapping[str, Any]], ignore: Collection[str]) -> list[list[str]]:
    """The runs whose flattened configs are equal apart from the keys ``ignore`` names.

    Parameters
    ----------
    configs : Mapping[str, Mapping[str, Any]]
        Run id to its fields; only ``config.<key>`` fields count.
    ignore : Collection[str]
        Config keys, dotted for nested keys, such as ``seed``.

    Returns
    -------
    list[list[str]]
        Run ids per group, groups and runs in the order of ``configs``.
    """
    found: dict[str, list[str]] = {}
    for run_id, fields in configs.items():
        kept = {
            key: value
            for key, value in fields.items()
            if key.startswith(CONFIG) and key.removeprefix(CONFIG) not in ignore
        }
        found.setdefault(repr(sorted(kept.items())), []).append(run_id)
    return list(found.values())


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
        return list(
            dict.fromkeys(name for s in streams for name in metric_names(s.metric_records()))
        )

    def plot(self, chart: Chart, name: str, context: Context) -> None:
        """Each shown run's ``name`` against the x-axis; grouped, each group's mean and spread.

        Parameters
        ----------
        chart : Chart
            Cleared, with its title set.
        name : str
            The metric.
        context : Context
            What the app has read so far.
        """
        if not context.grouped:
            for run_id in context.shown:
                xs, ys = self._series(name, run_id, context)
                chart.line(xs, ys, context.colour(run_id), context.scale, context.smoothing)
            return
        for group in self._groups(context):
            colour = context.colour(group[0])
            lines = [self._series(name, run_id, context) for run_id in group]
            # Each run is smoothed before the group averages
            lines = [(xs, smoothed(ys, context.smoothing)) for xs, ys in lines]
            xs, mean, std = aggregate(lines)
            # The mean is drawn last, over the spread where they share a cell
            if len(group) > 1:
                for sign in (1, -1):
                    spread = [m + sign * s for m, s in zip(mean, std, strict=True)]
                    chart.line(xs, spread, colour, context.scale, 0.0, Marker.DOTTED)
            chart.line(xs, mean, colour, context.scale, 0.0)

    def draw(self, context: Context) -> None:
        """Chart the metrics; grouped, say how many groups the shown runs form.

        Parameters
        ----------
        context : Context
            What the app has read so far.
        """
        super().draw(context)
        if context.grouped:
            count = len(self._groups(context))
            self.info += f"  {count} group{'s' * (count != 1)} of {len(context.shown)} runs"

    def _groups(self, context: Context) -> list[list[str]]:
        configs = {
            run_id: context.fields.of(context.index.entries[run_id], ("config",))
            for run_id in context.shown
        }
        return groups(configs, tui().group_ignore)

    def _series(self, name: str, run_id: str, context: Context) -> tuple[list[float], list[float]]:
        created = parse_iso(context.index.entries[run_id].meta["created"])
        records = context.load(run_id).metric_records()
        return series(records, name, context.axis, created)
