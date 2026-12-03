"""The system view."""

from biased.tui.views.base import Context
from biased.tui.views.chart import ChartView
from biased.tui.widgets import Chart, plotext_colour, thin


class SystemView(ChartView):
    """One chart per host and quantity of the highlighted run, against minutes."""

    title = "System"
    noun = "system metrics"
    source = "the highlighted run"

    def names(self, context: Context) -> list[str]:
        """``<host> <quantity>`` of every sampled quantity.

        Parameters
        ----------
        context : Context
            What the app has read so far.

        Returns
        -------
        list[str]
            Per host, its quantities in order of first appearance; empty without a run.
        """
        run_id = context.highlighted
        system = context.load(run_id).system_samples() if run_id else {}
        return [
            f"{host} {quantity}"
            for host, samples in system.items()
            for quantity in dict.fromkeys(q for sample in samples for q in sample["values"])
        ]

    def plot(self, chart: Chart, name: str, context: Context) -> None:
        """The samples of one host and quantity.

        Parameters
        ----------
        chart : Chart
            Cleared, with its title set.
        name : str
            One of :meth:`names`.
        context : Context
            What the app has read so far.
        """
        assert context.highlighted is not None
        # Host names hold no spaces; quantities are psutil and NVML keys
        host, quantity = name.split(" ", 1)
        samples = context.load(context.highlighted).system_samples()[host]
        origin = samples[0]["time"]
        points = [(s["time"], s["values"].get(quantity)) for s in samples]
        xs = [(t - origin) / 60 for t, v in points if v is not None]
        ys = [v for _, v in points if v is not None]
        colour = plotext_colour(context.colour(context.highlighted))
        chart.plot.plt.plot(*thin(xs, ys), marker="braille", color=colour)
