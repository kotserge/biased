"""Chart series of metric records: names, x-axes, values against an axis, and smoothing."""

import math
from collections.abc import Sequence

from biased.core.schema import MetricRecord

STEP, TIME = "step", "time"


def metric_names(records: Sequence[MetricRecord]) -> list[str]:
    """Every metric name, in order of first appearance.

    Parameters
    ----------
    records : Sequence[MetricRecord]
        Visible records.

    Returns
    -------
    list[str]
        Unique names.
    """
    return list(dict.fromkeys(name for r in records for name in r["values"]))


def axes(records: Sequence[MetricRecord]) -> list[str]:
    """``step``, ``time`` and every metric that never decreases (``epoch``, ``samples``).

    Parameters
    ----------
    records : Sequence[MetricRecord]
        Visible records.

    Returns
    -------
    list[str]
        The x-axes; a metric with a ``None`` value is never one.
    """
    last: dict[str, float] = {}
    decreasing: set[str] = set()
    for record in records:
        for name, value in record["values"].items():
            if value is None or (name in last and value < last[name]):
                decreasing.add(name)
            elif value is not None:
                last[name] = value
    return [STEP, TIME, *(name for name in last if name not in decreasing)]


def series(
    records: Sequence[MetricRecord], name: str, x: str, start: float
) -> tuple[list[float], list[float]]:
    """The values of ``name`` against ``x``; ``time`` is minutes since ``start``.

    Parameters
    ----------
    records : Sequence[MetricRecord]
        Visible records.
    name : str
        The metric plotted.
    x : str
        ``step``, ``time`` or a metric name.
    start : float
        Seconds since the epoch that ``time`` counts from.

    Returns
    -------
    tuple[list[float], list[float]]
        The x and y values; records lacking either value are left out.
    """
    xs: list[float] = []
    ys: list[float] = []
    for record in records:
        values = record["values"]
        y = values.get(name)
        if y is None:
            continue
        match x:
            case "step":
                position = record["step"]
            case "time":
                position = (record["time"] - start) / 60
            case _:
                position = values.get(x)
        if position is None:
            continue
        xs.append(position)
        ys.append(y)
    return xs, ys


def smoothed(ys: Sequence[float], weight: float) -> list[float]:
    """A debiased exponential moving average of ``ys``, as TensorBoard smooths.

    Parameters
    ----------
    ys : Sequence[float]
        The values, in order along the x-axis.
    weight : float
        The weight of the past, in ``[0, 1)``; ``0`` returns the values unchanged.

    Returns
    -------
    list[float]
        As many values; a non-finite value is kept as is and left out of the average.

    References
    ----------
    The smoothing slider of TensorBoard's scalars dashboard.
    """
    average, count = 0.0, 0
    out: list[float] = []
    for y in ys:
        if not math.isfinite(y):
            out.append(y)
            continue
        average = weight * average + (1 - weight) * y
        count += 1
        # The average starts at 0; dividing by the weight it has gathered removes that bias
        out.append(average / (1 - weight**count))
    return out
