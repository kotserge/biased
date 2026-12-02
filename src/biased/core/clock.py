"""Times as the format writes them: ISO 8601 UTC with milliseconds."""

import time
from datetime import UTC, datetime


def now_iso() -> str:
    """The current UTC time in ISO 8601 with milliseconds.

    Returns
    -------
    str
        For example ``2026-12-02T20:15:03.123+00:00``.
    """
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def parse_iso(text: str) -> float:
    """Seconds since the epoch of an ISO 8601 time written by :func:`now_iso`.

    Parameters
    ----------
    text : str
        An ISO 8601 time with a UTC offset.

    Returns
    -------
    float
        Unix time in seconds.
    """
    return datetime.fromisoformat(text).timestamp()


def age(created: str, now: float | None = None) -> str:
    """Time since ``created`` in its largest unit (``3h``).

    Parameters
    ----------
    created : str
        An ISO 8601 time written by :func:`now_iso`.
    now : float | None
        Unix time in seconds to measure to; ``None`` means the current time.

    Returns
    -------
    str
        Whole days, hours, minutes or seconds (``d``, ``h``, ``m``, ``s``); ``0s`` for a
        ``created`` in the future.
    """
    elapsed = max((time.time() if now is None else now) - parse_iso(created), 0.0)
    for unit, seconds in (("d", 86400), ("h", 3600), ("m", 60)):
        if elapsed >= seconds:
            return f"{int(elapsed // seconds)}{unit}"
    return f"{int(elapsed)}s"
