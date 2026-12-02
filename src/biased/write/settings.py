"""The ``[writer]`` settings."""

from dataclasses import dataclass

from biased.core.settings import section


@dataclass(frozen=True)
class WriterSettings:
    """The ``[writer]`` settings; see ``defaults.toml``."""

    flush_interval: float
    heartbeat_interval: float
    system_interval: float


def writer() -> WriterSettings:
    """The ``[writer]`` settings.

    Returns
    -------
    WriterSettings
        Built once per process; see :func:`~biased.core.settings.reload`.
    """
    return section("writer", WriterSettings)
