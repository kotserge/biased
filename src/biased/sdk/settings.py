"""The ``[sdk]`` settings."""

from dataclasses import dataclass

from biased.core.settings import section


@dataclass(frozen=True)
class SdkSettings:
    """The ``[sdk]`` settings; see ``defaults.toml``."""

    flush_interval: float
    stop_signal: str


def sdk() -> SdkSettings:
    """The ``[sdk]`` settings.

    Returns
    -------
    SdkSettings
        Built once per process; see :func:`~biased.core.settings.reload`.
    """
    return section("sdk", SdkSettings)
