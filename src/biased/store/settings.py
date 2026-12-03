"""The ``[store]`` settings."""

from dataclasses import dataclass

from biased.core.settings import section


@dataclass(frozen=True)
class StoreSettings:
    """The ``[store]`` settings; see ``defaults.toml``."""

    heartbeat_interval: float
    keep_checkpoints: list[str]


def store() -> StoreSettings:
    """The ``[store]`` settings.

    Returns
    -------
    StoreSettings
        Built once per process; see :func:`~biased.core.settings.reload`.
    """
    return section("store", StoreSettings)
