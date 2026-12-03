"""The ``[collect]`` settings."""

from dataclasses import dataclass

from biased.core.settings import section


@dataclass(frozen=True)
class ProcessSettings:
    """The ``[collect.process]`` settings of the ``process`` provider."""

    job_id_variables: tuple[str, ...]
    device_variables: tuple[str, ...]


@dataclass(frozen=True)
class GitSettings:
    """The ``[collect.git]`` settings of the ``git`` provider."""

    max_untracked_bytes: int


@dataclass(frozen=True)
class LockFileSettings:
    """The ``[collect.lock_files]`` settings of the ``lock_files`` provider."""

    names: tuple[str, ...]


@dataclass(frozen=True)
class CollectSettings:
    """The ``[collect]`` settings; see ``defaults.toml``."""

    provenance: tuple[str, ...]
    probes: tuple[str, ...]
    console: str
    system_interval: float
    process: ProcessSettings
    git: GitSettings
    lock_files: LockFileSettings


def collect() -> CollectSettings:
    """The ``[collect]`` settings.

    Returns
    -------
    CollectSettings
        Built once per process; see :func:`~biased.core.settings.reload`.
    """
    return section("collect", CollectSettings)
