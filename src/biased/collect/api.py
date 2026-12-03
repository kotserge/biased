"""The contracts of the collectors; an implementation depends on this module only.

Implementations register under a name (see :mod:`biased.core.plugins`) and settings choose
them by that name: ``[collect]`` ``provenance``, ``probes`` and ``console``. The name is also
where their output goes: ``segments/<n>/segment.json`` under ``provenance.<name>`` and the
directory ``segments/<n>/<name>/`` for provenance files, and the prefix ``<name>.`` of every
quantity a probe samples.

A failing implementation does not fail the run: a provider's error is recorded in its place, and
a probe that cannot open or sample is skipped.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Provenance:
    """What a provider records about a segment.

    Attributes
    ----------
    values : Mapping[str, Any]
        JSON-safe values, written into ``segment.json``.
    files : Mapping[str, bytes]
        File contents by relative path, written under ``segments/<n>/<provider name>/``; a path
        must not be absolute or contain ``..``.
    """

    values: Mapping[str, Any]
    files: Mapping[str, bytes] = field(default_factory=dict[str, bytes])


class ProvenanceProvider(Protocol):
    """A source of facts about where a segment runs; constructed without arguments."""

    def collect(self, cwd: Path) -> Provenance:
        """What this provider knows about the process starting in ``cwd``.

        Parameters
        ----------
        cwd : Path
            The working directory of the process.

        Returns
        -------
        Provenance
            Called once per segment, before training starts.
        """
        ...


class Probe(Protocol):
    """A source of host quantities sampled over time; constructed without arguments."""

    def open(self) -> bool:
        """Prepare to sample.

        Returns
        -------
        bool
            ``False`` when this host has nothing to sample, so the probe is skipped.
        """
        ...

    def sample(self) -> Mapping[str, float]:
        """The current quantities, by name without the probe's prefix.

        Returns
        -------
        Mapping[str, float]
            Percentages and gigabytes by convention; a name holds no spaces.
        """
        ...

    def close(self) -> None:
        """Release what :meth:`open` acquired."""
        ...


class Console(Protocol):
    """A capture of the process's console output into a log file; constructed without arguments."""

    def start(self, path: Path, marker: str) -> None:
        """Append ``marker`` to the log at ``path``, then capture the console into it.

        Parameters
        ----------
        path : Path
            The log file, appended to; its directory exists.
        marker : str
            The first line of this process in the log, newline included.
        """
        ...

    def stop(self, trailer: str | None) -> None:
        """End the capture, append ``trailer`` to the log only, and close it.

        Parameters
        ----------
        trailer : str | None
            Written after the captured output, such as a traceback; ``None`` writes nothing.
        """
        ...
