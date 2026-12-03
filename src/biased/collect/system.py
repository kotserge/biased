"""System probes: the built-ins, their lookup by name, and the sampler that drives them.

Built-ins: ``cpu`` and ``memory`` through psutil, ``nvidia`` through NVML when ``pynvml`` imports
and a driver answers.
"""

import logging
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import psutil

from biased.collect.api import Probe
from biased.collect.settings import collect
from biased.core import plugins
from biased.core.io import append_jsonl

logger = logging.getLogger(__name__)


class CpuProbe:
    """``percent``: CPU use over all cores since the previous sample."""

    def open(self) -> bool:
        """Take the reference point of the first sample.

        Returns
        -------
        bool
            Always ``True``.
        """
        # The first cpu_percent call has no reference point and returns 0
        psutil.cpu_percent(interval=None)
        return True

    def sample(self) -> Mapping[str, float]:
        """The CPU use.

        Returns
        -------
        Mapping[str, float]
            ``percent``.
        """
        return {"percent": psutil.cpu_percent(interval=None)}

    def close(self) -> None:
        """Nothing to release."""


class MemoryProbe:
    """``percent`` and ``gb``: virtual memory in use."""

    def open(self) -> bool:
        """Nothing to prepare.

        Returns
        -------
        bool
            Always ``True``.
        """
        return True

    def sample(self) -> Mapping[str, float]:
        """The memory in use.

        Returns
        -------
        Mapping[str, float]
            ``percent`` and ``gb``.
        """
        memory = psutil.virtual_memory()
        return {"percent": memory.percent, "gb": memory.used / 1e9}

    def close(self) -> None:
        """Nothing to release."""


class NvidiaProbe:
    """``gpu<i>.utilization``, ``gpu<i>.memory_percent`` and ``gpu<i>.memory_gb`` per GPU."""

    def __init__(self) -> None:
        self._nvml: Any = None

    def open(self) -> bool:
        """Initialise NVML.

        Returns
        -------
        bool
            ``False`` without ``pynvml`` or an NVIDIA driver.
        """
        try:
            import pynvml  # pyright: ignore[reportMissingImports]

            pynvml.nvmlInit()
        except Exception:  # any failure means no NVIDIA GPUs to sample
            return False
        self._nvml = pynvml
        return True

    def sample(self) -> Mapping[str, float]:
        """Utilization and memory of every GPU.

        Returns
        -------
        Mapping[str, float]
            Three quantities per GPU index.
        """
        nvml = self._nvml
        values: dict[str, float] = {}
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = nvml.nvmlDeviceGetHandleByIndex(index)
            utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
            memory = nvml.nvmlDeviceGetMemoryInfo(handle)
            values[f"gpu{index}.utilization"] = float(utilization.gpu)
            values[f"gpu{index}.memory_percent"] = 100.0 * memory.used / memory.total
            values[f"gpu{index}.memory_gb"] = memory.used / 1e9
        return values

    def close(self) -> None:
        """Shut NVML down."""
        self._nvml.nvmlShutdown()


PROBES: dict[str, type[Probe]] = {"cpu": CpuProbe, "memory": MemoryProbe, "nvidia": NvidiaProbe}


def probes(names: Iterable[str] | None = None) -> dict[str, Probe]:
    """The probes called ``names``, constructed, in that order.

    Parameters
    ----------
    names : Iterable[str] | None
        Built-in or installed probe names; ``None`` takes ``[collect]`` ``probes``.

    Returns
    -------
    dict[str, Probe]
        Name to probe, not opened yet.
    """
    chosen = collect().probes if names is None else names
    return {name: cls() for name, cls in plugins.resolve("probes", chosen, PROBES).items()}


class Sampler:
    """Append a sample of ``probes`` to ``path`` at start, every ``interval``, and at stop.

    Each quantity is stored as ``<probe name>.<quantity>``. A probe that does not open, or fails
    to sample, is left out of that sample and logged.

    Parameters
    ----------
    path : Path
        ``system/<host>.jsonl``; its directory must exist.
    probes : Mapping[str, Probe]
        Name to probe, not opened yet; the sampler opens and closes them.
    interval : float
        Seconds between samples.
    """

    def __init__(self, path: Path, probes: Mapping[str, Probe], interval: float) -> None:
        self.path = path
        self.interval = interval
        self._probes = dict(probes)
        self._open: dict[str, Probe] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="biased-system", daemon=True)

    def start(self) -> None:
        """Open the probes and begin sampling in a background thread."""
        for name, probe in self._probes.items():
            try:
                if probe.open():
                    self._open[name] = probe
            # Any failure of a probe, built in or installed, skips it
            except Exception:
                logger.exception("system probe %s cannot open", name)
        self._thread.start()

    def sample(self) -> dict[str, float]:
        """One sample of every open probe.

        Returns
        -------
        dict[str, float]
            ``<probe name>.<quantity>`` to value.
        """
        values: dict[str, float] = {}
        for name, probe in self._open.items():
            try:
                values |= {f"{name}.{key}": value for key, value in probe.sample().items()}
            except Exception:
                logger.exception("system probe %s cannot sample", name)
        return values

    def _write(self) -> None:
        try:
            append_jsonl(self.path, [{"time": time.time(), "values": self.sample()}])
        except OSError:
            logger.exception("system metrics: cannot write %s", self.path)

    def _loop(self) -> None:
        self._write()
        while not self._stop.wait(self.interval):
            self._write()
        self._write()

    def stop(self) -> None:
        """Take a last sample, end the thread and close the probes."""
        self._stop.set()
        self._thread.join()
        for name, probe in self._open.items():
            try:
                probe.close()
            except Exception:
                logger.exception("system probe %s cannot close", name)
