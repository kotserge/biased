"""Host system metrics: CPU and memory through psutil, NVIDIA GPUs through NVML when importable."""

import logging
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from biased.core.io import append_jsonl
from biased.write.settings import writer

logger = logging.getLogger(__name__)


def _nvml() -> Any | None:
    """The initialised ``pynvml`` module, or ``None`` without NVML or an NVIDIA driver.

    Returns
    -------
    Any | None
        ``pynvml`` after ``nvmlInit``.
    """
    try:
        import pynvml  # pyright: ignore[reportMissingImports]

        pynvml.nvmlInit()
    except Exception:  # any failure means no NVIDIA GPUs to sample
        return None
    return pynvml


def _gpu_values(nvml: Any) -> dict[str, float]:
    values: dict[str, float] = {}
    for index in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        utilization = nvml.nvmlDeviceGetUtilizationRates(handle)
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        values[f"gpu{index}.utilization"] = float(utilization.gpu)
        values[f"gpu{index}.memory_percent"] = 100.0 * memory.used / memory.total
        values[f"gpu{index}.memory_gb"] = memory.used / 1e9
    return values


def sample(nvml: Any | None) -> dict[str, float]:
    """One sample of the host: percentages and gigabytes, keyed by quantity.

    Parameters
    ----------
    nvml : Any | None
        The initialised ``pynvml`` module; ``None`` samples no GPUs.

    Returns
    -------
    dict[str, float]
        ``cpu.percent``, ``memory.percent`` and ``memory.gb``, then ``gpu<i>.*`` per GPU.
    """
    memory = psutil.virtual_memory()
    values = {
        "cpu.percent": psutil.cpu_percent(interval=None),
        "memory.percent": memory.percent,
        "memory.gb": memory.used / 1e9,
    }
    if nvml is not None:
        values |= _gpu_values(nvml)
    return values


class Sampler:
    """Append a sample to ``path`` at start, every ``[writer]`` ``system_interval``, and at stop.

    Parameters
    ----------
    path : Path
        ``system/<host>.jsonl``; its directory must exist.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="biased-system", daemon=True)
        self._nvml = None

    def start(self) -> None:
        """Begin sampling in a background thread."""
        self._nvml = _nvml()
        # The first cpu_percent call has no reference point and returns 0
        psutil.cpu_percent(interval=None)
        self._thread.start()

    def _write(self) -> None:
        try:
            append_jsonl(self.path, [{"time": time.time(), "values": sample(self._nvml)}])
        except OSError:
            logger.exception("system metrics: cannot write %s", self.path)

    def _loop(self) -> None:
        self._write()
        while not self._stop.wait(writer().system_interval):
            self._write()
        self._write()

    def stop(self) -> None:
        """Take a last sample and end the thread."""
        self._stop.set()
        self._thread.join()
