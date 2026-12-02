"""File-descriptor level capture of stdout and stderr into a log file, still reaching the terminal.

Output of C extensions and subprocesses goes through the same descriptors, so it is captured too.
"""

import contextlib
import logging
import os
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

CHUNK_BYTES = 65536
# Seconds to wait for the copy threads after the descriptors are restored
JOIN_TIMEOUT = 5.0


class Capture:
    """Tee file descriptors 1 and 2 into ``path`` from :meth:`start` to :meth:`stop`.

    Parameters
    ----------
    path : Path
        The log file; appended to, its directory must exist.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._saved: dict[int, int] = {}
        self._file = None

    def start(self, marker: str) -> None:
        """Append ``marker``, then redirect descriptors 1 and 2 through pipes.

        Parameters
        ----------
        marker : str
            Written to the log before any captured output; it should end in a newline.
        """
        self._file = self.path.open("ab", buffering=0)
        self._file.write(marker.encode())
        _flush_python_streams()
        for descriptor in (1, 2):
            self._saved[descriptor] = os.dup(descriptor)
            read_end, write_end = os.pipe()
            os.dup2(write_end, descriptor)
            os.close(write_end)
            thread = threading.Thread(
                target=self._copy,
                args=(read_end, self._saved[descriptor]),
                name=f"biased-capture-{descriptor}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

    def _copy(self, source: int, terminal: int) -> None:
        """Copy ``source`` to ``terminal`` and the log until every writer closed it.

        Parameters
        ----------
        source : int
            The read end of the pipe; closed on return.
        terminal : int
            The saved descriptor of the original stream.
        """
        while chunk := os.read(source, CHUNK_BYTES):
            # The terminal may have gone away; the log still gets the output
            with contextlib.suppress(OSError):
                os.write(terminal, chunk)
            with self._lock:
                if self._file is not None:
                    self._file.write(chunk)
        os.close(source)

    def stop(self) -> None:
        """Restore descriptors 1 and 2 and wait for the copies to drain."""
        _flush_python_streams()
        for descriptor, saved in self._saved.items():
            os.dup2(saved, descriptor)
        for thread in self._threads:
            # A subprocess that inherited the pipe keeps it open; its later output is lost
            thread.join(JOIN_TIMEOUT)
        for saved in self._saved.values():
            os.close(saved)
        self._saved.clear()
        self._threads.clear()

    def append(self, text: str) -> None:
        """Write ``text`` into the log only, not the terminal.

        Parameters
        ----------
        text : str
            Written as UTF-8; only between :meth:`start` and :meth:`close`.
        """
        with self._lock:
            assert self._file is not None
            self._file.write(text.encode())

    def close(self) -> None:
        """Close the log file; call after :meth:`stop`."""
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


def _flush_python_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        # Replaced or closed by the caller
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.flush()
