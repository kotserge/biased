"""Console captures: the built-ins and their lookup by name.

Built-ins, each still reaching the terminal: ``descriptors`` tees file descriptors 1 and 2, so
output of C extensions and subprocesses is captured too; ``python`` tees ``sys.stdout`` and
``sys.stderr`` only, for hosts where redirecting descriptors misbehaves (such as Jupyter);
``none`` writes only the marker and the trailer. To the program, a terminal stays a terminal
under both tees, so colours and progress bars still show.
"""

import contextlib
import errno
import logging
import os
import sys
import termios
import threading
import tty
from pathlib import Path
from typing import IO, TextIO

from biased.collect.api import Console
from biased.collect.settings import collect
from biased.core import plugins

logger = logging.getLogger(__name__)

CHUNK_BYTES = 65536
# Seconds to wait for the copy threads after the descriptors are restored
JOIN_TIMEOUT = 5.0


class DescriptorConsole:
    """Tee file descriptors 1 and 2 into a log from :meth:`start` to :meth:`stop`.

    A descriptor that is a terminal is replaced by a pseudo-terminal of the terminal's size at
    :meth:`start` (a later resize does not reach it), any other by a pipe.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._saved: dict[int, int] = {}
        self._file: IO[bytes] | None = None

    def start(self, path: Path, marker: str) -> None:
        """Append ``marker``, then redirect descriptors 1 and 2 through pipes or pseudo-terminals.

        Parameters
        ----------
        path : Path
            The log file, appended to; its directory exists.
        marker : str
            Written to the log before any captured output; it should end in a newline.
        """
        self._file = path.open("ab", buffering=0)
        self._file.write(marker.encode())
        _flush_python_streams()
        for descriptor in (1, 2):
            self._saved[descriptor] = os.dup(descriptor)
            read_end, write_end = _channel(descriptor)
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
            The read end of the pipe or pseudo-terminal; closed on return.
        terminal : int
            The saved descriptor of the original stream.
        """
        while chunk := _read(source):
            # The terminal may have gone away; the log still gets the output
            with contextlib.suppress(OSError):
                os.write(terminal, chunk)
            with self._lock:
                if self._file is not None:
                    self._file.write(chunk)
        os.close(source)

    def stop(self, trailer: str | None) -> None:
        """Restore descriptors 1 and 2, wait for the copies to drain, append ``trailer``, close.

        Parameters
        ----------
        trailer : str | None
            Written into the log only, not the terminal; ``None`` writes nothing.
        """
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
        with self._lock:
            assert self._file is not None
            if trailer is not None:
                self._file.write(trailer.encode())
            self._file.close()
            self._file = None


class _Tee:
    """A text stream writing to ``stream`` and to ``log``.

    Parameters
    ----------
    stream : TextIO
        The original ``sys.stdout`` or ``sys.stderr``.
    log : TextIO
        The log file, shared by both tees.
    lock : threading.Lock
        Held while writing to ``log``.
    """

    def __init__(self, stream: TextIO, log: TextIO, lock: threading.Lock) -> None:
        self._stream = stream
        self._log = log
        self._lock = lock

    def write(self, text: str) -> int:
        """Write ``text`` to both.

        Parameters
        ----------
        text : str
            Any text.

        Returns
        -------
        int
            The length of ``text``.
        """
        # The terminal may have gone away; the log still gets the output
        with contextlib.suppress(OSError, ValueError):
            self._stream.write(text)
        with self._lock:
            self._log.write(text)
        return len(text)

    def flush(self) -> None:
        """Flush both."""
        with contextlib.suppress(OSError, ValueError):
            self._stream.flush()
        with self._lock:
            self._log.flush()

    def __getattr__(self, name: str) -> object:
        # Everything else (encoding, isatty, fileno, ...) is the wrapped stream's
        return getattr(self._stream, name)


class PythonConsole:
    """Tee ``sys.stdout`` and ``sys.stderr`` into a log from :meth:`start` to :meth:`stop`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._file: TextIO | None = None
        self._saved: tuple[TextIO, TextIO] | None = None

    def start(self, path: Path, marker: str) -> None:
        """Append ``marker``, then replace ``sys.stdout`` and ``sys.stderr`` by tees.

        Parameters
        ----------
        path : Path
            The log file, appended to; its directory exists.
        marker : str
            Written to the log before any captured output; it should end in a newline.
        """
        self._file = path.open("a", encoding="utf-8", errors="replace", buffering=1)
        self._file.write(marker)
        self._saved = (sys.stdout, sys.stderr)
        sys.stdout = _Tee(sys.stdout, self._file, self._lock)  # type: ignore[assignment]
        sys.stderr = _Tee(sys.stderr, self._file, self._lock)  # type: ignore[assignment]

    def stop(self, trailer: str | None) -> None:
        """Restore ``sys.stdout`` and ``sys.stderr``, append ``trailer``, close.

        Parameters
        ----------
        trailer : str | None
            Written into the log only, not the terminal; ``None`` writes nothing.
        """
        assert self._file is not None and self._saved is not None
        _flush_python_streams()
        sys.stdout, sys.stderr = self._saved
        with self._lock:
            if trailer is not None:
                self._file.write(trailer)
            self._file.close()
            self._file = None


class NoConsole:
    """Capture nothing: the log holds only the marker and the trailer."""

    def __init__(self) -> None:
        self._path: Path | None = None

    def start(self, path: Path, marker: str) -> None:
        """Append ``marker``.

        Parameters
        ----------
        path : Path
            The log file, appended to; its directory exists.
        marker : str
            The first line of this process in the log.
        """
        self._path = path
        with path.open("a", encoding="utf-8") as file:
            file.write(marker)

    def stop(self, trailer: str | None) -> None:
        """Append ``trailer``.

        Parameters
        ----------
        trailer : str | None
            ``None`` writes nothing.
        """
        assert self._path is not None
        if trailer is not None:
            with self._path.open("a", encoding="utf-8") as file:
                file.write(trailer)


CONSOLES: dict[str, type[Console]] = {
    "descriptors": DescriptorConsole,
    "python": PythonConsole,
    "none": NoConsole,
}


def console(name: str | None = None) -> Console:
    """The console capture called ``name``, constructed.

    Parameters
    ----------
    name : str | None
        A built-in or installed console name; ``None`` takes ``[collect]`` ``console``.

    Returns
    -------
    Console
        Not started yet.
    """
    chosen = collect().console if name is None else name
    return plugins.resolve("consoles", [chosen], CONSOLES)[chosen]()


def _channel(descriptor: int) -> tuple[int, int]:
    """A read end and a write end to put in place of ``descriptor``.

    Parameters
    ----------
    descriptor : int
        An open descriptor.

    Returns
    -------
    tuple[int, int]
        A pseudo-terminal of the same size when ``descriptor`` is a terminal, else a pipe.
    """
    if not os.isatty(descriptor):
        return os.pipe()
    read_end, write_end = os.openpty()
    termios.tcsetwinsize(write_end, termios.tcgetwinsize(descriptor))
    attributes = termios.tcgetattr(write_end)
    # No output processing, so a newline reaches the log as a newline, not CR LF
    attributes[tty.OFLAG] &= ~termios.OPOST
    termios.tcsetattr(write_end, termios.TCSANOW, attributes)
    return read_end, write_end


def _read(source: int) -> bytes:
    """The next chunk of ``source``.

    Parameters
    ----------
    source : int
        The read end of a pipe or pseudo-terminal.

    Returns
    -------
    bytes
        Empty once every writer closed it.

    Raises
    ------
    OSError
        On a failure other than a closed pseudo-terminal.
    """
    try:
        return os.read(source, CHUNK_BYTES)
    except OSError as error:
        # A pseudo-terminal whose writers all closed fails with EIO instead of reading empty
        if error.errno == errno.EIO:
            return b""
        raise


def _flush_python_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        # Replaced or closed by the caller
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.flush()
