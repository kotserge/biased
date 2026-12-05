"""What the commands share: their subparsers, ``--root``, lookup errors, tables and sizes."""

import argparse
from collections.abc import Generator, Sequence
from contextlib import contextmanager

from biased.core.layout import layout

type Commands = argparse._SubParsersAction[argparse.ArgumentParser]  # pyright: ignore[reportPrivateUsage]


def root_option() -> argparse.ArgumentParser:
    """A parent parser adding ``--root``.

    Returns
    -------
    argparse.ArgumentParser
        Pass in ``parents=`` of a command's parser.
    """
    names = layout()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--root", help=f"the run directory root (default ${names.root_env}, else ./{names.root})"
    )
    return parser


@contextmanager
def lookup_errors() -> Generator[None]:
    """Exit with the message of a failed lookup of a run or the root, without a traceback.

    Yields
    ------
    None
        While the lookup runs.

    Raises
    ------
    SystemExit
        When the block raises ``LookupError`` or ``FileNotFoundError``.
    """
    try:
        yield
    except (LookupError, FileNotFoundError) as error:
        raise SystemExit(f"biased: {error}") from error


def print_table(rows: Sequence[Sequence[object]]) -> None:
    """Print ``rows`` as columns separated by two spaces, each as wide as its widest cell.

    Parameters
    ----------
    rows : Sequence[Sequence[object]]
        The header first; every row as long as it.
    """
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths, strict=True)))


# Binary units, each 2**10 times the one before
UNITS = ("B", "KiB", "MiB", "GiB", "TiB")
UNIT_BITS = 10


def human_size(size: int) -> str:
    """``size`` bytes in the largest binary unit that keeps it at least 1.

    Parameters
    ----------
    size : int
        Bytes, at least 0.

    Returns
    -------
    str
        Such as ``512 B`` or ``1.5 GiB``.
    """
    power = min(max(size.bit_length() - 1, 0) // UNIT_BITS, len(UNITS) - 1)
    if power == 0:
        return f"{size} B"
    return f"{size / 2 ** (power * UNIT_BITS):.1f} {UNITS[power]}"
