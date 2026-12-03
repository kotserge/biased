"""What the commands share: the subparsers they register with, ``--root``, and lookup errors."""

import argparse
from collections.abc import Generator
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
