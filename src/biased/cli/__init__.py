"""The ``biased`` command; each subcommand is a module listed in :data:`COMMANDS`.

A command module exposes ``register(commands)``, which adds its parser to ``commands`` and sets
its ``handler``, a function of the parsed arguments.
"""

import argparse
from collections.abc import Sequence

from biased.cli import ls, new_id, show, tui

COMMANDS = (new_id, ls, show, tui)


def main(argv: Sequence[str] | None = None) -> None:
    """The console entry.

    Parameters
    ----------
    argv : Sequence[str] | None
        The arguments after the program name; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        prog="biased", description="A local, file-based run logger with a terminal explorer."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        command.register(commands)
    args = parser.parse_args(argv)
    args.handler(args)
