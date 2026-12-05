"""The ``biased`` command; each subcommand is a ``register`` function of :data:`COMMANDS`.

``register(commands)`` adds its parser to ``commands`` and sets its ``handler``, a function of the
parsed arguments. Installed packages add commands under the entry point group
``biased.commands`` (see :mod:`biased.core.plugins`).
"""

import argparse
from collections.abc import Callable, Sequence
from typing import Any

from biased.cli import du, gc, ls, new_id, note, reproduce, rm, show, sync, tag, tree, tui
from biased.core import plugins

COMMANDS: dict[str, Callable[[Any], None]] = {
    "du": du.register,
    "gc": gc.register,
    "id": new_id.register,
    "ls": ls.register,
    "note": note.register,
    "reproduce": reproduce.register,
    "rm": rm.register,
    "show": show.register,
    "sync": sync.register,
    "tag": tag.register,
    "tree": tree.register,
    "tui": tui.register,
}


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
    for register in plugins.available("commands", COMMANDS).values():
        register(commands)
    args = parser.parse_args(argv)
    args.handler(args)
