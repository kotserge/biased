"""``biased note``: set the note of a run."""

import argparse

from biased.cli.common import Commands, lookup_errors, root_option
from biased.store.annotate import annotate
from biased.store.reader import find_dir


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser("note", help="set the note of a run", parents=[root_option()])
    parser.add_argument("id", help="the run id or a unique part of it")
    parser.add_argument("text", help="the note; an empty string clears it")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Replace the run's note.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``id``, ``text`` and ``root``.

    Raises
    ------
    SystemExit
        When the root or the run does not exist.
    """  # noqa: DOC502
    with lookup_errors():
        directory = find_dir(args.id, args.root)
    annotate(directory, note=args.text)
