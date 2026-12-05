"""``biased tag``: add or remove tags of runs."""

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
    parser = commands.add_parser("tag", help="add or remove tags of a run", parents=[root_option()])
    parser.add_argument("id", help="the run id or a unique part of it")
    parser.add_argument("tags", nargs="+", metavar="tag", help="a tag to add")
    parser.add_argument("-d", "--delete", action="store_true", help="remove the tags instead")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Edit the run's tags and print them.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``id``, ``tags``, ``delete`` and ``root``.

    Raises
    ------
    SystemExit
        When the root or the run does not exist.
    """  # noqa: DOC502
    with lookup_errors():
        directory = find_dir(args.id, args.root)
    if args.delete:
        annotations = annotate(directory, remove=args.tags)
    else:
        annotations = annotate(directory, add=args.tags)
    print(f"{directory.name}: {','.join(annotations['tags'])}")
