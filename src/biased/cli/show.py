"""``biased show``: one run as YAML."""

import argparse

import yaml

from biased.cli.common import Commands, lookup_errors, root_option
from biased.sdk.query import describe
from biased.store.reader import children, find_dir, read_run


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser("show", help="show one run", parents=[root_option()])
    parser.add_argument("id", help="the run id or a unique part of it")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Print the description of the run, its traceback as a literal block.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``id`` and ``root``.

    Raises
    ------
    SystemExit
        When the root or the run does not exist.
    """  # noqa: DOC502
    with lookup_errors():
        directory = find_dir(args.id, args.root)
    stored = read_run(directory)
    description = describe(stored, children(stored.id, args.root))
    traceback = description.pop("traceback")
    print(yaml.safe_dump(description, sort_keys=False), end="")
    if traceback:
        print("traceback: |")
        print("  " + traceback.rstrip().replace("\n", "\n  "))
