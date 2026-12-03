"""``biased ls``: one line per run."""

import argparse

from biased.cli.common import Commands, lookup_errors, root_option
from biased.core.clock import age
from biased.store.reader import Index, existing_root

HEADER = ("ID", "KIND", "STATE", "AGE", "TAGS")


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser("ls", help="list runs", parents=[root_option()])
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Print the runs as aligned columns, oldest first.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``root``.

    Raises
    ------
    SystemExit
        When the root does not exist.
    """  # noqa: DOC502
    with lookup_errors():
        index = Index(existing_root(args.root))
    index.refresh()
    rows: list[tuple[str, ...]] = [HEADER]
    for entry in index.entries.values():
        meta = entry.meta
        tags = ",".join(meta["tags"])
        rows.append((entry.id, meta["kind"], str(entry.state()), age(meta["created"]), tags))
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(HEADER))]
    for row in rows:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths, strict=True)))
