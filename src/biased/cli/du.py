"""``biased du``: the disk usage of runs."""

import argparse

from biased.cli.common import Commands, human_size, lookup_errors, print_table, root_option
from biased.store.maintain import usage
from biased.store.reader import existing_root, find_dir, run_dirs

TOTAL = "total"


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser("du", help="show the disk usage of runs", parents=[root_option()])
    parser.add_argument(
        "ids", nargs="*", metavar="id", help="a run id or a unique part of it (default every run)"
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Print each run's bytes per part, largest run first, then the sum.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``ids`` and ``root``.

    Raises
    ------
    SystemExit
        When the root or a run does not exist.
    """  # noqa: DOC502
    with lookup_errors():
        directories = [find_dir(text, args.root) for text in args.ids] or list(
            run_dirs(existing_root(args.root))
        )
    parts = {directory.name: usage(directory) for directory in directories}
    ranked = sorted(parts.items(), key=lambda item: sum(item[1].values()), reverse=True)
    names = list(next(iter(parts.values()), {}))
    totals = {name: sum(sizes[name] for sizes in parts.values()) for name in names}

    rows: list[list[str]] = [["ID", TOTAL.upper(), *(name.upper() for name in names)]]
    for run_id, sizes in [*ranked, (TOTAL, totals)]:
        rows.append([run_id, human_size(sum(sizes.values())), *map(human_size, sizes.values())])
    print_table(rows)
