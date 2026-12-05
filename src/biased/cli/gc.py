"""``biased gc``: delete what runs left behind, after a confirmation."""

import argparse
import time

from biased.cli.common import Commands, human_size, lookup_errors, print_table, root_option
from biased.cli.rm import confirm
from biased.store.maintain import collect, garbage
from biased.store.reader import existing_root, run_dirs


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser(
        "gc",
        help="delete staged and orphaned files of runs not running, after a confirmation",
        parents=[root_option()],
    )
    parser.add_argument(
        "--failed",
        action="store_true",
        help="also delete the checkpoints of failed runs, except those a child run names",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="delete without asking")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """List what may be deleted with its reason and size, then delete it once confirmed.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``failed``, ``yes`` and ``root``.

    Raises
    ------
    SystemExit
        When the root does not exist, or nothing is deleted after asking.
    """
    with lookup_errors():
        root = existing_root(args.root)
    items = [item for path in run_dirs(root) for item in garbage(path, failed=args.failed)]
    if not items:
        print("nothing to delete")
        return
    rows = [("REASON", "SIZE", "PATH")]
    rows += [(item.reason, human_size(item.size), str(item.run / item.path)) for item in items]
    print_table(rows)
    total = human_size(sum(item.size for item in items))
    if not args.yes and not confirm(f"delete {len(items)} item(s), {total}? [y/N] "):
        raise SystemExit("biased: nothing deleted")
    collect(items, time.time())
