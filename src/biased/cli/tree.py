"""``biased tree``: the lineage of runs."""

import argparse

from biased.cli.common import Commands, lookup_errors, root_option
from biased.sdk.lineage import tree_rows
from biased.store.reader import Index, existing_root, find_dir

# Put after the run the command was asked about
FOCUS_MARK = "  <-"


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser(
        "tree", help="show runs as trees of parents and children", parents=[root_option()]
    )
    parser.add_argument(
        "id", nargs="?", help="only the trees holding this run (an id or a unique part of it)"
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Print one line per run under each of its parents: id, kind, state and tags.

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
        index = Index(existing_root(args.root))
        focus = find_dir(args.id, args.root).name if args.id else None
    index.refresh()
    entries = index.entries
    parents = {run_id: [p["id"] for p in e.meta["parents"]] for run_id, e in entries.items()}
    for prefix, run_id in tree_rows(parents, focus):
        entry = entries[run_id]
        tags = f"  [{','.join(entry.tags)}]" if entry.tags else ""
        mark = FOCUS_MARK if run_id == focus else ""
        print(f"{prefix}{run_id}  {entry.meta['kind']}  {entry.state()}{tags}{mark}")
