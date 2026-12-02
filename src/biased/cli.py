"""The ``biased`` command: ``id``, ``ls``, ``show`` and ``tui``."""

import argparse
from collections.abc import Sequence

import yaml

from biased.core.clock import age
from biased.core.ids import new_id
from biased.core.layout import DEFAULT_ROOT, DEFAULT_ROOT_ENV, root_dir
from biased.read.stored import StoredRun, children, describe, find, run_dirs


def _ls(args: argparse.Namespace) -> None:
    rows = [("ID", "KIND", "STATE", "AGE", "GROUP", "TAGS")]
    for path in run_dirs(args.root):
        run = StoredRun(path)
        meta = run.meta
        tags = ",".join(meta["tags"])
        rows.append((run.id, meta["kind"], run.state, age(meta["created"]), meta["group"], tags))
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths, strict=True)))


def _show(args: argparse.Namespace) -> None:
    run = find(args.id, args.root)
    description = describe(run, children(run.id, args.root))
    traceback = description.pop("traceback")
    print(yaml.safe_dump(description, sort_keys=False), end="")
    if traceback:
        print("traceback: |")
        print("  " + traceback.rstrip().replace("\n", "\n  "))


def _tui(args: argparse.Namespace) -> None:
    from biased.tui import main as tui_main

    tui_main(root_dir(args.root))


def main(argv: Sequence[str] | None = None) -> None:
    """The console entry."""
    parser = argparse.ArgumentParser(prog="biased", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("id", help="print a new run id").set_defaults(
        handler=lambda _: print(new_id())
    )
    root_help = f"the run directory root (default ${DEFAULT_ROOT_ENV}, else ./{DEFAULT_ROOT})"
    ls = commands.add_parser("ls", help="list runs")
    ls.add_argument("--root", help=root_help)
    ls.set_defaults(handler=_ls)
    show = commands.add_parser("show", help="show one run")
    show.add_argument("id", help="the run id or a unique part of it")
    show.add_argument("--root", help=root_help)
    show.set_defaults(handler=_show)
    tui = commands.add_parser("tui", help="browse runs in the terminal (needs biased[tui])")
    tui.add_argument("--root", help=root_help)
    tui.set_defaults(handler=_tui)

    args = parser.parse_args(argv)
    args.handler(args)
