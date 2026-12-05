"""``biased ls``: one line per run, filtered and sorted by its fields."""

import argparse
from typing import Any

from biased.cli.common import Commands, lookup_errors, root_option
from biased.core.clock import age
from biased.sdk.search import RunFields, ordered, parse
from biased.store.reader import Index, existing_root

HEADER = ("ID", "KIND", "STATE", "AGE", "TAGS")
QUERY_HELP = (
    "only runs passing every key<op>value term (ops = != < <= > >= ~), e.g. "
    "'config.lr<1e-3 state=finished'; other words are a regex over id, kind, tags and note"
)


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser("ls", help="list runs", parents=[root_option()])
    parser.add_argument("-w", "--where", default="", help=QUERY_HELP)
    parser.add_argument(
        "-s", "--sort", help="a field to sort by, e.g. summary.val/loss.best; shown as a column"
    )
    parser.add_argument("-r", "--reverse", action="store_true", help="sort largest first")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Print the runs as aligned columns, oldest first unless sorted.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``where``, ``sort``, ``reverse`` and ``root``.

    Raises
    ------
    SystemExit
        When the root does not exist.
    """  # noqa: DOC502
    with lookup_errors():
        index = Index(existing_root(args.root))
    index.refresh()
    query = parse(args.where)
    sections = query.sections | ({args.sort.split(".", 1)[0]} if args.sort else set())
    reader = RunFields()
    found = [(entry, reader.of(entry, sections)) for entry in index.entries.values()]
    found = [(entry, fields) for entry, fields in found if query.matches(fields)]
    if args.sort:
        found = ordered(found, lambda pair: pair[1].get(args.sort), descending=args.reverse)

    header = (*HEADER, args.sort.upper()) if args.sort else HEADER
    rows: list[tuple[Any, ...]] = [header]
    for entry, fields in found:
        row = (entry.id, fields["kind"], fields["state"], age(fields["created"]))
        row += (",".join(fields["tags"]),)
        rows.append((*row, fields.get(args.sort, "")) if args.sort else row)
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(header))]
    for row in rows:
        print("  ".join(str(value).ljust(width) for value, width in zip(row, widths, strict=True)))
