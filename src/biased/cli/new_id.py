"""``biased id``: print a new run id."""

import argparse

from biased.cli.common import Commands
from biased.core.ids import new_id


def register(commands: Commands) -> None:
    """Add the command."""
    commands.add_parser("id", help="print a new run id").set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Print a new run id."""
    print(new_id())
