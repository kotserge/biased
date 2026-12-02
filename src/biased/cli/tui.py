"""``biased tui``: the terminal explorer."""

import argparse

from biased.cli.common import Commands, root_option
from biased.core.layout import root_dir


def register(commands: Commands) -> None:
    """Add the command."""
    summary = "browse runs in the terminal (needs biased[tui])"
    commands.add_parser("tui", help=summary, parents=[root_option()]).set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Browse the runs until the user quits."""
    # Textual is an optional dependency, imported only by this command
    from biased.tui import main

    main(root_dir(args.root))
