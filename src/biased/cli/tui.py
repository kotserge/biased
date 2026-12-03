"""``biased tui``: the terminal explorer."""

import argparse

from biased.cli.common import Commands, root_option
from biased.core.layout import root_dir

# The top-level modules of the tui extra (rich comes with textual)
TUI_MODULES = ("textual", "textual_plotext", "rich")


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    summary = "browse runs in the terminal (needs biased[tui])"
    commands.add_parser("tui", help=summary, parents=[root_option()]).set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Browse the runs until the user quits.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``root``.

    Raises
    ------
    SystemExit
        Without the ``tui`` extra installed.
    ModuleNotFoundError
        When another module is missing.
    """
    # Textual is an optional dependency, imported only by this command
    try:
        from biased.tui.app import Explorer
    except ModuleNotFoundError as error:
        if error.name not in TUI_MODULES:
            raise
        raise SystemExit("biased tui needs the tui extra: install biased[tui]") from error

    Explorer(root_dir(args.root)).run()
