"""``biased tui``: the terminal explorer."""

import argparse

from biased.cli.common import Commands, lookup_errors, root_option
from biased.store.reader import existing_root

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
        Without the ``tui`` extra installed, or when the root does not exist.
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

    with lookup_errors():
        root = existing_root(args.root)
    Explorer(root).run()
