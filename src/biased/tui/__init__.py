"""The terminal explorer (``biased[tui]``); importing this package does not import Textual."""

from pathlib import Path


def main(root: Path) -> None:
    """Browse the runs under ``root`` until the user quits."""
    from biased.tui.app import Explorer

    Explorer(root).run()
