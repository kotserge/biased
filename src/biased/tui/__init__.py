"""The terminal explorer (``biased[tui]``); only :mod:`biased.tui.app` imports Textual."""

from pathlib import Path


def main(root: Path) -> None:
    """Browse the runs under ``root`` until the user quits."""
    from biased.tui.app import Explorer

    Explorer(root).run()
