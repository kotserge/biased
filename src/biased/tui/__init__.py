"""The terminal explorer (``biased[tui]``); importing this package does not import Textual."""

from pathlib import Path


def main(root: Path) -> None:
    """Browse the runs under ``root`` until the user quits.

    Parameters
    ----------
    root : Path
        The directory of run directories; it need not exist yet.
    """
    from biased.tui.app import Explorer

    Explorer(root).run()
