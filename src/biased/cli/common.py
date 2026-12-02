"""What the commands share: the subparsers they register with and the ``--root`` option."""

import argparse

from biased.core.layout import layout

type Commands = argparse._SubParsersAction[argparse.ArgumentParser]  # pyright: ignore[reportPrivateUsage]


def root_option() -> argparse.ArgumentParser:
    """A parent parser adding ``--root``.

    Returns
    -------
    argparse.ArgumentParser
        Pass in ``parents=`` of a command's parser.
    """
    names = layout()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--root", help=f"the run directory root (default ${names.root_env}, else ./{names.root})"
    )
    return parser
