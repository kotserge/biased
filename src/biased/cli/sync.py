"""``biased sync``: copy runs from another root, such as one on a cluster, with rsync."""

import argparse
import shutil
import subprocess

from biased.cli.common import Commands, root_option
from biased.core.layout import layout, root_dir
from biased.store.reader import run_dirs
from biased.store.writer import make_root


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser(
        "sync",
        help="copy new and changed runs from another root (needs rsync)",
        parents=[root_option()],
    )
    parser.add_argument("source", help="the other root, as rsync names it: host:path or a path")
    parser.add_argument(
        "--no-files", action="store_true", help="leave out stored checkpoints and artifacts"
    )
    parser.set_defaults(handler=run)


def rsync_command(source: str, destination: str, *, files: bool) -> list[str]:
    """The rsync command copying the runs under ``source`` into ``destination``.

    Never deletes; leaves out the root's ``.gitignore``, staging directories and the temporary
    files of atomic writes.

    Parameters
    ----------
    source : str
        The other root, as rsync names it.
    destination : str
        The local root; must exist.
    files : bool
        Whether to copy the stored checkpoints and artifacts.

    Returns
    -------
    list[str]
        The arguments, ``rsync`` first.
    """
    names = layout()
    excludes = ["/.gitignore", f"/*/{names.staging_dir}/", ".*.tmp"]
    if not files:
        excludes.append(f"/*/{names.files_dir}/")
    options = [f"--exclude={pattern}" for pattern in excludes]
    return ["rsync", "--archive", *options, source.rstrip("/") + "/", destination + "/"]


def run(args: argparse.Namespace) -> None:
    """Copy the runs, then say how many there are and how many are new.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``source``, ``no_files`` and ``root``.

    Raises
    ------
    SystemExit
        Without rsync, or when rsync fails.
    """
    if shutil.which("rsync") is None:
        raise SystemExit("biased: sync needs rsync on the PATH")
    root = root_dir(args.root)
    make_root(root)
    before = {path.name for path in run_dirs(root)}
    command = rsync_command(args.source, str(root), files=not args.no_files)
    if subprocess.run(command, check=False).returncode != 0:
        raise SystemExit(f"biased: {' '.join(command)} failed")
    after = {path.name for path in run_dirs(root)}
    print(f"{len(after)} runs under {root}, {len(after - before)} new")
