"""``biased rm``: delete runs."""

import argparse
import shutil
from pathlib import Path

from biased.cli.common import Commands, lookup_errors, root_option
from biased.core.rules import State
from biased.store.reader import children, find_dir, read_run


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser("rm", help="delete runs", parents=[root_option()])
    parser.add_argument("ids", nargs="+", metavar="id", help="a run id or a unique part of it")
    parser.add_argument("-y", "--yes", action="store_true", help="delete without asking")
    parser.add_argument(
        "-f", "--force", action="store_true", help="delete parents even when their children stay"
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Delete the run directories after a confirmation; nothing when any run is refused.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``ids``, ``yes``, ``force`` and ``root``.

    Raises
    ------
    SystemExit
        When the root or a run does not exist, a run is still running, or, without ``force``,
        a run has a child that is not deleted with it.
    """  # noqa: DOC502
    with lookup_errors():
        directories = {path.name: path for path in (find_dir(text, args.root) for text in args.ids)}
    refusals = [refusal(run_id, directories, args.root, force=args.force) for run_id in directories]
    errors = [error for error in refusals if error]
    if errors:
        raise SystemExit("biased: " + "\nbiased: ".join(errors))

    for directory in directories.values():
        print(directory)
    if not args.yes and not confirm(f"delete {len(directories)} run(s)? [y/N] "):
        raise SystemExit("biased: nothing deleted")
    for directory in directories.values():
        shutil.rmtree(directory)


def refusal(
    run_id: str, directories: dict[str, Path], root: str | None, *, force: bool
) -> str | None:
    """Why ``run_id`` may not be deleted along with ``directories``, else ``None``.

    Parameters
    ----------
    run_id : str
        A key of ``directories``.
    directories : dict[str, Path]
        Every run to delete, by id.
    root : str | None
        The directory of run directories, as for :func:`~biased.store.reader.children`.
    force : bool
        Whether a child not in ``directories`` is allowed; it keeps a broken parent link.

    Returns
    -------
    str | None
        The reason: the run is ``running``, or, without ``force``, a child of it is not in
        ``directories``.
    """
    if read_run(directories[run_id]).state is State.RUNNING:
        return f"{run_id} is running"
    if force:
        return None
    kept = [child for child in children(run_id, root) if child not in directories]
    if kept:
        return (
            f"{run_id} hands checkpoints on to {', '.join(kept)}; delete them too or pass --force"
        )
    return None


def confirm(prompt: str) -> bool:
    """Whether the answer to ``prompt`` is yes; no answer (end of input) is no.

    Parameters
    ----------
    prompt : str
        The question.

    Returns
    -------
    bool
        ``True`` for ``y`` or ``yes``, in any case.
    """
    try:
        answer = input(prompt)
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}
