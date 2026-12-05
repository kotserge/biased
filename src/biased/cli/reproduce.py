"""``biased reproduce``: check out the source a run ran in a new git worktree."""

import argparse
import shlex
from pathlib import Path

from biased.cli.common import Commands, lookup_errors, root_option
from biased.collect.provenance import git_root
from biased.sdk.reproduce import default_worktree, reproduce
from biased.store.reader import find_dir, read_run


def register(commands: Commands) -> None:
    """Add the command.

    Parameters
    ----------
    commands : Commands
        The subparsers of ``biased``.
    """
    parser = commands.add_parser(
        "reproduce",
        help="check out the source a run ran in a new git worktree",
        parents=[root_option()],
    )
    parser.add_argument("id", help="the run id or a unique part of it")
    parser.add_argument(
        "--segment", type=int, default=-1, help="the segment to reproduce (default the latest)"
    )
    parser.add_argument("--dir", help="the new worktree (default <repo>-<id> beside the repo)")
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> None:
    """Add the worktree, apply the run's patch and print how to run it again.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments: ``id``, ``segment``, ``dir`` and ``root``.

    Raises
    ------
    SystemExit
        Outside a git work tree; when the run or its commit is not found, the worktree exists,
        or git fails.
    """
    repo = git_root(Path.cwd())
    if repo is None:
        raise SystemExit("biased: run reproduce inside the run's git repository")
    with lookup_errors():
        stored = read_run(find_dir(args.id, args.root))
    worktree = Path(args.dir).absolute() if args.dir else default_worktree(repo, stored.id)
    try:
        result = reproduce(stored, args.segment, repo, worktree)
    except (LookupError, FileExistsError, RuntimeError) as error:
        raise SystemExit(f"biased: {error}") from error

    changes = "uncommitted changes applied" if result.patched else "no uncommitted changes"
    print(f"worktree: {result.worktree} at {result.sha[:12]}, {changes}")
    for name in result.skipped:
        print(f"missing: {name} (untracked and too large for the patch)")
    print(f"config:   {result.config}")
    print(f"cd {shlex.quote(str(result.cwd))}")
    print(f"argv: {shlex.join(result.argv)}")
