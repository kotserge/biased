"""Reproducing a run's source: a git worktree at its commit with its uncommitted changes."""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biased.collect.provenance import SOURCE_PATCH
from biased.store.reader import RunReader

GIT_PROVIDER = "git"
PROCESS_PROVIDER = "process"


@dataclass(frozen=True)
class Reproduction:
    """A worktree holding the source a run segment ran.

    Attributes
    ----------
    worktree : Path
        The new worktree, detached at :attr:`sha`.
    sha : str
        The commit the segment ran.
    patched : bool
        Whether the segment's uncommitted changes were applied.
    skipped : list[str]
        Untracked files the segment left out of its patch, relative to the work tree.
    cwd : Path
        Where the segment ran, moved into :attr:`worktree` when it ran inside ``repo``.
    argv : list[str]
        The segment's ``sys.argv``.
    config : Path
        The segment's ``config.yaml``.
    """

    worktree: Path
    sha: str
    patched: bool
    skipped: list[str]
    cwd: Path
    argv: list[str]
    config: Path


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run git in ``cwd``.

    Parameters
    ----------
    *args : str
        The command and its arguments.
    cwd : Path
        Where git runs.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished process, output captured.

    Raises
    ------
    RuntimeError
        When git exits non-zero; holds its standard error.
    """
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result


def recorded(run: RunReader, segment: int, provider: str) -> dict[str, Any]:
    """What ``provider`` recorded about ``segment`` of ``run``.

    Parameters
    ----------
    run : RunReader
        The run, refreshed.
    segment : int
        An index into its segments; negative counts from the latest.
    provider : str
        The provider's name.

    Returns
    -------
    dict[str, Any]
        Its values.

    Raises
    ------
    LookupError
        When the run has no such segment, or the provider recorded nothing or an error.
    """
    try:
        values = run.segments[segment]["provenance"].get(provider) or {}
    except IndexError:
        raise LookupError(f"{run.id} has no segment {segment}") from None
    if not values or "error" in values:
        reason = values.get("error", "nothing")
        raise LookupError(f"{run.id} segment {segment}: the {provider} provider recorded {reason}")
    return values


def reproduce(run: RunReader, segment: int, repo: Path, worktree: Path) -> Reproduction:
    """Add ``worktree`` to ``repo`` at the commit ``segment`` ran, with its patch applied.

    Parameters
    ----------
    run : RunReader
        The run, refreshed.
    segment : int
        An index into its segments; negative counts from the latest.
    repo : Path
        The top of a work tree of the repository the run ran in.
    worktree : Path
        Where the worktree goes; must not exist.

    Returns
    -------
    Reproduction
        The worktree and how to run the segment again.

    Raises
    ------
    LookupError
        When the segment recorded no commit, or ``repo`` lacks the commit.
    FileExistsError
        When ``worktree`` exists.
    RuntimeError
        When git fails, such as a patch that does not apply; the worktree is left for a look.
    """  # noqa: DOC503
    git = recorded(run, segment, GIT_PROVIDER)
    process = recorded(run, segment, PROCESS_PROVIDER)
    sha = git["sha"]
    if not sha:
        raise LookupError(f"{run.id} ran before the first commit of its repository")
    if worktree.exists():
        raise FileExistsError(f"{worktree} exists")
    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}", cwd=repo)
    except RuntimeError:
        raise LookupError(f"commit {sha} is not in {repo}: fetch it first") from None

    _git("worktree", "add", "--detach", str(worktree), sha, cwd=repo)
    number = run.segments[segment]["segment"]
    patch = run.layout.provenance_dir(number, GIT_PROVIDER) / SOURCE_PATCH
    patched = patch.is_file() and patch.stat().st_size > 0
    if patched:
        _git("apply", "--binary", str(patch.absolute()), cwd=worktree)

    cwd = Path(process["cwd"])
    if cwd.is_relative_to(repo):
        cwd = worktree / cwd.relative_to(repo)
    return Reproduction(
        worktree=worktree,
        sha=sha,
        patched=patched,
        skipped=git.get("skipped", []),
        cwd=cwd,
        argv=process["argv"],
        config=run.layout.config(number).absolute(),
    )


def default_worktree(repo: Path, run_id: str) -> Path:
    """A worktree next to ``repo``, named after it and the run.

    Parameters
    ----------
    repo : Path
        The top of a work tree.
    run_id : str
        The run reproduced.

    Returns
    -------
    Path
        ``<repo>-<last 8 characters of the id>`` beside ``repo``.
    """
    return repo.parent / f"{repo.name}-{run_id[-8:]}"
