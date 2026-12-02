"""What a segment records about where it ran: process, git state, lock files, packages."""

import importlib.metadata
import logging
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from biased.core.schema import Git, Process
from biased.core.settings import section

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProvenanceSettings:
    """The ``[provenance]`` settings; see ``defaults.toml``."""

    job_id_variables: tuple[str, ...]
    device_variables: tuple[str, ...]
    lock_files: tuple[str, ...]


def _settings() -> ProvenanceSettings:
    return section("provenance", ProvenanceSettings)


def process() -> Process:
    """The current process: argv, host, pid, cwd, Python, scheduler job id and visible devices.

    Returns
    -------
    Process
        ``job_id`` is empty without a scheduler; ``devices`` holds only the variables set.
    """
    settings = _settings()
    job_id = next((os.environ[n] for n in settings.job_id_variables if n in os.environ), "")
    return {
        "argv": sys.argv,
        "host": platform.node(),
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "python": sys.version.split()[0],
        "job_id": job_id,
        "devices": {n: os.environ[n] for n in settings.device_variables if n in os.environ},
    }


def packages() -> dict[str, str]:
    """Name and version of every installed distribution, sorted by name.

    Returns
    -------
    dict[str, str]
        Distribution name to version, sorted case-insensitively.
    """
    versions = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)


def git_root(cwd: Path) -> Path | None:
    """The top of the git work tree holding ``cwd``, or ``None`` outside one (or without git).

    Parameters
    ----------
    cwd : Path
        Any directory.

    Returns
    -------
    Path | None
        As git reports it, absolute.
    """
    if shutil.which("git") is None:
        return None
    result = _git("rev-parse", "--show-toplevel", cwd=cwd)
    return Path(result.stdout.strip()) if result.returncode == 0 else None


def git_state(root: Path) -> Git:
    """``sha`` and ``branch`` of the work tree at ``root``; ``branch`` is empty when detached.

    Parameters
    ----------
    root : Path
        The top of a git work tree.

    Returns
    -------
    Git
        ``sha`` is empty in a repository without commits.
    """
    sha = _git("rev-parse", "HEAD", cwd=root).stdout.strip()
    branch = _git("branch", "--show-current", cwd=root).stdout.strip()
    return {"sha": sha, "branch": branch}


def source_patch(root: Path) -> str:
    """A ``git apply``-able patch of every uncommitted change against ``HEAD``.

    Includes untracked files that ``.gitignore`` does not exclude; writes nothing into the
    repository.

    Parameters
    ----------
    root : Path
        The top of a git work tree.

    Returns
    -------
    str
        Empty for a clean work tree.
    """
    patch = _git("diff", "HEAD", "--binary", cwd=root).stdout
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z", cwd=root).stdout
    for name in filter(None, untracked.split("\0")):
        # --no-index exits 1 whenever the files differ, which they always do here
        patch += _git("diff", "--binary", "--no-index", "/dev/null", name, cwd=root).stdout
    return patch


def lock_files(cwd: Path, stop: Path | None) -> list[Path]:
    """The nearest file of each ``[provenance]`` ``lock_files`` name, from ``cwd`` up to ``stop``.

    Without ``stop`` (outside git) only ``cwd`` is searched.

    Parameters
    ----------
    cwd : Path
        Where the search starts.
    stop : Path | None
        The last directory searched, usually the git root; it must be ``cwd`` or one of its
        parents, else every parent is searched.

    Returns
    -------
    list[Path]
        At most one file per name, the one closest to ``cwd``.
    """
    found: dict[str, Path] = {}
    directories = [cwd, *cwd.parents] if stop is not None else [cwd]
    for directory in directories:
        for name in _settings().lock_files:
            path = directory / name
            if name not in found and path.is_file():
                found[name] = path
        if stop is not None and directory == stop:
            break
    return list(found.values())
