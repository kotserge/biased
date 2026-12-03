"""Provenance providers: the built-ins, their lookup by name, and collecting a segment's records.

Built-ins: ``process`` (argv, host, Python, scheduler job id, visible devices), ``git`` (sha,
branch and ``source.patch`` of uncommitted changes), ``packages`` (installed distributions) and
``lock_files`` (copies of the nearest lock files).
"""

import importlib.metadata
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

from biased.collect.api import Provenance, ProvenanceProvider
from biased.collect.settings import collect
from biased.core import plugins

logger = logging.getLogger(__name__)

# The patch file the git provider writes, relative to its segment directory
SOURCE_PATCH = "source.patch"


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess[bytes]:
    # Bytes: neither file names nor the contents in a diff need be UTF-8
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)


def _git_line(*args: str, cwd: Path) -> str:
    """The output of a git command that prints one line.

    Parameters
    ----------
    *args : str
        The command and its arguments, such as ``rev-parse HEAD``.
    cwd : Path
        Where git runs.

    Returns
    -------
    str
        Stripped; empty when the command fails.
    """
    result = _git(*args, cwd=cwd)
    return os.fsdecode(result.stdout.strip()) if result.returncode == 0 else ""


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
    top = _git_line("rev-parse", "--show-toplevel", cwd=cwd)
    return Path(top) if top else None


def source_patch(root: Path, max_untracked_bytes: int) -> tuple[bytes, list[str]]:
    """A ``git apply``-able patch of every uncommitted change against ``HEAD``.

    Includes untracked files that ``.gitignore`` does not exclude, up to ``max_untracked_bytes``
    each; writes nothing into the repository.

    Parameters
    ----------
    root : Path
        The top of a git work tree.
    max_untracked_bytes : int
        The size above which an untracked file is left out.

    Returns
    -------
    bytes
        The patch; empty for a clean work tree.
    list[str]
        The untracked files left out, relative to ``root``.
    """
    patch = _git("diff", "HEAD", "--binary", cwd=root).stdout
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z", cwd=root).stdout
    skipped = []
    for name in map(os.fsdecode, filter(None, untracked.split(b"\0"))):
        if (root / name).lstat().st_size > max_untracked_bytes:
            skipped.append(name)
            continue
        # --no-index exits 1 whenever the files differ, which they always do here
        patch += _git("diff", "--binary", "--no-index", "/dev/null", name, cwd=root).stdout
    return patch, skipped


def lock_files(cwd: Path, stop: Path | None, names: Iterable[str]) -> list[Path]:
    """The nearest file of each of ``names``, from ``cwd`` up to ``stop``.

    Without ``stop`` (outside git) only ``cwd`` is searched.

    Parameters
    ----------
    cwd : Path
        Where the search starts.
    stop : Path | None
        The last directory searched, usually the git root; it must be ``cwd`` or one of its
        parents, else every parent is searched.
    names : Iterable[str]
        The lock file names, such as ``uv.lock``.

    Returns
    -------
    list[Path]
        At most one file per name, the one closest to ``cwd``.
    """
    wanted = list(names)
    found: dict[str, Path] = {}
    directories = [cwd, *cwd.parents] if stop is not None else [cwd]
    for directory in directories:
        for name in wanted:
            path = directory / name
            if name not in found and path.is_file():
                found[name] = path
        if stop is not None and directory == stop:
            break
    return list(found.values())


class ProcessProvider:
    """``argv``, ``host``, ``pid``, ``cwd``, ``python``, ``job_id`` and ``devices``.

    ``job_id`` is empty without a scheduler; ``devices`` holds only the variables set
    (``[collect.process]``).
    """

    def collect(self, cwd: Path) -> Provenance:
        """The current process.

        Parameters
        ----------
        cwd : Path
            The working directory of the process.

        Returns
        -------
        Provenance
            Values only.
        """
        settings = collect().process
        job_id = next((os.environ[n] for n in settings.job_id_variables if n in os.environ), "")
        devices = {n: os.environ[n] for n in settings.device_variables if n in os.environ}
        return Provenance(
            {
                "argv": sys.argv,
                "host": platform.node(),
                "pid": os.getpid(),
                "cwd": str(cwd),
                "python": sys.version.split()[0],
                "job_id": job_id,
                "devices": devices,
            }
        )


class GitProvider:
    """``sha`` and ``branch`` of the work tree, and ``source.patch`` of its uncommitted changes.

    ``skipped`` lists the untracked files too large for the patch (``[collect.git]``). Outside a
    work tree (or without git) it records nothing; ``branch`` is empty when detached and ``sha``
    in a repository without commits.
    """

    def collect(self, cwd: Path) -> Provenance:
        """The state of the work tree holding ``cwd``.

        Parameters
        ----------
        cwd : Path
            The working directory of the process.

        Returns
        -------
        Provenance
            Empty outside a work tree.
        """
        root = git_root(cwd)
        if root is None:
            return Provenance({})
        sha = _git_line("rev-parse", "HEAD", cwd=root)
        branch = _git_line("branch", "--show-current", cwd=root)
        patch, skipped = source_patch(root, collect().git.max_untracked_bytes)
        return Provenance({"sha": sha, "branch": branch, "skipped": skipped}, {SOURCE_PATCH: patch})


class PackagesProvider:
    """Name and version of every installed distribution, sorted by name, case ignored."""

    def collect(self, cwd: Path) -> Provenance:
        """The installed distributions.

        Parameters
        ----------
        cwd : Path
            Unused.

        Returns
        -------
        Provenance
            Distribution name to version.
        """
        dists = importlib.metadata.distributions()
        versions = {dist.metadata["Name"]: dist.version for dist in dists}
        return Provenance(dict(sorted(versions.items(), key=lambda item: item[0].lower())))


class LockFilesProvider:
    """Copies of the nearest lock files (``[collect.lock_files]``), up to the git root."""

    def collect(self, cwd: Path) -> Provenance:
        """The lock files found from ``cwd`` up.

        Parameters
        ----------
        cwd : Path
            Where the search starts.

        Returns
        -------
        Provenance
            ``files`` lists the names found; the files hold their contents.
        """
        found = lock_files(cwd, git_root(cwd), collect().lock_files.names)
        return Provenance(
            {"files": [path.name for path in found]},
            {path.name: path.read_bytes() for path in found},
        )


PROVIDERS: dict[str, type[ProvenanceProvider]] = {
    "process": ProcessProvider,
    "git": GitProvider,
    "packages": PackagesProvider,
    "lock_files": LockFilesProvider,
}


def providers(names: Iterable[str] | None = None) -> dict[str, ProvenanceProvider]:
    """The providers called ``names``, constructed, in that order.

    Parameters
    ----------
    names : Iterable[str] | None
        Built-in or installed provider names; ``None`` takes ``[collect]`` ``provenance``.

    Returns
    -------
    dict[str, ProvenanceProvider]
        Name to provider.
    """
    chosen = collect().provenance if names is None else names
    return {name: cls() for name, cls in plugins.resolve("provenance", chosen, PROVIDERS).items()}


def _check(record: Provenance) -> None:
    """Fail unless ``record`` can be written as given.

    Parameters
    ----------
    record : Provenance
        What a provider returned.

    Raises
    ------
    ValueError
        When its values are not JSON-safe or a file path leaves the provider's directory.
    TypeError
        When its values hold a type JSON lacks.
    """  # noqa: DOC503
    json.dumps(record.values, allow_nan=False)
    for relative in record.files:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"file {relative!r} is outside the provider's directory")


def gather(sources: Mapping[str, ProvenanceProvider], cwd: Path) -> dict[str, Provenance]:
    """What each of ``sources`` records; a failing provider records its error instead.

    A provider fails when it raises, returns values that are not JSON-safe, or names a file
    outside its directory; its record is then ``{"error": "<type>: <message>"}``.

    Parameters
    ----------
    sources : Mapping[str, ProvenanceProvider]
        Name to provider.
    cwd : Path
        The working directory of the process.

    Returns
    -------
    dict[str, Provenance]
        Name to record, in the order of ``sources``.
    """
    records = {}
    for name, provider in sources.items():
        try:
            record = provider.collect(cwd)
            _check(record)
        # Any failure of a provider, built in or installed, is recorded, not raised
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            logger.warning("provenance %s failed: %s", name, message)
            record = Provenance({"error": message})
        records[name] = record
    return records
