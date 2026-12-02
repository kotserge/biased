"""The run directory layout: ``<root>/<id>/`` and the paths of its files, named by ``[layout]``."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from biased.core.settings import section


@dataclass(frozen=True)
class Layout:
    """The ``[layout]`` settings; see ``defaults.toml``."""

    version: int
    root: str
    root_env: str
    run_id_env: str
    run: str
    status: str
    summary: str
    metrics: str
    files: str
    files_dir: str
    staging_dir: str
    system_dir: str
    logs_dir: str
    segments_dir: str
    segment: str
    config: str
    source_patch: str
    lock_dir: str
    log_name: str
    system_name: str
    log_marker: str

    def marker(self, started: str, pid: int) -> str:
        """The first line a process writes to its log, newline included."""
        return self.log_marker.format(started=started, pid=pid) + "\n"

    def parse_marker(self, line: str) -> re.Match[str] | None:
        """``line`` (without its newline) as a log marker with ``started`` and ``pid``."""
        return _pattern(self.log_marker, {"started": r"\S+", "pid": r"\d+"}).match(line)


def layout() -> Layout:
    """The ``[layout]`` settings."""
    return section("layout", Layout)


def _pattern(template: str, groups: Mapping[str, str]) -> re.Pattern[str]:
    """``template`` as a full-match regex, each ``{name}`` a group matching ``groups[name]``."""
    regex = re.escape(template)
    for name, group in groups.items():
        regex = regex.replace(re.escape(f"{{{name}}}"), f"(?P<{name}>{group})")
    return re.compile(f"^{regex}$")


def root_dir(root: str | os.PathLike[str] | None = None) -> Path:
    """``root``, else the ``root_env`` variable, else the ``root`` directory of ``[layout]``."""
    if root is not None:
        return Path(root)
    names = layout()
    return Path(os.environ.get(names.root_env, names.root))


@dataclass(frozen=True)
class RunLayout:
    """The paths of the run directory ``dir``.

    Parameters
    ----------
    dir : Path
        The run directory; it need not exist.
    names : Layout
        The file names; by default the ``[layout]`` settings.
    """

    dir: Path
    names: Layout = field(default_factory=layout)

    @property
    def run(self) -> Path:
        """``run.json``: identity, written once."""
        return self.dir / self.names.run

    @property
    def status(self) -> Path:
        """``status.json``: state and heartbeat."""
        return self.dir / self.names.status

    @property
    def summary(self) -> Path:
        """``summary.json``: last and best value per metric."""
        return self.dir / self.names.summary

    @property
    def metrics(self) -> Path:
        """``metrics.jsonl``: the metric stream."""
        return self.dir / self.names.metrics

    @property
    def files(self) -> Path:
        """``files.jsonl``: the stored-file stream."""
        return self.dir / self.names.files

    @property
    def logs(self) -> Path:
        """The directory of console logs."""
        return self.dir / self.names.logs_dir

    @property
    def system(self) -> Path:
        """The directory of system sample streams."""
        return self.dir / self.names.system_dir

    @property
    def staging(self) -> Path:
        """The directory files are written to before they are stored."""
        return self.dir / self.names.staging_dir

    def segment_dir(self, segment: int) -> Path:
        """The directory of ``segment``."""
        return self.dir / self.names.segments_dir / str(segment)

    def segment(self, segment: int) -> Path:
        """``segment.json`` of ``segment``."""
        return self.segment_dir(segment) / self.names.segment

    def config(self, segment: int) -> Path:
        """``config.yaml`` of ``segment``."""
        return self.segment_dir(segment) / self.names.config

    def source_patch(self, segment: int) -> Path:
        """``source.patch`` of ``segment``."""
        return self.segment_dir(segment) / self.names.source_patch

    def lock_dir(self, segment: int) -> Path:
        """The lock-file copies of ``segment``."""
        return self.segment_dir(segment) / self.names.lock_dir

    def stored(self, kind: str, segment: int, step: int, name: str) -> Path:
        """The path, relative to :attr:`dir`, of a file stored under ``kind`` at ``step``."""
        return Path(self.names.files_dir, kind, str(segment), str(step), name)

    def log(self, host: str, rank: int) -> Path:
        """The console log of ``rank`` on ``host``."""
        return self.logs / self.names.log_name.format(host=host, rank=rank)

    def system_stream(self, host: str) -> Path:
        """The system samples of ``host``."""
        return self.system / self.names.system_name.format(host=host)

    def log_files(self) -> list[Path]:
        """The console logs present, by rank, then host."""
        pattern = _pattern(self.names.log_name, {"host": ".+", "rank": r"\d+"})
        found = []
        for path in self.logs.glob("*"):
            match = pattern.match(path.name)
            if match is not None:
                found.append((int(match["rank"]), match["host"], path))
        return [path for _, _, path in sorted(found)]

    def system_streams(self) -> dict[str, Path]:
        """The system sample streams present, by host."""
        pattern = _pattern(self.names.system_name, {"host": ".+"})
        found = {}
        for path in sorted(self.system.glob("*")):
            match = pattern.match(path.name)
            if match is not None:
                found[match["host"]] = path
        return found
