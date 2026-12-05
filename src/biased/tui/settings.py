"""The ``[tui]`` settings."""

from dataclasses import dataclass

from biased.core.settings import section


@dataclass(frozen=True)
class Columns:
    """Characters per run list column."""

    mark: int
    id: int
    kind: int
    state: int
    age: int


@dataclass(frozen=True)
class RunList:
    """The run list."""

    width: int
    min_main_width: int
    selected: str
    unselected: str
    columns: Columns


@dataclass(frozen=True)
class Logs:
    """The logs view."""

    tail_bytes: int
    max_lines: int


@dataclass(frozen=True)
class Overview:
    """The overview."""

    max_key_width: int


@dataclass(frozen=True)
class TuiSettings:
    """The ``[tui]`` settings; see ``defaults.toml``."""

    poll_interval: float
    rebuild_every: int
    themes: tuple[str, ...]
    light_backgrounds: tuple[str, ...]
    palette: tuple[str, ...]
    max_points: int
    smoothing: tuple[float, ...]
    group_ignore: tuple[str, ...]
    max_grid: int
    separator: str
    views: tuple[str, ...]
    keymap: dict[str, str]
    runs: RunList
    state_styles: dict[str, str]
    grids: dict[str, list[int]]
    logs: Logs
    overview: Overview


def tui() -> TuiSettings:
    """The ``[tui]`` settings.

    Returns
    -------
    TuiSettings
        Read once per process.
    """
    return section("tui", TuiSettings)
