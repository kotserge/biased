"""The read API: a table of runs and one run's config, summary, visible metrics and files."""

import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from biased.core.io import read_json, read_jsonl, read_segments
from biased.core.layout import (
    CONFIG_YAML,
    FILES_JSONL,
    FORMAT,
    LOCK_DIR,
    LOG_NAME_PATTERN,
    LOGS_DIR,
    METRICS_JSONL,
    RUN_JSON,
    SEGMENTS_DIR,
    STATUS_JSON,
    SUMMARY_JSON,
    SYSTEM_DIR,
    root_dir,
)
from biased.core.rules import State, resolve_state, visible


def run_dirs(root: str | os.PathLike[str] | None = None) -> Iterator[Path]:
    """Every run directory under ``root`` (see :func:`~biased.core.layout.root_dir`).

    Oldest first.
    """
    directory = root_dir(root)
    if not directory.is_dir():
        return
    for path in sorted(directory.iterdir()):
        if (path / RUN_JSON).is_file():
            yield path


def flatten(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested mappings as one level with dotted keys; lists stay values."""
    flat: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat |= flatten(value, f"{name}.")
        else:
            flat[name] = value
    return flat


@dataclass
class StoredRun:
    """One run directory as a reader sees it now.

    Parameters
    ----------
    dir : Path
        The run directory; must hold ``run.json``.
    """

    dir: Path
    meta: dict[str, Any] = field(init=False)
    status: dict[str, Any] = field(init=False)
    segments: list[dict[str, Any]] = field(init=False)

    def __post_init__(self) -> None:
        meta = read_json(self.dir / RUN_JSON)
        if meta is None:
            raise FileNotFoundError(self.dir / RUN_JSON)
        if meta["format"] != FORMAT:
            raise ValueError(f"{self.dir}: format {meta['format']}, this reader reads {FORMAT}")
        self.meta = meta
        self.status = read_json(self.dir / STATUS_JSON) or {}
        self.segments = read_segments(self.dir)

    @property
    def id(self) -> str:
        """The run id."""
        return self.meta["id"]

    @property
    def state(self) -> State:
        """The state, ``dead`` for a running run with a stale heartbeat."""
        return resolve_state(self.status) if self.status else State.RUNNING

    @property
    def resumed_from(self) -> list[int | None]:
        """Per segment, the step it resumed from (``None`` for segment 0)."""
        return [segment["resumed_from"] for segment in self.segments]

    def config(self, segment: int = -1) -> dict[str, Any]:
        """The config of ``segment``, by default the latest."""
        if not self.segments:
            return {}
        number = self.segments[segment]["segment"]
        path = self.dir / SEGMENTS_DIR / str(number) / CONFIG_YAML
        return yaml.safe_load(path.read_text()) or {}

    def summary(self) -> dict[str, dict[str, Any]]:
        """``summary.json``: last and best value per metric over visible records."""
        return read_json(self.dir / SUMMARY_JSON) or {}

    def metric_records(self) -> list[dict[str, Any]]:
        """The visible ``metrics.jsonl`` objects, in order."""
        return visible(read_jsonl(self.dir / METRICS_JSONL), self.resumed_from)

    def metrics(self) -> pd.DataFrame:
        """The visible metrics: columns ``segment``, ``step``, ``time`` and one per metric."""
        rows = [
            {"segment": r["segment"], "step": r["step"], "time": r["time"], **r["values"]}
            for r in self.metric_records()
        ]
        return pd.DataFrame(rows, columns=None if rows else ["segment", "step", "time"])

    def files(self, kind: str | None = None) -> list[dict[str, Any]]:
        """The visible ``files.jsonl`` objects, of ``kind`` when given."""
        records = visible(read_jsonl(self.dir / FILES_JSONL), self.resumed_from)
        return [record for record in records if kind is None or record["kind"] == kind]

    def latest_file(self, kind: str) -> dict[str, Any] | None:
        """The visible file of ``kind`` with the largest step, the later record on a tie."""
        records = self.files(kind)
        return max(reversed(records), key=lambda r: r["step"]) if records else None

    def system(self) -> dict[str, pd.DataFrame]:
        """Per host, its system samples: column ``time`` and one per quantity."""
        tables = {}
        for path in sorted((self.dir / SYSTEM_DIR).glob("*.jsonl")):
            rows = [{"time": r["time"], **r["values"]} for r in read_jsonl(path)]
            tables[path.stem] = pd.DataFrame(rows)
        return tables

    def logs(self) -> list[Path]:
        """The log files; see :func:`log_files`."""
        return log_files(self.dir)


def log_files(directory: Path) -> list[Path]:
    """The log files of the run directory ``directory``, by rank, then host."""
    found = []
    for path in (directory / LOGS_DIR).glob("*.log"):
        match = LOG_NAME_PATTERN.match(path.name)
        if match is not None:
            found.append((int(match["rank"]), match["host"], path))
    return [path for _, _, path in sorted(found)]


def load(id: str, root: str | os.PathLike[str] | None = None) -> StoredRun:
    """The run ``id`` under ``root``.

    Raises
    ------
    FileNotFoundError
        When the run does not exist.
    """
    return StoredRun(root_dir(root) / id)


def find(text: str, root: str | os.PathLike[str] | None = None) -> StoredRun:
    """The one run whose id contains ``text``.

    Raises
    ------
    LookupError
        When no run or more than one matches.
    """
    matches = [path for path in run_dirs(root) if text in path.name]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} runs match {text!r}")
    return StoredRun(matches[0])


def children(id: str, root: str | os.PathLike[str] | None = None) -> list[str]:
    """The ids of the runs that name ``id`` as a parent."""
    found = []
    for path in run_dirs(root):
        meta = read_json(path / RUN_JSON) or {}
        if any(parent["id"] == id for parent in meta.get("parents", [])):
            found.append(meta["id"])
    return found


def describe(run: StoredRun, children: list[str]) -> dict[str, Any]:
    """A YAML-safe overview of ``run`` with ``children`` (the ids of its child runs).

    Holds status, parents and children, the provenance of the latest segment, summary, files,
    config and the traceback of a failed run.
    """
    segment = run.segments[-1] if run.segments else {}
    process = segment.get("process", {})
    lock_dir = run.dir / SEGMENTS_DIR / str(len(run.segments) - 1) / LOCK_DIR
    return {
        "id": run.id,
        "kind": run.meta["kind"],
        "state": str(run.state),
        "created": run.meta["created"],
        "group": run.meta["group"],
        "tags": run.meta["tags"],
        "parents": run.meta["parents"],
        "children": children,
        "segments": len(run.segments),
        "status": {key: run.status.get(key) for key in ("segment", "host", "reason", "ended")},
        "provenance": {
            "git": segment.get("git"),
            "argv": process.get("argv"),
            "host": process.get("host"),
            "job_id": process.get("job_id"),
            "devices": process.get("devices"),
            "python": process.get("python"),
            "lock_files": sorted(p.name for p in lock_dir.glob("*")),
        },
        "summary": run.summary(),
        "files": [f"{r['kind']} step {r['step']}: {r['path']}" for r in run.files()],
        "config": run.config(),
        "traceback": run.status.get("traceback"),
    }


def runs(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """One row per run, oldest first.

    Columns ``id``, ``kind``, ``state``, ``created``, ``group``, ``tags``, ``parents``, then the
    latest config flattened as ``config.<key>`` and the summary as ``summary.<metric>.<field>``.
    """
    rows = []
    for path in run_dirs(root):
        run = StoredRun(path)
        meta = run.meta
        rows.append(
            {
                "id": run.id,
                "kind": meta["kind"],
                "state": str(run.state),
                "created": pd.Timestamp(meta["created"]),
                "group": meta["group"],
                "tags": meta["tags"],
                "parents": [parent["id"] for parent in meta["parents"]],
                **flatten(run.config(), "config."),
                **flatten(run.summary(), "summary."),
            }
        )
    return pd.DataFrame(rows)
