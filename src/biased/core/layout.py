"""The run directory layout: ``<root>/<id>/`` and the names of its files."""

import os
import re
from pathlib import Path

# Bumped on any incompatible layout change
FORMAT = 1

RUN_JSON = "run.json"
STATUS_JSON = "status.json"
SUMMARY_JSON = "summary.json"
METRICS_JSONL = "metrics.jsonl"
FILES_JSONL = "files.jsonl"
FILES_DIR = "files"
STAGING_DIR = "files/.staging"
SYSTEM_DIR = "system"
LOGS_DIR = "logs"
SEGMENTS_DIR = "segments"
SEGMENT_JSON = "segment.json"
CONFIG_YAML = "config.yaml"
SOURCE_PATCH = "source.patch"
LOCK_DIR = "lock"

DEFAULT_ROOT_ENV = "BIASED_ROOT"
DEFAULT_ROOT = "runs"
RUN_ID_ENV = "BIASED_RUN_ID"

# The first line every process writes to its log; `started` is ISO 8601 UTC
LOG_MARKER = "--- biased start {started} pid {pid} ---\n"
LOG_MARKER_PATTERN = re.compile(r"^--- biased start (?P<started>\S+) pid (?P<pid>\d+) ---$")
LOG_NAME_PATTERN = re.compile(r"^(?P<host>.+)\.rank(?P<rank>\d+)\.log$")


def root_dir(root: str | os.PathLike[str] | None = None) -> Path:
    """``root``, else ``$BIASED_ROOT``, else ``./runs``."""
    if root is not None:
        return Path(root)
    return Path(os.environ.get(DEFAULT_ROOT_ENV, DEFAULT_ROOT))


def log_name(host: str, rank: int) -> str:
    """The file name of rank ``rank``'s log on ``host``."""
    return f"{host}.rank{rank}.log"
