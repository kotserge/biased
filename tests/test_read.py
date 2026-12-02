"""The readers against a run of another format version."""

import json
from pathlib import Path

import pytest

import biased
from biased.read.live import Index


def test_other_format_versions_are_refused_or_skipped(tmp_path: Path) -> None:
    with biased.Run(tmp_path) as run:
        run.log({"loss": 1.0}, step=1)
    meta = json.loads(run.layout.run.read_text())
    run.layout.run.write_text(json.dumps(meta | {"format": meta["format"] + 1}))

    with pytest.raises(ValueError, match="this reader reads"):
        biased.load(run.id, tmp_path)
    index = Index(tmp_path)
    index.refresh()
    assert index.entries == {}
    assert index.incompatible == {run.id}
