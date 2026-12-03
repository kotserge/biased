"""Settings: defaults shadowed by the user file, and a run written under other layout names."""

from dataclasses import dataclass
from pathlib import Path

import pytest

import biased
from biased.core import settings
from biased.core.layout import layout


@dataclass(frozen=True)
class Inner:
    """A nested test section."""

    size: tuple[int, ...]


@dataclass(frozen=True)
class Outer:
    """A test section."""

    rate: float
    inner: Inner


def test_shadow_replaces_values_and_rejects_unknown_sections() -> None:
    defaults = {"a": {"x": 1, "y": 2, "map": {"k": 1}}}
    assert settings.shadow(defaults, {"a": {"y": 3, "map": {"new": 2}}}) == {
        "a": {"x": 1, "y": 3, "map": {"k": 1, "new": 2}},
    }
    with pytest.raises(KeyError, match="unknown setting: b"):
        settings.shadow(defaults, {"b": {}})
    with pytest.raises(TypeError, match="setting a"):
        settings.shadow(defaults, {"a": 1})


def test_unknown_keys_fail_when_the_section_is_built(test_settings: Path) -> None:
    with test_settings.open("a") as file:
        file.write('[layout]\nmetrix = "m.jsonl"\n')
    settings.reload()
    with pytest.raises(KeyError, match="unknown settings in layout"):
        layout()


def test_build_converts_and_checks_types() -> None:
    built = settings.build(Outer, {"rate": 2, "inner": {"size": [3, 3]}}, "t")
    assert built == Outer(2.0, Inner((3, 3)))
    with pytest.raises(TypeError, match=r"t\.rate"):
        settings.build(Outer, {"rate": "fast", "inner": {"size": []}}, "t")
    with pytest.raises(KeyError, match="missing settings in t"):
        settings.build(Outer, {"rate": 1.0}, "t")


def test_user_path_follows_the_environment(tmp_path: Path) -> None:
    assert settings.user_path({"BIASED_SETTINGS": "/x.toml"}) == Path("/x.toml")
    assert settings.user_path({"XDG_CONFIG_HOME": "/c"}) == Path("/c/biased/settings.toml")


def test_a_run_under_renamed_files_reads_back(tmp_path: Path, test_settings: Path) -> None:
    with test_settings.open("a") as file:
        file.write('[layout]\nmetrics = "scalars.jsonl"\nlog_name = "{rank}-{host}.txt"\n')
    settings.reload()

    with biased.Run(tmp_path) as run:
        run.log({"loss": 1.0}, step=1)
        print("hello")
    assert (run.dir / "scalars.jsonl").is_file()
    stored = biased.load(run.id, tmp_path)
    assert list(stored.metrics()["loss"]) == [1.0]
    assert [path.name for path in stored.logs()] == [f"0-{run.host}.txt"]
