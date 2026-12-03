"""The collector seams: lookup by name, injected implementations, failures kept out of the run."""

import errno
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

import biased
from biased.collect import console, provenance
from biased.collect.api import Provenance
from biased.collect.system import Sampler
from biased.core import plugins, settings
from biased.core.layout import RunLayout
from biased.store.writer import make_run_dir

# __ Fakes _______


class Recorded:
    """A provider recording one value and one file."""

    def collect(self, cwd: Path) -> Provenance:
        """``cwd`` and a note."""
        return Provenance({"cwd": str(cwd)}, {"notes/a.txt": b"hello"})


class Raising:
    """A provider that fails."""

    def collect(self, cwd: Path) -> Provenance:
        """Always raises."""
        raise RuntimeError("no luck")


class NotJson:
    """A provider returning a value JSON cannot hold."""

    def collect(self, cwd: Path) -> Provenance:
        """A set."""
        return Provenance({"set": {1}})


class Escaping:
    """A provider naming a file outside its directory."""

    def collect(self, cwd: Path) -> Provenance:
        """A path with ``..``."""
        return Provenance({}, {"../run.json": b"{}"})


class Constant:
    """A probe sampling one fixed quantity."""

    def open(self) -> bool:
        """Always available."""
        return True

    def sample(self) -> Mapping[str, float]:
        """``value`` 1."""
        return {"value": 1.0}

    def close(self) -> None:
        """Nothing to release."""


class Absent(Constant):
    """A probe with nothing to sample on this host."""

    def open(self) -> bool:
        """Never available."""
        return False


class Broken(Constant):
    """A probe failing to sample."""

    def sample(self) -> Mapping[str, float]:
        """Always raises."""
        raise RuntimeError("sensor gone")


# __ Lookup _______


def test_resolve_takes_builtins_and_installed_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    point = EntryPoint("pkgs", "biased.collect.provenance:PackagesProvider", "biased.provenance")
    monkeypatch.setattr(plugins, "entry_points", lambda group: [point])
    found = plugins.resolve("provenance", ["pkgs", "git"], provenance.PROVIDERS)
    assert found == {"pkgs": provenance.PackagesProvider, "git": provenance.GitProvider}
    with pytest.raises(LookupError, match="unsupported provenance: 'svn'"):
        plugins.resolve("provenance", ["svn"], provenance.PROVIDERS)


def test_an_installed_name_may_not_shadow_a_builtin(monkeypatch: pytest.MonkeyPatch) -> None:
    point = EntryPoint("git", "biased.collect.provenance:PackagesProvider", "biased.provenance")
    monkeypatch.setattr(plugins, "entry_points", lambda group: [point])
    with pytest.raises(ValueError, match="registered twice"):
        plugins.resolve("provenance", ["process"], provenance.PROVIDERS)


def test_settings_choose_the_implementations(test_settings: Path) -> None:
    # The test settings end in the [collect] table
    with test_settings.open("a") as file:
        file.write('provenance = ["process"]\nconsole = "none"\n')
    settings.reload()
    assert list(provenance.providers()) == ["process"]
    assert isinstance(console.console(), console.NoConsole)


# __ Provenance _______


def test_a_failing_provider_records_its_error(tmp_path: Path) -> None:
    sources = {"ok": Recorded(), "raises": Raising(), "json": NotJson(), "out": Escaping()}
    records = provenance.gather(sources, tmp_path)
    assert records["ok"] == Recorded().collect(tmp_path)
    assert records["raises"].values == {"error": "RuntimeError: no luck"}
    assert records["json"].values["error"].startswith("TypeError")
    assert records["out"].values["error"].startswith("ValueError")


def test_a_run_writes_each_providers_values_and_files(tmp_path: Path) -> None:
    sources = {"mine": Recorded(), "raises": Raising()}
    with biased.Run(tmp_path, provenance=sources, probes={}, console=console.NoConsole()) as run:
        pass
    layout = RunLayout(run.dir)
    segment = json.loads(layout.segment(0).read_text())
    assert segment["provenance"] == {
        "mine": {"cwd": str(Path.cwd())},
        "raises": {"error": "RuntimeError: no luck"},
    }
    assert (layout.provenance_dir(0, "mine") / "notes" / "a.txt").read_bytes() == b"hello"
    assert biased.load(run.id, tmp_path).provenance(segment=0)["mine"]


def test_the_builtin_providers_outside_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "uv.lock").write_text("lock")
    monkeypatch.chdir(tmp_path)
    records = provenance.gather(provenance.providers(), tmp_path)
    assert list(records) == ["process", "git", "packages", "lock_files"]
    assert records["git"] == Provenance({})
    assert records["process"].values["cwd"] == str(tmp_path)
    assert "biased" in records["packages"].values
    assert records["lock_files"] == Provenance({"files": ["uv.lock"]}, {"uv.lock": b"lock"})


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def test_the_git_provider_in_a_work_tree(tmp_path: Path, test_settings: Path) -> None:
    with test_settings.open("a") as file:
        file.write("[collect.git]\nmax_untracked_bytes = 100\n")
    settings.reload()
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    assert provenance.GitProvider().collect(repo).values["sha"] == ""

    (repo / "train.py").write_text("print('train')\n")
    _git(repo, "add", "train.py")
    _git(repo, "commit", "-q", "-m", "init")
    # Untracked: Latin-1 text, a file over the limit, and a run root the store created
    (repo / "notes.txt").write_bytes(b"caf\xe9\n")
    (repo / "data.bin").write_bytes(bytes(101))
    make_run_dir(repo / "runs" / "a")
    (repo / "runs" / "a" / "metrics.jsonl").write_text("{}\n")

    record = provenance.GitProvider().collect(repo)
    assert re.fullmatch("[0-9a-f]{40}", record.values["sha"])
    assert record.values["skipped"] == ["data.bin"]
    patch = record.files[provenance.SOURCE_PATCH]
    assert b"caf\xe9" in patch
    assert b"data.bin" not in patch and b"runs/" not in patch


# __ System and console _______


def test_the_sampler_prefixes_quantities_and_skips_failing_probes(tmp_path: Path) -> None:
    path = tmp_path / "host.jsonl"
    sampler = Sampler(path, {"const": Constant(), "absent": Absent(), "broken": Broken()}, 60.0)
    sampler.start()
    sampler.stop()
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    assert [sample["values"] for sample in samples] == [{"const.value": 1.0}] * 2


def test_the_python_console_tees_sys_streams(tmp_path: Path) -> None:
    log = tmp_path / "rank0.log"
    capture = console.PythonConsole()
    stdout = sys.stdout
    capture.start(log, "marker\n")
    print("captured")
    capture.stop("trailer\n")
    assert sys.stdout is stdout
    assert log.read_text() == "marker\ncaptured\ntrailer\n"


# Starts the descriptor capture in a process whose console is a terminal
CAPTURED = """
import os, sys
from pathlib import Path
from biased.collect.console import DescriptorConsole
capture = DescriptorConsole()
capture.start(Path(sys.argv[1]), "marker\\n")
print("terminal", os.isatty(1), os.isatty(2), flush=True)
capture.stop(None)
"""


def test_the_descriptor_console_keeps_a_terminal_a_terminal(tmp_path: Path) -> None:
    log = tmp_path / "rank0.log"
    terminal, writer = os.openpty()
    process = subprocess.Popen(
        [sys.executable, "-c", CAPTURED, str(log)],
        stdin=subprocess.DEVNULL,
        stdout=writer,
        stderr=writer,
    )
    os.close(writer)
    shown = b""
    try:
        while chunk := os.read(terminal, 4096):
            shown += chunk
    except OSError as error:
        # The terminal reads EIO once the process closed it
        assert error.errno == errno.EIO
    assert process.wait() == 0
    os.close(terminal)
    assert shown == b"terminal True True\r\n"
    assert log.read_text() == "marker\nterminal True True\n"
