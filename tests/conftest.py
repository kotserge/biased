"""Every test, and the toy runs it starts, reads the settings of :data:`TEST_SETTINGS`."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from biased.core import settings

# Short intervals keep the subprocess tests fast; heartbeats go stale after 1.2 s
TEST_SETTINGS = """
[store]
heartbeat_interval = 0.2

[sdk]
flush_interval = 0.1

[collect]
system_interval = 0.5
"""


@pytest.fixture(autouse=True)
def test_settings(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """The user settings file of the test; append to it, then call ``settings.reload()``."""
    path = tmp_path_factory.mktemp("settings") / "settings.toml"
    path.write_text(TEST_SETTINGS)
    monkeypatch.setenv(settings.SETTINGS_ENV, str(path))
    settings.reload()
    yield path
    settings.reload()
