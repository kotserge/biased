"""Settings: the packaged ``defaults.toml``, shadowed key by key by one user file.

The user file is ``$BIASED_SETTINGS``, else ``$XDG_CONFIG_HOME/biased/settings.toml`` (with
``~/.config`` for an unset ``$XDG_CONFIG_HOME``). Each package reads its section into a frozen
dataclass with :func:`section`.
"""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_origin, get_type_hints

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

SETTINGS_ENV = "BIASED_SETTINGS"
DEFAULTS = "defaults.toml"

_tables: dict[str, Any] | None = None
_sections: dict[tuple[str, type], Any] = {}


def user_path(environ: Mapping[str, str]) -> Path:
    """The user settings file named by ``environ``; it need not exist.

    Parameters
    ----------
    environ : Mapping[str, str]
        Environment variables, usually ``os.environ``.

    Returns
    -------
    Path
        ``$BIASED_SETTINGS`` as given, else ``biased/settings.toml`` in the XDG config directory.
    """
    if SETTINGS_ENV in environ:
        return Path(environ[SETTINGS_ENV])
    base = environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "biased" / "settings.toml"


def shadow(
    defaults: Mapping[str, Any], override: Mapping[str, Any], where: str = ""
) -> dict[str, Any]:
    """``defaults`` with the values of ``override``, merged table by table.

    Only top-level sections must exist in ``defaults``; keys within them are checked when a
    section is built (:func:`build`), so tables read as maps take new keys.

    Parameters
    ----------
    defaults : Mapping[str, Any]
        The packaged tables.
    override : Mapping[str, Any]
        The user's tables.
    where : str
        The dotted prefix of the keys, for error messages.

    Returns
    -------
    dict[str, Any]
        A new mapping; neither input is changed.

    Raises
    ------
    KeyError
        When ``override`` sets a top-level section that ``defaults`` lacks.
    TypeError
        When ``override`` replaces a table with a value or a value with a table.
    """
    merged = dict(defaults)
    for key, value in override.items():
        name = f"{where}{key}"
        if key not in defaults:
            if not where:
                raise KeyError(f"unknown setting: {name}")
            merged[key] = value
            continue
        default = defaults[key]
        if isinstance(default, dict) != isinstance(value, dict):
            raise TypeError(f"setting {name}: a table and a value do not shadow each other")
        merged[key] = shadow(default, value, f"{name}.") if isinstance(value, dict) else value
    return merged


def tables() -> dict[str, Any]:
    """The merged settings tables, read once per process (see :func:`reload`).

    Returns
    -------
    dict[str, Any]
        Top-level table name to its keys; shared, so callers must not change it.
    """
    global _tables
    if _tables is None:
        defaults = tomllib.loads(resources.files("biased").joinpath(DEFAULTS).read_text())
        path = user_path(os.environ)
        _tables = defaults
        if path.is_file():
            with path.open("rb") as file:
                _tables = shadow(defaults, tomllib.load(file))
    return _tables


def reload() -> None:
    """Forget what was read, so the next :func:`section` reads the files again."""
    global _tables
    _tables = None
    _sections.clear()


def section[T: DataclassInstance](name: str, cls: type[T]) -> T:
    """The settings table ``name`` as ``cls``, built once per process.

    Fails as :func:`build` does when the table and the fields of ``cls`` differ, or a value does
    not have the type of its field; a missing table is a ``KeyError``.

    Parameters
    ----------
    name : str
        A top-level table of ``defaults.toml``.
    cls : type[T]
        A dataclass whose fields are the keys of the table.

    Returns
    -------
    T
        Cached per ``name`` and ``cls`` until :func:`reload`.
    """
    if (name, cls) not in _sections:
        _sections[name, cls] = build(cls, tables()[name], name)
    return _sections[name, cls]


def build[T: DataclassInstance](cls: type[T], table: Mapping[str, Any], where: str) -> T:
    """``cls`` from ``table``; nested dataclass fields from nested tables, lists into tuples.

    Only the outer type of a value is checked (``list``, not its items); a value of the wrong
    type is a ``TypeError``.

    Parameters
    ----------
    cls : type[T]
        A dataclass whose fields must be exactly the keys of ``table``.
    table : Mapping[str, Any]
        One settings table.
    where : str
        The dotted name of ``table``, for error messages.

    Returns
    -------
    T
        A new instance.

    Raises
    ------
    KeyError
        When ``table`` has keys that ``cls`` lacks, or lacks fields of ``cls``.
    """
    hints = get_type_hints(cls)
    names = [field.name for field in fields(cls)]
    if unknown := set(table) - set(names):
        raise KeyError(f"unknown settings in {where}: {sorted(unknown)}")
    if missing := set(names) - set(table):
        raise KeyError(f"missing settings in {where}: {sorted(missing)}")
    return cls(**{name: _value(hints[name], table[name], f"{where}.{name}") for name in names})


def _value(hint: Any, value: Any, where: str) -> Any:
    if isinstance(hint, type) and is_dataclass(hint):
        return build(hint, value, where)
    origin = get_origin(hint) or hint
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    # TOML writes 2 for 2.0
    if origin is float and type(value) is int:
        return float(value)
    if not isinstance(value, origin):
        raise TypeError(f"setting {where}: {value!r} is not {hint}")
    return value
