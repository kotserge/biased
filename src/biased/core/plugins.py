"""Implementations looked up by name: the built-ins, then what installed packages register.

A package registers an implementation under an entry point of group ``biased.<kind>``, for
example in its ``pyproject.toml``::

    [project.entry-points."biased.provenance"]
    conda = "mypackage.provenance:Conda"

The entry point names the implementation itself, as the kind's built-ins are given: a class for
``provenance``, ``probes``, ``consoles`` and ``views``, a ``register`` function for ``commands``.
Settings name which implementations run, by these names.
"""

from collections.abc import Iterable, Mapping
from importlib.metadata import EntryPoint, entry_points
from typing import Any

GROUP_PREFIX = "biased."


def _installed(kind: str, builtins: Mapping[str, object]) -> dict[str, EntryPoint]:
    """The entry points of ``kind`` by name, not loaded yet.

    Parameters
    ----------
    kind : str
        The entry point group without its ``biased.`` prefix.
    builtins : Mapping[str, object]
        The built-in implementations, whose names entry points may not reuse.

    Returns
    -------
    dict[str, EntryPoint]
        In the order Python lists them.

    Raises
    ------
    ValueError
        When an entry point reuses a name already taken.
    """
    points: dict[str, EntryPoint] = {}
    for point in entry_points(group=GROUP_PREFIX + kind):
        if point.name in builtins or point.name in points:
            raise ValueError(f"{kind} {point.name!r} is registered twice ({point.value})")
        points[point.name] = point
    return points


def available[T](kind: str, builtins: Mapping[str, T]) -> dict[str, T]:
    """Every implementation of ``kind`` by name: ``builtins``, then the installed ones.

    Parameters
    ----------
    kind : str
        The entry point group without its ``biased.`` prefix, such as ``commands``.
    builtins : Mapping[str, T]
        The implementations this package ships, by name.

    Returns
    -------
    dict[str, T]
        Built-ins first, then installed implementations in the order Python lists them.
    """
    loaded: dict[str, Any] = {
        name: point.load() for name, point in _installed(kind, builtins).items()
    }
    return {**builtins, **loaded}


def resolve[T](kind: str, names: Iterable[str], builtins: Mapping[str, T]) -> dict[str, T]:
    """The implementations of ``kind`` called ``names``, in that order; only those are imported.

    Parameters
    ----------
    kind : str
        The entry point group without its ``biased.`` prefix.
    names : Iterable[str]
        The implementations wanted, usually from settings.
    builtins : Mapping[str, T]
        The implementations this package ships, by name.

    Returns
    -------
    dict[str, T]
        Name to implementation, in the order of ``names``.

    Raises
    ------
    LookupError
        When a name is neither built in nor installed.
    """
    points = _installed(kind, builtins)
    resolved: dict[str, Any] = {}
    for name in names:
        if name in builtins:
            resolved[name] = builtins[name]
        elif name in points:
            resolved[name] = points[name].load()
        else:
            known = ", ".join([*builtins, *points])
            raise LookupError(f"unsupported {kind}: {name!r} (available: {known})")
    return resolved
