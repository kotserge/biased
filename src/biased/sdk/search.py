"""Searching names and runs: a regular expression per name, and queries on the fields of runs.

The explorer's filters and ``biased ls --where`` read a query with :func:`parse`.
"""

import json
import operator
import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

import yaml

from biased.core.io import read_json
from biased.core.layout import RunLayout
from biased.sdk.query import flatten
from biased.store.reader import Entry

# __ Names _______


def matcher(text: str) -> Callable[[str], bool]:
    """Whether a name holds a match of ``text``, read as a regular expression.

    Parameters
    ----------
    text : str
        A Python regular expression; text that does not compile (such as ``loss(`` while still
        typing) is searched literally. Empty matches every name.

    Returns
    -------
    Callable[[str], bool]
        True for a name with a match anywhere in it, case ignored.
    """
    try:
        pattern = re.compile(text, re.IGNORECASE)
    except re.error:
        pattern = re.compile(re.escape(text), re.IGNORECASE)
    return lambda name: pattern.search(name) is not None


# __ Run queries _______


class Op(StrEnum):
    """The operators of a query term."""

    EQ = "="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    MATCH = "~"


# The operators that compare two numbers or two texts
ORDERINGS: dict[Op, Callable[[Any, Any], bool]] = {
    Op.EQ: operator.eq,
    Op.LT: operator.lt,
    Op.LE: operator.le,
    Op.GT: operator.gt,
    Op.GE: operator.ge,
}
# A field name, an operator, a value; two-character operators are tried first
TERM = re.compile(r"(?P<key>[A-Za-z_][\w./-]*)(?P<op><=|>=|!=|=|<|>|~)(?P<value>.*)")


def _number(value: Any) -> float | None:
    """``value`` as a number: ints and floats (not bools), and text that parses as one.

    Parameters
    ----------
    value : Any
        A field value or the text of a term.

    Returns
    -------
    float | None
        ``None`` for anything else.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _text(value: Any) -> str:
    """``value`` as text: strings as they are, anything else as JSON (``true``, ``null``).

    Parameters
    ----------
    value : Any
        A plain field value.

    Returns
    -------
    str
        The text compared and searched.
    """
    return value if isinstance(value, str) else json.dumps(value)


@dataclass(frozen=True)
class Term:
    """``key``, ``op``, ``value``: a test of one field, such as ``config.lr<1e-3``."""

    key: str
    op: Op
    value: str

    def holds(self, value: Any) -> bool:
        """Whether the field's ``value`` passes.

        A list (such as ``tags``) passes ``=``, ``~`` and the orderings when any item does,
        and ``!=`` when no item equals. Two numbers compare as numbers; anything else compares
        as text, case ignored. ``~`` searches :func:`matcher`'s regular expression.

        Parameters
        ----------
        value : Any
            A plain field value.

        Returns
        -------
        bool
            The outcome.
        """
        if self.op is Op.NE:
            return not Term(self.key, Op.EQ, self.value).holds(value)
        if isinstance(value, list):
            return any(self.holds(item) for item in cast(list[Any], value))
        if self.op is Op.MATCH:
            return matcher(self.value)(_text(value))
        left, right = _number(value), _number(self.value)
        if left is None or right is None:
            return ORDERINGS[self.op](_text(value).lower(), self.value.lower())
        return ORDERINGS[self.op](left, right)


@dataclass(frozen=True)
class Query:
    """Field terms and a regular expression, all of which a run must pass; see :func:`parse`."""

    terms: tuple[Term, ...]
    pattern: str

    @property
    def sections(self) -> set[str]:
        """The first part of each term's key, such as ``config``."""
        return {term.key.split(".", 1)[0] for term in self.terms}

    def matches(self, fields: Mapping[str, Any]) -> bool:
        """Whether the run of ``fields`` passes every term and holds a match of the pattern.

        A term whose key ``fields`` lacks fails, ``!=`` included.

        Parameters
        ----------
        fields : Mapping[str, Any]
            A run's fields, as from :meth:`RunFields.of`.

        Returns
        -------
        bool
            The pattern is searched in the id, kind, tags and note.
        """
        if not all(term.key in fields and term.holds(fields[term.key]) for term in self.terms):
            return False
        match = matcher(self.pattern)
        names = [fields["id"], fields["kind"], *fields["tags"], fields["note"]]
        return any(match(name) for name in names)


def parse(text: str) -> Query:
    """The query of ``text``: its words of the form ``key<op>value`` are terms, the rest a regex.

    Operators are ``=``, ``!=``, ``<``, ``<=``, ``>``, ``>=`` and ``~`` (regex search). The
    other words, joined by single spaces, form the pattern.

    Parameters
    ----------
    text : str
        Words separated by whitespace, such as ``config.lr<1e-3 state=finished ^base``.

    Returns
    -------
    Query
        Empty text gives a query every run passes.
    """
    terms: list[Term] = []
    words: list[str] = []
    for word in text.split():
        match = TERM.fullmatch(word)
        if match is None:
            words.append(word)
        else:
            terms.append(Term(match["key"], Op(match["op"]), match["value"]))
    return Query(tuple(terms), " ".join(words))


def ordered[T](items: Iterable[T], value: Callable[[T], Any], *, descending: bool) -> list[T]:
    """``items`` sorted by ``value``: numbers, then text; items without a value last.

    Parameters
    ----------
    items : Iterable[T]
        The items, such as runs.
    value : Callable[[T], Any]
        An item's value; ``None`` when it has none.
    descending : bool
        Largest first; items without a value stay last.

    Returns
    -------
    list[T]
        A new list; equal values keep their order.
    """
    keyed = [(item, value(item)) for item in items]
    numbers = [(n, item) for item, key in keyed if (n := _number(key)) is not None]
    texts = [(_text(key), item) for item, key in keyed if key is not None and _number(key) is None]
    missing = [item for item, key in keyed if key is None]
    numbers.sort(key=lambda pair: pair[0], reverse=descending)
    texts.sort(key=lambda pair: pair[0], reverse=descending)
    return [item for _, item in numbers] + [item for _, item in texts] + missing


class RunFields:
    """The fields of indexed runs that queries test and sort on.

    ``id``, ``kind``, ``state``, ``created``, ``tags``, ``note`` and ``parents``, then on request
    the latest config as ``config.<key>`` and the summary as ``summary.<metric>.<field>``, as
    :func:`~biased.sdk.query.runs` names its columns. Config and summary are read again only
    when a new segment starts or ``summary.json`` changes.
    """

    def __init__(self) -> None:
        self._config: dict[str, tuple[int, dict[str, Any]]] = {}
        self._summary: dict[str, tuple[int, dict[str, Any]]] = {}

    def of(self, entry: Entry, sections: Collection[str] = ()) -> dict[str, Any]:
        """The fields of ``entry``, with ``config`` and ``summary`` only when in ``sections``.

        Parameters
        ----------
        entry : Entry
            A run of the index.
        sections : Collection[str]
            The sections asked for, as :attr:`Query.sections` gives them.

        Returns
        -------
        dict[str, Any]
            Field name to plain value.
        """
        fields: dict[str, Any] = {
            "id": entry.id,
            "kind": entry.meta["kind"],
            "state": str(entry.state()),
            "created": entry.meta["created"],
            "tags": entry.tags,
            "note": entry.note,
            "parents": [parent["id"] for parent in entry.meta["parents"]],
        }
        if "config" in sections:
            fields |= flatten(self._config_of(entry), "config.")
        if "summary" in sections:
            fields |= flatten(self._summary_of(entry), "summary.")
        return fields

    def _config_of(self, entry: Entry) -> dict[str, Any]:
        if entry.status is None:
            return {}
        segment = entry.status["segment"]
        cached = self._config.get(entry.id)
        if cached is None or cached[0] != segment:
            path = RunLayout(entry.dir).config(segment)
            config = yaml.safe_load(path.read_text()) if path.is_file() else None
            cached = self._config[entry.id] = (segment, config or {})
        return cached[1]

    def _summary_of(self, entry: Entry) -> dict[str, Any]:
        path = RunLayout(entry.dir).summary
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            return {}
        cached = self._summary.get(entry.id)
        if cached is None or cached[0] != stamp:
            cached = self._summary[entry.id] = (stamp, read_json(path) or {})
        return cached[1]
