"""Searching names and runs: a regular expression searched in each name, case ignored."""

import re
from collections.abc import Callable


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
