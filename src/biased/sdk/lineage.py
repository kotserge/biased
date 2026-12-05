"""The lineage of runs: the trees their parent links form."""

from collections.abc import Mapping, Sequence

# Tree branches, as ``tree --charset=ascii`` draws them
BRANCH, LAST_BRANCH = "|-- ", "`-- "
STEM, GAP = "|   ", "    "


def ancestors(parents: Mapping[str, Sequence[str]], run_id: str) -> set[str]:
    """``run_id`` and every run it descends from, as far as ``parents`` knows them.

    Parameters
    ----------
    parents : Mapping[str, Sequence[str]]
        Run id to its parents' ids.
    run_id : str
        A key of ``parents``.

    Returns
    -------
    set[str]
        Including ``run_id``.
    """
    found: set[str] = set()
    pending = [run_id]
    while pending:
        current = pending.pop()
        if current in found or current not in parents:
            continue
        found.add(current)
        pending.extend(parents[current])
    return found


def tree_rows(
    parents: Mapping[str, Sequence[str]], focus: str | None = None
) -> list[tuple[str, str]]:
    """The runs as trees from their roots, one row per run under each parent it names.

    A root is a run with no parent in ``parents``; a deleted parent leaves its child a root.

    Parameters
    ----------
    parents : Mapping[str, Sequence[str]]
        Run id to its parents' ids, oldest run first.
    focus : str | None
        A run whose trees alone are drawn: those of its root ancestors; ``None`` draws all.

    Returns
    -------
    list[tuple[str, str]]
        ``(prefix, run id)``, the prefix drawing the branches; children oldest first.
    """
    children: dict[str, list[str]] = {}
    for run_id, named in parents.items():
        for parent in named:
            children.setdefault(parent, []).append(run_id)
    roots = [run_id for run_id, named in parents.items() if not set(named) & parents.keys()]
    if focus is not None:
        line = ancestors(parents, focus)
        roots = [run_id for run_id in roots if run_id in line]

    rows: list[tuple[str, str]] = []

    def visit(run_id: str, indent: str, branch: str) -> None:
        rows.append((indent + branch, run_id))
        below = indent + {"": "", BRANCH: STEM, LAST_BRANCH: GAP}[branch]
        kids = children.get(run_id, [])
        for number, child in enumerate(kids, 1):
            visit(child, below, LAST_BRANCH if number == len(kids) else BRANCH)

    for root in roots:
        visit(root, "", "")
    return rows
