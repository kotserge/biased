"""The compare view: the fields of the shown runs side by side."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.widget import Widget
from textual.widgets import DataTable

from biased.sdk.search import ordered
from biased.tui.views.base import Context, View
from biased.tui.views.overview import shown
from biased.tui.widgets import DOWN_UP, PAGE_DOWN_UP, TOP_BOTTOM, Placeholder

# The sections of RunFields the view compares, after identity
SECTIONS = ("config", "summary")
# The field the first column names
FIELD = "field"


def compared(
    fields: Sequence[Mapping[str, Any]], *, differing_only: bool
) -> list[tuple[str, list[Any]]]:
    """Per field of any run, its value in each run.

    Parameters
    ----------
    fields : Sequence[Mapping[str, Any]]
        Per run, its fields; a field a run lacks is ``None`` in it.
    differing_only : bool
        Keep only the fields whose values are not all equal; with one run, keep every field.

    Returns
    -------
    list[tuple[str, list[Any]]]
        ``(field, values)`` in order of first appearance, one value per run.
    """
    keys = dict.fromkeys(key for run in fields for key in run)
    rows = [(key, [run.get(key) for run in fields]) for key in keys]
    if not differing_only or len(fields) < 2:
        return rows
    return [(key, values) for key, values in rows if any(v != values[0] for v in values)]


def cell(value: Any) -> str:
    """A value as a table cell: floats to six significant digits, the rest as the overview.

    Parameters
    ----------
    value : Any
        A plain field value.

    Returns
    -------
    str
        The cell text.
    """
    return f"{value:.6g}" if isinstance(value, float) else shown(value)


class CompareTable(DataTable[Text]):
    """The comparison, one row per field and one column per run."""

    DEFAULT_CSS = """
    CompareTable { background: transparent; height: 1fr; }
    /* Run ids are drawn in their palette colours, which a coloured header would hide */
    CompareTable > .datatable--header, CompareTable:ansi > .datatable--header {
        background: transparent;
    }
    CompareTable > .datatable--fixed { background: transparent; }
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("j", "cursor_down", DOWN_UP, id="down"),
        Binding("k", "cursor_up", DOWN_UP, id="up"),
        Binding("g", "scroll_top", TOP_BOTTOM, id="top"),
        Binding("G", "scroll_bottom", TOP_BOTTOM, id="bottom"),
        Binding("ctrl+d", "page_down", PAGE_DOWN_UP, id="page-down"),
        Binding("ctrl+u", "page_up", PAGE_DOWN_UP, id="page-up"),
        Binding(
            "s", "sort", "Sort the runs by the field under the cursor; again reverses", id="sort"
        ),
        Binding("a", "toggle_all", "Show every field or only those that differ", id="all"),
    ]

    def action_sort(self) -> None:
        """Ask the view to sort its runs by the field under the cursor."""
        if self.row_count:
            row_key = self.coordinate_to_cell_key(self.cursor_coordinate).row_key
            assert isinstance(self.parent, CompareView)
            self.parent.sort_by(str(row_key.value))

    def action_toggle_all(self) -> None:
        """Ask the view to show every field or only those that differ."""
        assert isinstance(self.parent, CompareView)
        self.parent.toggle_all()


class CompareView(View):
    """The shown runs side by side: identity, config and summary, by default those that differ."""

    title = "Compare"

    def __init__(self) -> None:
        super().__init__()
        self.differing_only = True
        self.sort_key: str | None = None
        self.descending = False

    def compose(self) -> ComposeResult:
        """The placeholder and the table.

        Returns
        -------
        ComposeResult
            The placeholder, then the table.
        """  # noqa: DOC402, DOC404
        yield Placeholder()
        yield CompareTable(cursor_type="row", zebra_stripes=True, fixed_columns=1)

    def body(self) -> Widget:
        """The table.

        Returns
        -------
        Widget
            The table, which holds the keys.
        """
        return self.query_one(CompareTable)

    def sort_by(self, key: str) -> None:
        """Order the runs by ``key``; the same key again reverses the order.

        Parameters
        ----------
        key : str
            A field name.
        """
        self.descending = not self.descending if key == self.sort_key else False
        self.sort_key = key
        self.post_message(self.Redraw())

    def toggle_all(self) -> None:
        """Show every field, or only those that differ."""
        self.differing_only = not self.differing_only
        self.post_message(self.Redraw())

    def draw(self, context: Context) -> None:
        """Tabulate the shown runs' fields, keeping the cursor on its field.

        Parameters
        ----------
        context : Context
            What the app has read so far.
        """
        runs = [run_id for run_id in context.shown if run_id in context.index.entries]
        fields = {
            run_id: context.fields.of(context.index.entries[run_id], SECTIONS) for run_id in runs
        }
        if self.sort_key is not None:
            key = self.sort_key
            runs = ordered(runs, lambda run_id: fields[run_id].get(key), descending=self.descending)
        rows = compared([fields[run_id] for run_id in runs], differing_only=self.differing_only)

        placeholder = self.query_one(Placeholder)
        placeholder.update("No run" if not runs else "No field differs; a shows every field")
        placeholder.set_class(not rows, "-shown")
        self._fill(rows, runs, context)
        what = "differ" if self.differing_only else "shown"
        self.info = f"{len(runs)} runs, {len(rows)} fields {what}"
        if self.sort_key is not None:
            self.info += f", sorted by {self.sort_key}{' desc' if self.descending else ''}"

    def _fill(self, rows: list[tuple[str, list[Any]]], runs: list[str], context: Context) -> None:
        table = self.query_one(CompareTable)
        current = None
        if table.row_count:
            current = table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value
        scroll_x, scroll_y = table.scroll_x, table.scroll_y
        table.clear(columns=True)
        table.add_column(FIELD, key=FIELD)
        for run_id in runs:
            label = Text(run_id[-8:], style=f"bold {context.colour(run_id)}")
            table.add_column(label, key=run_id)
        for key, values in rows:
            sorted_by = key == self.sort_key
            texts = [Text(cell(value), style="bold" if sorted_by else "") for value in values]
            table.add_row(Text(key, style="bold" if sorted_by else "dim"), *texts, key=key)
        if current is not None and current in table.rows:
            table.move_cursor(row=table.get_row_index(current), scroll=False)
        # clear() scrolls home; the new rows' size is known only after the next refresh
        table.call_after_refresh(table.scroll_to, scroll_x, scroll_y, animate=False)
