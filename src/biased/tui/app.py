"""The Textual app: the run list on the left, one view of the main pane on the right.

``tab`` cycles the views of ``[tui]`` ``views``; ``?`` lists every key. Polls the
files it shows every ``[tui]`` ``poll_interval`` seconds and writes nothing.
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.widget import Widget
from textual.widgets import ContentSwitcher, Input, Static

from biased.core.clock import age
from biased.core.rules import State
from biased.sdk.search import RunFields, parse
from biased.store.reader import Index, RunReader
from biased.tui.series import STEP, axes
from biased.tui.settings import tui
from biased.tui.views import View, views
from biased.tui.views.base import Context
from biased.tui.widgets import (
    ChartGrid,
    HelpScreen,
    LogView,
    RunsTable,
    Scale,
    ScrollPane,
    free_colour,
    help_rows,
    own_bindings,
)

# Spaces on each side of a text cell, and after the mark; the table's own cell padding is 0
GAP = 1


def terminal_theme(environ: Mapping[str, str]) -> str:
    """The ansi theme matching the background ``$COLORFGBG`` reports; dark if it is unset.

    Parameters
    ----------
    environ : Mapping[str, str]
        The environment, usually ``os.environ``.

    Returns
    -------
    str
        ``ansi-light`` or ``ansi-dark``.
    """
    background = environ.get("COLORFGBG", "").rpartition(";")[2]
    return "ansi-light" if background in tui().light_backgrounds else "ansi-dark"


def cycled[T](choices: Sequence[T], current: T, delta: int) -> T:
    """The choice ``delta`` places after ``current``, wrapping around.

    Parameters
    ----------
    choices : Sequence[T]
        At least one choice.
    current : T
        The current choice; one not in ``choices`` gives the first.
    delta : int
        Places to move; negative moves back.

    Returns
    -------
    T
        One of ``choices``.
    """
    if current not in choices:
        return choices[0]
    return choices[(list(choices).index(current) + delta) % len(choices)]


VIEW_KEYS = "Next/previous view"
THEME_KEYS = "Next theme: terminal dark/light, then Textual dark/light"
# ctrl+shift+x reaches the app only in terminals with the kitty keyboard protocol
AXIS_KEYS = "Next/previous x-axis: step, time, then any rising metric"
SMOOTHING_KEYS = "More/less smoothing of the chart lines; wraps around"
SCALE_KEYS = "Linear or log y-axis; log drops values <= 0"
GROUP_KEYS = "Average the runs whose configs differ only in [tui] group_ignore, or not"


class Explorer(App[None]):
    """Browse the runs under ``root``.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    """

    TITLE = "biased"
    CSS_PATH = "explorer.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("question_mark", "help", "Show or close this help", id="help"),
        Binding("q", "quit", "Quit", id="quit"),
        Binding("tab", "cycle_view(1)", VIEW_KEYS, priority=True, id="next-view"),
        Binding("shift+tab", "cycle_view(-1)", VIEW_KEYS, priority=True, id="previous-view"),
        Binding(
            "escape", "escape", "Close the filter, or move the focus back to the runs", id="escape"
        ),
        Binding(
            "slash",
            "filter",
            "Filter the runs by field terms (state=failed) and regex, or the charts by regex",
            id="filter",
        ),
        Binding(
            "space", "toggle_select", "Select the run to overlay it in the charts", id="select"
        ),
        Binding("u", "clear_selection", "Deselect all runs", id="clear-selection"),
        Binding("ctrl+x", "cycle_axis(1)", AXIS_KEYS, id="next-axis"),
        Binding("ctrl+shift+x", "cycle_axis(-1)", AXIS_KEYS, id="previous-axis"),
        Binding("x", "cycle_smoothing(1)", SMOOTHING_KEYS, id="more-smoothing"),
        Binding("X", "cycle_smoothing(-1)", SMOOTHING_KEYS, id="less-smoothing"),
        Binding("y", "cycle_scale(1)", SCALE_KEYS, id="next-scale"),
        Binding("Y", "cycle_scale(-1)", SCALE_KEYS, id="previous-scale"),
        Binding("m", "toggle_groups", GROUP_KEYS, id="groups"),
        Binding("left_square_bracket", "toggle_runs", "Show or hide the run list", id="runs"),
        Binding("t", "cycle_theme", THEME_KEYS, id="theme"),
        Binding("c", "resize(0, 1)", "More/fewer chart columns", id="more-columns"),
        Binding("C", "resize(0, -1)", "More/fewer chart columns", id="fewer-columns"),
        Binding("r", "resize(1, 0)", "More/fewer chart rows", id="more-rows"),
        Binding("R", "resize(-1, 0)", "More/fewer chart rows", id="fewer-rows"),
    ]

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.settings = tui()
        self.state_styles = {state: self.settings.state_styles[state] for state in State}
        # Set before the first style pass; a later change restyles every widget
        self.theme = terminal_theme(os.environ)
        self.root = root
        self.views = views()
        self.index = Index(root)
        self.streams: dict[str, RunReader] = {}
        self.fields = RunFields()
        self.highlighted: str | None = None
        # The selected runs, in the order selected, to the colour each keeps while selected
        self.selected: dict[str, str] = {}
        self.axis = STEP
        self.scale = Scale.LINEAR
        self.smoothing = self.settings.smoothing[0]
        self.grouped = False
        self.runs_hidden = False
        self._polls = 0

    # __ Layout _______

    def compose(self) -> ComposeResult:
        """The run list, the main pane and the status bar.

        Returns
        -------
        ComposeResult
            The panes, then the status bar.
        """  # noqa: DOC402, DOC404
        with Horizontal():
            with Vertical(id="runs-pane"):
                yield Static(id="runs-header", classes="header")
                yield Input(
                    placeholder="filter runs: key<op>value terms (config.lr<1e-3), else regex",
                    id="runs-filter",
                    classes="filter",
                )
                # Cell colours (the run marks) show on the cursor bar
                table = RunsTable(
                    cursor_type="row",
                    show_header=False,
                    cell_padding=0,
                    cursor_foreground_priority="renderable",
                    cursor_background_priority="renderable",
                )
                table.cells = self._cells
                yield table
            with Vertical(id="main"):
                yield Static(id="main-header", classes="header")
                with ContentSwitcher(initial=self.views[0].key):
                    for view in self.views:
                        yield view()
        with Horizontal(id="status"):
            yield Static(id="status-left")
            yield Static(Text("? help", style="dim"), id="status-right")

    def on_mount(self) -> None:
        """Read the runs and start polling."""
        self.set_keymap(self.settings.keymap)
        self.query_one("#runs-pane").styles.width = self.settings.runs.width
        table = self.query_one(RunsTable)
        columns = self.settings.runs.columns
        widths = {"": columns.mark, "id": columns.id, "kind": columns.kind}
        widths |= {"state": columns.state, "age": columns.age}
        # Fixed widths spare measuring every cell
        for label, width in widths.items():
            table.add_column(label, width=width + (2 * GAP if label else GAP))
        self._apply_layout()
        self.index.refresh()
        self._fill_table()
        table.focus()
        for pane in (*self.query(ScrollPane), *self.query(LogView)):
            self.watch(pane, "scroll_y", self._update_header, init=False)
        # Timer callbacks run in their own task; queueing the poll orders it after other messages
        self.set_interval(self.settings.poll_interval, lambda: self.call_later(self.poll))

    def on_resize(self, event: Resize) -> None:
        """Hide the run list on narrow terminals.

        Parameters
        ----------
        event : Resize
            The resize; the new size is read from the app.
        """
        self._apply_layout()

    def _apply_layout(self) -> None:
        runs = self.settings.runs
        squeezed = self.size.width < runs.width + runs.min_main_width
        self.query_one("#runs-pane").display = not (self.runs_hidden or squeezed)

    @property
    def view(self) -> View:
        """The view the main pane shows."""
        switcher = self.query_one(ContentSwitcher)
        return switcher.query_one(f"#{switcher.current}", View)

    def _in_runs(self) -> bool:
        node = self.focused
        while isinstance(node, Widget):
            if node.id == "runs-pane":
                return True
            node = node.parent
        return False

    # __ Run list _______

    def _fill_table(self) -> None:
        """Rebuild the run list, keeping the highlighted run under the cursor if it is listed.

        The rebuild moves the cursor through row 0; only a run other than the highlighted one
        ending up under the cursor posts a ``RowHighlighted``.
        """
        table = self.query_one(RunsTable)
        text = self.query_one("#runs-filter", Input).value
        query = parse(text)
        entries = [
            e
            for e in self.index.entries.values()
            if query.matches(self.fields.of(e, query.sections))
        ]
        with table.prevent(RunsTable.RowHighlighted):
            table.clear()
            for entry in reversed(entries):
                table.add_row(*self._cells(entry.id, on_cursor=False), key=entry.id)
            if self.highlighted is not None and self.highlighted in table.rows:
                table.move_cursor(row=table.get_row_index(self.highlighted))
        table.restyle(table.cursor_row)
        if table.row_count:
            row_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key
            if row_key.value != self.highlighted:
                table.post_message(RunsTable.RowHighlighted(table, table.cursor_row, row_key))

        header = Text("Runs", style="bold")
        filtered = f" filtered from {len(self.index.entries)} total" if text else ""
        header.append(f" [{len(entries)}{filtered}]", style="dim")
        self.query_one("#runs-header", Static).update(header)
        self._update_status()

    def _colour(self, run_id: str) -> str:
        return self.selected.get(run_id, self.settings.palette[0])

    def _cells(self, run_id: str, *, on_cursor: bool) -> list[Text]:
        """The run list cells of ``run_id``; on the cursor row the text is not dimmed.

        Parameters
        ----------
        run_id : str
            A run of the index.
        on_cursor : bool
            Whether the row is under the cursor.

        Returns
        -------
        list[Text]
            The mark, id, kind, state and age cells.
        """
        entry = self.index.entries[run_id]
        state = entry.state()
        pad = " " * GAP
        runs = self.settings.runs
        glyph = runs.selected if run_id in self.selected else runs.unselected
        # Some fonts draw the mark wider than a cell; the space after it takes the overdraw
        mark = Text(glyph + pad, style=self.selected.get(run_id, ""))
        texts = [
            Text(pad + run_id[-runs.columns.id :] + pad),
            Text(pad + entry.meta["kind"] + pad),
            Text(pad + str(state) + pad, style=self.state_styles[state]),
            Text(pad + age(entry.meta["created"]) + pad, style="dim"),
        ]
        if on_cursor:
            # Dim text is hard to read on the cursor bar
            for text in texts:
                text.stylize("not dim")
        return [mark, *texts]

    def _update_row(self, run_id: str | None) -> None:
        table = self.query_one(RunsTable)
        if run_id is not None and run_id in table.rows:
            table.restyle(table.get_row_index(run_id))

    def on_data_table_row_highlighted(self, event: RunsTable.RowHighlighted) -> None:
        """Show the highlighted run.

        Parameters
        ----------
        event : RunsTable.RowHighlighted
            Its row key is the run id; rows of tables in the views are ignored.
        """
        if not isinstance(event.data_table, RunsTable):
            return
        run_id = event.row_key.value
        if run_id == self.highlighted:
            return
        self.highlighted = run_id
        for view in self.query(View).results(View):
            view.reset()
        self.redraw()

    # __ Filters _______

    def on_input_changed(self, event: Input.Changed) -> None:
        """Apply a filter as it is typed.

        Parameters
        ----------
        event : Input.Changed
            The run filter or a view's filter.
        """
        if event.input.id == "runs-filter":
            self._fill_table()
        else:
            self.redraw()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter applies the filter and returns to its pane.

        Parameters
        ----------
        event : Input.Submitted
            The submitted filter.
        """
        self._leave_filter(event.input)

    def _leave_filter(self, field: Input) -> None:
        if not field.value:
            field.remove_class("-active")
        if field.id == "runs-filter":
            self.query_one(RunsTable).focus()
        else:
            self.view.body().focus()

    # __ Actions _______

    def action_help(self) -> None:
        """Show every key, grouped by where it applies."""
        keymap, display = self.settings.keymap, self.get_key_display
        pane = own_bindings(self.query("*"))
        sections = [
            ("Anywhere", help_rows(self.BINDINGS, keymap, display)),
            ("Pane", help_rows(pane, keymap, display)),
        ]
        self.push_screen(HelpScreen(sections))

    def action_cycle_view(self, delta: int) -> None:
        """Show the next or previous view, keeping the focus where it was.

        Parameters
        ----------
        delta : int
            Views to move: 1 next, -1 previous; wraps around.
        """
        in_main = not self._in_runs()
        names = [view.key for view in self.views]
        switcher = self.query_one(ContentSwitcher)
        current = names.index(switcher.current) if switcher.current in names else 0
        switcher.current = names[(current + delta) % len(names)]
        self.redraw()
        if in_main:
            self.action_focus_main()

    def action_focus_main(self) -> None:
        """Focus the view in the main pane."""
        self.view.body().focus()

    def action_escape(self) -> None:
        """Leave the active filter, else focus the run list."""
        if isinstance(self.focused, Input):
            self._leave_filter(self.focused)
        elif self.query_one("#runs-pane").display:
            self.query_one(RunsTable).focus()

    def action_filter(self) -> None:
        """Open the run filter from the runs, else the view's filter."""
        field = None if self._in_runs() else self.view.filter
        if field is None:
            field = self.query_one("#runs-filter", Input)
        field.add_class("-active")
        field.focus()

    def action_cycle_theme(self) -> None:
        """Switch to the next colour theme of ``[tui]`` ``themes``."""
        themes = self.settings.themes
        index = themes.index(self.theme) if self.theme in themes else -1
        self.theme = themes[(index + 1) % len(themes)]

    def action_toggle_runs(self) -> None:
        """Show or hide the run list."""
        self.runs_hidden = not self.runs_hidden
        self._apply_layout()
        if self.runs_hidden and self._in_runs():
            self.action_focus_main()

    def action_toggle_select(self) -> None:
        """Overlay the highlighted run in the charts, or stop overlaying it."""
        if self.highlighted is None:
            return
        if self.highlighted in self.selected:
            del self.selected[self.highlighted]
        else:
            self.selected[self.highlighted] = free_colour(self.selected.values())
        self._update_row(self.highlighted)
        self.redraw()

    def action_clear_selection(self) -> None:
        """Overlay no run but the highlighted one."""
        self.selected.clear()
        self._fill_table()
        self.redraw()

    def action_cycle_axis(self, delta: int) -> None:
        """Plot metrics against the next or previous x-axis.

        Parameters
        ----------
        delta : int
            Axes to move: 1 next, -1 previous; the axes are step, time, then never-decreasing
            metrics.
        """
        choices = list(
            dict.fromkeys(
                a for run_id in self._shown() for a in axes(self._load(run_id).metric_records())
            )
        )
        self.axis = cycled(choices or [STEP], self.axis, delta)
        self.redraw()

    def action_cycle_smoothing(self, delta: int) -> None:
        """Smooth every chart line by the next or previous ``[tui]`` ``smoothing``.

        Parameters
        ----------
        delta : int
            Weights to move: 1 next, -1 previous.
        """
        self.smoothing = cycled(self.settings.smoothing, self.smoothing, delta)
        self.redraw()

    def action_cycle_scale(self, delta: int) -> None:
        """Switch every chart to the next or previous y-axis scale.

        Parameters
        ----------
        delta : int
            Scales to move: 1 next, -1 previous.
        """
        self.scale = cycled(list(Scale), self.scale, delta)
        self.redraw()

    def action_toggle_groups(self) -> None:
        """Average groups of runs in the metric charts, or draw each run."""
        self.grouped = not self.grouped
        self.redraw()

    async def action_resize(self, rows: int, cols: int) -> None:
        """Change the grid of the view, if it has one.

        Parameters
        ----------
        rows : int
            Rows to add; negative removes.
        cols : int
            Columns to add; negative removes.
        """
        grid = self.view.grid
        if grid is None:
            return
        in_main = not self._in_runs()
        await grid.resize(rows, cols)
        self.redraw()
        # The focused chart was replaced; without this the focus moves on to the filter
        if in_main:
            self.action_focus_main()

    def on_view_redraw(self, event: View.Redraw) -> None:
        """Redraw the view that asked for it.

        Parameters
        ----------
        event : View.Redraw
            Sent by the shown view.
        """
        self.redraw()

    def on_chart_grid_paged(self, event: ChartGrid.Paged) -> None:
        """Show the new page's range in the header.

        Parameters
        ----------
        event : ChartGrid.Paged
            Sent by the grid of the shown view.
        """
        grid = self.view.grid
        self.view.info = grid.info if grid else ""
        self._update_header()

    # __ Data _______

    def _shown(self) -> list[str]:
        """The runs overlaid in the charts: the selection, else the highlighted run.

        Returns
        -------
        list[str]
            Run ids in selection order; empty without runs.
        """
        if self.selected:
            return list(self.selected)
        return [self.highlighted] if self.highlighted else []

    def _load(self, run_id: str) -> RunReader:
        if run_id not in self.streams:
            self.streams[run_id] = RunReader(self.root / run_id)
            self.streams[run_id].refresh()
        return self.streams[run_id]

    def poll(self) -> None:
        """Read what changed on disk and redraw the view if it changed; nothing once closing."""
        # Textual clears is_running before it removes the screens, so a late poll finds no widgets
        if not self.is_running:
            return
        self._polls += 1
        changed = self.index.refresh()
        if changed or self._polls % self.settings.rebuild_every == 0:
            self._fill_table()
        for run_id in set(self._shown()) | ({self.highlighted} - {None}):
            assert run_id is not None
            changed |= self._load(run_id).refresh()
        if changed or self.view.follows:
            self.redraw()
        self._update_status()

    # __ Drawing _______

    def redraw(self) -> None:
        """Draw the view from what is already read."""
        context = Context(
            root=self.root,
            index=self.index,
            highlighted=self.highlighted,
            shown=self._shown(),
            axis=self.axis,
            scale=self.scale,
            smoothing=self.smoothing,
            grouped=self.grouped,
            load=self._load,
            colour=self._colour,
            fields=self.fields,
        )
        self.view.draw(context)
        self._update_header()
        self._update_status()

    def _update_header(self) -> None:
        current = self.query_one(ContentSwitcher).current
        header = Text()
        for view in self.views:
            header.append(view.title, style="bold" if view.key == current else "dim")
            header.append("  ")
        for part in (self.view.info, self.view.position()):
            if part:
                header.append(f"[{part}]  ", style="dim")
        self.query_one("#main-header", Static).update(header)

    def _update_status(self) -> None:
        parts = [Text(str(self.root), style="dim")]
        runs_filter = self.query_one("#runs-filter", Input).value
        if runs_filter:
            parts.append(Text(f'runs: "{runs_filter}"'))
        view_filter = self.view.filter.value if self.view.filter else ""
        if view_filter:
            parts.append(Text(f'{self.view.key}: "{view_filter}"'))
        if self.view.uses_axis:
            parts.append(Text(f"[x: {self.axis}]"))
            if self.grouped:
                parts.append(Text("[grouped]"))
        if self.view.grid is not None:
            parts.append(Text(f"[y: {self.scale}]"))
            parts.append(Text(f"[smoothing: {self.smoothing:g}]"))
        entry = self.index.entries.get(self.highlighted or "")
        if entry is not None:
            state = entry.state()
            # A live run's marker pulses with every poll
            runs = self.settings.runs
            pulse = state is not State.RUNNING or self._polls % 2 == 0
            glyph = runs.selected if pulse else runs.unselected
            parts.append(Text(f"{glyph} {state} {entry.id}", style=self.state_styles[state]))
        if self.selected:
            parts.append(Text(f"{len(self.selected)} selected"))
        separator = Text(self.settings.separator, style="dim")
        self.query_one("#status-left", Static).update(separator.join(parts))
