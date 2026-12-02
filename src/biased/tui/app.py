"""The Textual app: the run list on the left, one view of the main pane on the right.

``tab`` cycles the views of :data:`~biased.tui.views.VIEWS`; ``?`` lists every key. Polls the
files it shows every :data:`POLL_INTERVAL` seconds and writes nothing.
"""

import os
from collections.abc import Mapping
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
from biased.read.live import STEP, Index, Streams
from biased.tui.views import VIEWS, Context, LogsView, View
from biased.tui.widgets import (
    ChartGrid,
    HelpScreen,
    LogView,
    RunsTable,
    ScrollPane,
    help_rows,
    run_colour,
)

POLL_INTERVAL = 2.0
# Runs table rows are rebuilt at least every this many polls, to update ages
REBUILD_EVERY = 15
SHORT_ID = 8
# Run list columns and widths; fixed widths spare measuring every cell
COLUMNS = (("", 1), ("id", SHORT_ID), ("kind", 8), ("state", 11), ("age", 4))
# Spaces on each side of a text cell, and after the mark; the table's own cell padding is 0
GAP = 1
RUNS_WIDTH = 50
# Columns kept for the main pane before the run list is hidden
MIN_MAIN_WIDTH = 40
STATE_STYLES = {
    State.RUNNING: "bold green",
    State.FINISHED: "dim",
    State.FAILED: "bold red",
    State.INTERRUPTED: "yellow",
    State.DEAD: "red",
}
SELECTED, UNSELECTED = "\u25cf", "\u25cb"
SEPARATOR = " \u2022 "
# Cycled by `t`; the ansi themes draw with the terminal's own background and colours
THEMES = ("ansi-dark", "ansi-light", "textual-dark", "textual-light")
# ANSI background colour numbers of light terminals, as `$COLORFGBG` reports them
LIGHT_BACKGROUNDS = {"7", "15"}


def terminal_theme(environ: Mapping[str, str]) -> str:
    """The ansi theme matching the background ``$COLORFGBG`` reports; dark if it is unset."""
    background = environ.get("COLORFGBG", "").rpartition(";")[2]
    return "ansi-light" if background in LIGHT_BACKGROUNDS else "ansi-dark"


VIEW_KEYS = "Next/previous view: " + ", ".join(view.title for view in VIEWS)
THEME_KEYS = "Next theme: terminal dark/light, then Textual dark/light"


class Explorer(App[None]):
    """Browse the runs under ``root``.

    Parameters
    ----------
    root : Path
        The directory of run directories.
    """

    TITLE = "biased"
    CSS = f"""
    #runs-pane {{ width: {RUNS_WIDTH}; padding: 1 2; border-right: solid $border-blurred; }}
    #main {{ width: 1fr; padding: 1 2; }}
    .header {{ height: 1; margin-bottom: 1; }}
    .filter {{ display: none; border: none; height: 1; padding: 0; background: $panel; }}
    .filter.-active {{ display: block; }}
    RunsTable {{ height: 1fr; }}
    /* Panes still scroll with keys and the mouse wheel */
    * {{ scrollbar-visibility: hidden; }}
    ContentSwitcher, View {{ height: 1fr; }}
    #status {{ dock: bottom; height: 1; background: $panel; }}
    #status-left {{ width: 1fr; padding-left: 2; }}
    #status-right {{ width: auto; padding-right: 2; }}
    """
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("question_mark", "help", "Show or close this help"),
        Binding("q", "quit", "Quit"),
        Binding("tab", "cycle_view(1)", VIEW_KEYS, priority=True),
        Binding("shift+tab", "cycle_view(-1)", VIEW_KEYS, priority=True),
        Binding("escape", "escape", "Close the filter, or move the focus back to the runs"),
        Binding("slash", "filter", "Filter the runs, or the charts of the open view"),
        Binding("space", "toggle_select", "Select the run to overlay it in the charts"),
        Binding("u", "clear_selection", "Deselect all runs"),
        Binding("x", "cycle_axis", "Next x-axis: step, time, then any rising metric"),
        Binding("left_square_bracket", "toggle_runs", "Show or hide the run list"),
        Binding("t", "cycle_theme", THEME_KEYS),
        Binding("c", "resize(0, 1)", "More/fewer chart columns"),
        Binding("C", "resize(0, -1)", "More/fewer chart columns"),
        Binding("r", "resize(1, 0)", "More/fewer chart rows"),
        Binding("R", "resize(-1, 0)", "More/fewer chart rows"),
    ]

    def __init__(self, root: Path) -> None:
        super().__init__()
        # Set before the first style pass; a later change restyles every widget
        self.theme = terminal_theme(os.environ)
        self.root = root
        self.index = Index(root)
        self.streams: dict[str, Streams] = {}
        self.highlighted: str | None = None
        self.selected: list[str] = []
        self.axis = STEP
        self.runs_hidden = False
        self._polls = 0

    # __ Layout _______

    def compose(self) -> ComposeResult:
        """The run list, the main pane and the status bar."""
        with Horizontal():
            with Vertical(id="runs-pane"):
                yield Static(id="runs-header", classes="header")
                yield Input(placeholder="filter runs", id="runs-filter", classes="filter")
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
                with ContentSwitcher(initial=VIEWS[0].title.lower()):
                    for view in VIEWS:
                        yield view()
        with Horizontal(id="status"):
            yield Static(id="status-left")
            yield Static(Text("? help", style="dim"), id="status-right")

    def on_mount(self) -> None:
        """Read the runs and start polling."""
        table = self.query_one(RunsTable)
        for label, width in COLUMNS:
            table.add_column(label, width=width + (2 * GAP if label else GAP))
        self._apply_layout()
        self.index.refresh()
        self._fill_table()
        table.focus()
        for pane in (*self.query(ScrollPane), *self.query(LogView)):
            self.watch(pane, "scroll_y", self._update_header, init=False)
        self.set_interval(POLL_INTERVAL, self.poll)

    def on_resize(self, event: Resize) -> None:
        """Hide the run list on narrow terminals."""
        self._apply_layout()

    def _apply_layout(self) -> None:
        squeezed = self.size.width < RUNS_WIDTH + MIN_MAIN_WIDTH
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
        table = self.query_one(RunsTable)
        table.clear()
        text = self.query_one("#runs-filter", Input).value
        entries = [e for e in self.index.entries.values() if e.matches(text)]
        for entry in reversed(entries):
            table.add_row(*self._cells(entry.id, on_cursor=False), key=entry.id)
        if self.highlighted is not None and self.highlighted in table.rows:
            table.move_cursor(row=table.get_row_index(self.highlighted))
        table.restyle(table.cursor_row)

        header = Text("Runs", style="bold")
        filtered = f" filtered from {len(self.index.entries)} total" if text else ""
        header.append(f" [{len(entries)}{filtered}]", style="dim")
        self.query_one("#runs-header", Static).update(header)
        self._update_status()

    def _colour(self, run_id: str) -> str:
        return run_colour(self.index.position(run_id))

    def _cells(self, run_id: str, *, on_cursor: bool) -> list[Text]:
        """The run list cells of ``run_id``; on the cursor row the text is not dimmed."""
        entry = self.index.entries[run_id]
        state = entry.state()
        pad = " " * GAP
        glyph = SELECTED if run_id in self.selected else UNSELECTED
        # Some fonts draw the mark wider than a cell; the space after it takes the overdraw
        mark = Text(glyph + pad, style=self._colour(run_id))
        texts = [
            Text(pad + run_id[-SHORT_ID:] + pad),
            Text(pad + entry.meta["kind"] + pad),
            Text(pad + str(state) + pad, style=STATE_STYLES[state]),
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
        """Show the highlighted run."""
        run_id = event.row_key.value
        if run_id == self.highlighted:
            return
        self.highlighted = run_id
        for view in self.query(View).results(View):
            view.reset()
        self.redraw()

    # __ Filters _______

    def on_input_changed(self, event: Input.Changed) -> None:
        """Apply a filter as it is typed."""
        if event.input.id == "runs-filter":
            self._fill_table()
        else:
            self.redraw()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter applies the filter and returns to its pane."""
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
        pane = [*RunsTable.BINDINGS, *ChartGrid.BINDINGS, *LogView.BINDINGS, *ScrollPane.BINDINGS]
        sections = [("Anywhere", help_rows(self.BINDINGS)), ("Pane", help_rows(pane))]
        self.push_screen(HelpScreen(sections))

    def action_cycle_view(self, delta: int) -> None:
        """Show the next or previous view, keeping the focus where it was."""
        in_main = not self._in_runs()
        names = [view.title.lower() for view in VIEWS]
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
        """Switch to the next colour theme of :data:`THEMES`."""
        index = THEMES.index(self.theme) if self.theme in THEMES else -1
        self.theme = THEMES[(index + 1) % len(THEMES)]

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
            self.selected.remove(self.highlighted)
        else:
            self.selected.append(self.highlighted)
        self._update_row(self.highlighted)
        self.redraw()

    def action_clear_selection(self) -> None:
        """Overlay no run but the highlighted one."""
        self.selected.clear()
        self._fill_table()
        self.redraw()

    def action_cycle_axis(self) -> None:
        """Plot metrics against the next x-axis: step, time, then never-decreasing metrics."""
        axes = list(dict.fromkeys(a for run_id in self._shown() for a in self._load(run_id).axes()))
        axes = axes or [STEP]
        self.axis = axes[(axes.index(self.axis) + 1) % len(axes)] if self.axis in axes else STEP
        self.redraw()

    async def action_resize(self, rows: int, cols: int) -> None:
        """Change the grid of the view, if it has one."""
        grid = self.view.grid
        if grid is None:
            return
        in_main = not self._in_runs()
        await grid.resize(rows, cols)
        self.redraw()
        # The focused chart was replaced; without this the focus moves on to the filter
        if in_main:
            self.action_focus_main()

    def action_cycle_log(self, delta: int) -> None:
        """Show the log of the next or previous rank or host."""
        view = self.view
        if isinstance(view, LogsView):
            view.cycle(delta)
            self.redraw()

    def on_chart_grid_paged(self, event: ChartGrid.Paged) -> None:
        """Show the new page's range in the header."""
        grid = self.view.grid
        self.view.info = grid.info if grid else ""
        self._update_header()

    # __ Data _______

    def _shown(self) -> list[str]:
        """The runs overlaid in the charts: the selection, else the highlighted run."""
        if self.selected:
            return list(self.selected)
        return [self.highlighted] if self.highlighted else []

    def _load(self, run_id: str) -> Streams:
        if run_id not in self.streams:
            self.streams[run_id] = Streams(self.root / run_id)
            self.streams[run_id].refresh()
        return self.streams[run_id]

    def poll(self) -> None:
        """Read what changed on disk and redraw the view if it changed."""
        self._polls += 1
        changed = self.index.refresh()
        if changed or self._polls % REBUILD_EVERY == 0:
            self._fill_table()
        for run_id in set(self._shown()) | ({self.highlighted} - {None}):
            assert run_id is not None
            changed |= self._load(run_id).refresh()
        if changed or isinstance(self.view, LogsView):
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
            load=self._load,
            colour=self._colour,
        )
        self.view.draw(context)
        self._update_header()
        self._update_status()

    def _update_header(self) -> None:
        current = self.query_one(ContentSwitcher).current
        header = Text()
        for view in VIEWS:
            header.append(view.title, style="bold" if view.title.lower() == current else "dim")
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
            parts.append(Text(f'{self.view.title.lower()}: "{view_filter}"'))
        if self.view.uses_axis:
            parts.append(Text(f"[x: {self.axis}]"))
        entry = self.index.entries.get(self.highlighted or "")
        if entry is not None:
            state = entry.state()
            # A live run's marker pulses with every poll
            glyph = SELECTED if state is not State.RUNNING or self._polls % 2 == 0 else UNSELECTED
            parts.append(Text(f"{glyph} {state} {entry.id}", style=STATE_STYLES[state]))
        if self.selected:
            parts.append(Text(f"{len(self.selected)} selected"))
        self.query_one("#status-left", Static).update(Text(SEPARATOR, style="dim").join(parts))
