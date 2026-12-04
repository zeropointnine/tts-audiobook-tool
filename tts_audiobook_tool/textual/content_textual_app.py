from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from rich.console import RenderableType
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.css.errors import StylesheetError
from textual.visual import VisualType
from textual.widget import Widget
from textual.widgets import Input, OptionList, Rule, Static
from textual.widgets.option_list import Option
from textual.timer import Timer

from tts_audiobook_tool.project import Project
from tts_audiobook_tool.system_support.ansi import Ansi
from tts_audiobook_tool.textual.editor_view_anchor import (
    EditorViewAnchor,
    EditorViewAnchors,
    resolve_anchor_line,
)
from tts_audiobook_tool.textual.find_text import normalize_find_text
from tts_audiobook_tool.textual.manual_selection_dialog import ManualSelectionDialog
from tts_audiobook_tool.textual.save_changes_dialog import (
    ExitDecision,
    SaveChangesDialog,
)
from tts_audiobook_tool.textual.textual_shared import (
    CONTENT_TEXTUAL_APP_CSS,
    HangingIndentText,
    NonWrappingOptionList,
    OptionReconcileItem,
    STYLE_DIM,
    TEXTUAL_SHARED_CSS,
    can_textual,
)

SelectedItemMutator = Callable[[int, int], bool]
TOAST_DURATION_SECONDS = 1.5
EditorResultT = TypeVar("EditorResultT")


@dataclass(frozen=True)
class _StatusContent:
    """The independently rendered text for one status mode."""

    left: str = ""
    right: str = ""

    def updated(
        self,
        *,
        left: str | None = None,
        right: str | None = None,
    ) -> "_StatusContent":
        """Return a copy with only the supplied sides replaced."""
        return _StatusContent(
            left=self.left if left is None else left,
            right=self.right if right is None else right,
        )


@dataclass(frozen=True)
class EditorClosed:
    """The editor closed without committing a change."""


@dataclass(frozen=True)
class EditorSaved:
    """The editor committed and persisted its staged changes."""


@dataclass(frozen=True)
class EditorSaveFailed:
    """The editor could not persist its staged changes."""

    error: str


@dataclass(frozen=True)
class ContentAppCompleted(Generic[EditorResultT]):
    """A Textual editor completed with its domain result."""

    result: EditorResultT


@dataclass(frozen=True)
class ContentAppUnavailable:
    """The terminal environment cannot host the Textual editor."""

    message: str


@dataclass(frozen=True)
class ContentAppStylesheetFailed:
    """Textual could not load the editor stylesheet."""

    message: str


@dataclass(frozen=True)
class ContentAppFailed:
    """The Textual app stopped because of an unexpected exception."""

    message: str


@dataclass(frozen=True)
class ContentAppMissingResult:
    """The Textual app stopped without returning its required domain result."""

    message: str


ContentAppRunResult = (
    ContentAppCompleted[EditorResultT]
    | ContentAppUnavailable
    | ContentAppStylesheetFailed
    | ContentAppFailed
    | ContentAppMissingResult
)


class ContentTextualApp(App[EditorClosed | EditorResultT], Generic[EditorResultT]):
    """Base app for phrase-group-backed, full-screen content editors.

    The app owns the shared Textual shell: header and status presentation,
    visible-row composition, single/range selection, find navigation, and the
    save/discard exit workflow. Visible list positions are intentionally kept
    separate from ``Project.phrase_groups`` indices through ``phrase_indices``;
    this lets concrete editors filter or reorder rows without changing the
    project's domain ordering.

    Subclasses provide domain behavior through hooks such as ``format_line``,
    ``initialize_content``, ``has_changes``, and ``commit_changes_and_exit``.
    Content may be installed immediately or deferred until after mounting, so
    expensive editor-specific snapshots do not delay construction of the UI.
    Mutations remain staged by the subclass while this base coordinates row
    refreshes, selection state, confirmation dialogs, and typed exit results.

    The view position (top visible line and highlighted line) is captured on
    exit as ``exit_view_anchor`` and restored from ``view_anchor`` when content
    is installed; ``run_content_textual_app`` shuttles both through a
    session-scoped per-editor store.
    """

    # Textual's default Ctrl+P command-palette overlay is not wanted here.
    ENABLE_COMMAND_PALETTE: ClassVar[bool] = False

    CSS = "\n".join((TEXTUAL_SHARED_CSS, CONTENT_TEXTUAL_APP_CSS))
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "quit_editor", "Quit", show=False),
        Binding("ctrl+q", "ignore_ctrl_q", show=False, priority=True),
        Binding("ctrl+a", "select_all", show=False, priority=True),
        Binding("ctrl+f", "open_find", show=False, priority=True),
        Binding("m", "show_manual_selection", show=False),
        # Many terminal emulators report Shift+Enter as plain Enter, so this
        # binding only works where the terminal emits a distinct key sequence.
        Binding("shift+enter", "find_previous", show=False, priority=True),
    ]

    def __init__(
        self,
        project: Project,
        header_lines: Iterable[str],
        phrase_indices: Iterable[int] | None = None,
        empty_state_text: str = "No items",
        loading_state_text: str | None = None,
        multi_select_enabled: bool = True,
        side_panel_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.project = project
        self.header_lines = list(header_lines)
        self.empty_state_text = empty_state_text
        self.loading_state_text = loading_state_text
        self.multi_select_enabled = multi_select_enabled
        self.side_panel_enabled = side_panel_enabled
        self.content_initialized = loading_state_text is None
        self.phrase_indices = (
            []
            if loading_state_text is not None
            else (
                list(range(len(project.phrase_groups)))
                if phrase_indices is None
                else list(phrase_indices)
            )
        )
        self.selected_index = 0 if self.phrase_indices else None
        self.selection_anchor_index = self.selected_index
        self.selected_indices = (
            {self.selected_index} if self.selected_index is not None else set()
        )
        # Typing only changes the query. Enter submits it and enables backward
        # navigation; each submitted search starts after the selected row.
        self.find_active = False
        self.find_search_start_index: int | None = None
        self.find_query_submitted = False
        self.find_match_index: int | None = None
        self.pinned_status = _StatusContent()
        self.selected_status = _StatusContent(right=self.selection_status_text)
        self.toast_status = _StatusContent()
        self.toast_timer: Timer | None = None
        # View position to restore when content is installed, and the one
        # captured when the editor exits.
        self.view_anchor: EditorViewAnchor | None = None
        self.exit_view_anchor: EditorViewAnchor | None = None
        self.configure()

    def configure(self) -> None:
        """Configure Textual before the full-screen interface starts."""
        self.theme = "ansi-dark"

    @property
    def has_changes(self) -> bool:
        """Whether a concrete editor has staged a data mutation."""
        return False

    def format_line(self, index: int) -> VisualType:
        """Format a visible row; concrete editors must implement this hook."""
        raise NotImplementedError

    def format_section_list_item(self, text: str, index: int) -> HangingIndentText:
        """Format a structural section row using the shared list presentation."""
        style = f"{STYLE_DIM} reverse" if index == self.find_match_index else ""
        # Rich's line-height measurement doesn't count a final empty line, so
        # two trailing newlines are needed to render one.
        return HangingIndentText.from_ansi(
            f"\n{Ansi.RESET}{text}\n\n",
            content_start=0,
            max_lines=3,
            style=style,
        )

    def initialize_content(self) -> Iterable[int]:
        """Prepare deferred backing state and return the final visible indices."""
        raise NotImplementedError

    # Set while an in-app modal session (e.g. the quick-generation modal) owns
    # the screen. The app-level priority bindings (find, select all, ...) are
    # resolved before the modal sees a key, so they are disabled meanwhile.
    modal_session_active: bool = False

    _PRIORITY_EDITOR_ACTIONS: ClassVar[frozenset[str]] = frozenset(
        {"open_find", "select_all", "find_previous"}
    )

    def check_action(
        self, action: str, parameters: tuple[object, ...]
    ) -> bool | None:
        """Disable the editor's priority bindings while a modal session runs."""
        if self.modal_session_active and action in self._PRIORITY_EDITOR_ACTIONS:
            return False
        return True

    def initial_selected_phrase_index(self) -> int | None:
        """Return the phrase to select when deferred content is first installed."""
        return None

    def on_content_loaded(self) -> None:
        """Run subclass work after deferred content has been installed."""

    def load_content(self) -> None:
        """Initialize deferred content once and install every visible row."""
        if self.content_initialized:
            return
        phrase_indices = list(self.initialize_content())
        self.content_initialized = True
        self.update_empty_state_text(self.empty_state_text)
        # Install the mapping first so the anchor can be resolved against rows.
        self.phrase_indices = phrase_indices
        anchor_rows = self.resolve_view_anchor_rows()
        self.replace_phrase_indices(
            phrase_indices,
            (
                phrase_indices[anchor_rows[1]]
                if anchor_rows is not None
                else self.initial_selected_phrase_index()
            ),
        )
        if anchor_rows is not None:
            self.call_after_refresh(self.scroll_view_to_row, anchor_rows[0])
        self.on_content_loaded()

    def content_line_text(self, item_index: int) -> str:
        """Return a content row's text, used to recognize its line across sessions.

        Editors which display staged text override this so a captured anchor
        reflects what was on screen.
        """
        line_index = self.content_line_index(item_index)
        if line_index is None:
            return ""
        return self.project_line_text(line_index)

    def project_line_text(self, line_index: int) -> str:
        """Return the Project's current text for one line."""
        return self.project.phrase_groups[line_index].presentable_text

    def content_row_at_or_after(self, row: int) -> tuple[int, int] | None:
        """Return the first visible (row, content line) at or below a row."""
        for index in range(max(row, 0), len(self.phrase_indices)):
            line_index = self.content_line_index(self.phrase_indices[index])
            if line_index is not None:
                return index, line_index
        return None

    def visible_row_for_line(self, line_index: int) -> int | None:
        """Return the visible row showing a content line, else the nearest after it.

        Falls back to the last content row when every visible line precedes
        it (eg, the line is filtered out or the line count shrank).
        """
        last_content_row: int | None = None
        for row, item_index in enumerate(self.phrase_indices):
            row_line_index = self.content_line_index(item_index)
            if row_line_index is None:
                continue
            if row_line_index >= line_index:
                return row
            last_content_row = row
        return last_content_row

    def capture_view_anchor(self) -> EditorViewAnchor | None:
        """Describe the current view position in Project line terms."""
        if not self.content_initialized or not self.phrase_indices:
            return None
        option_lists = self.query("#line-list")
        if not option_lists:
            return None
        option_list = option_lists.first(NonWrappingOptionList)
        lines = option_list._lines
        scroll_y = round(option_list.scroll_offset.y)
        top_row = lines[scroll_y][0] if 0 <= scroll_y < len(lines) else 0
        top = self.content_row_at_or_after(top_row)
        if top is None:
            return None
        top_content_row, top_line = top
        # A highlight scrolled entirely out of view (eg, with the mouse) isn't
        # recorded, so the view rather than the highlight is restored.
        highlighted = (
            self.content_row_at_or_after(self.selected_index)
            if self.selected_index is not None
            and self.is_row_in_view(option_list, self.selected_index)
            else None
        )
        return EditorViewAnchor(
            top_line=top_line,
            top_line_text=self.content_line_text(self.phrase_indices[top_content_row]),
            top_leading_rows=top_content_row - top_row,
            highlighted_line=highlighted[1] if highlighted else None,
            highlighted_line_text=(
                self.content_line_text(self.phrase_indices[highlighted[0]])
                if highlighted
                else ""
            ),
        )

    @staticmethod
    def is_row_in_view(option_list: NonWrappingOptionList, row: int) -> bool:
        """Whether any part of a row is within the list's viewport."""
        row_y = option_list._index_to_line.get(row)
        if row_y is None:
            return False
        row_height = option_list._heights.get(row, 1)
        view_top = round(option_list.scroll_offset.y)
        view_bottom = view_top + option_list.scrollable_content_region.height
        return row_y < view_bottom and row_y + row_height > view_top

    def resolve_anchor_row(self, line_index: int, text: str) -> int | None:
        """Map a stored line onto the closest visible row."""
        resolved_line = resolve_anchor_line(
            line_index,
            text,
            len(self.project.phrase_groups),
            self.project_line_text,
        )
        if resolved_line is None:
            return None
        return self.visible_row_for_line(resolved_line)

    def resolve_view_anchor_rows(self) -> tuple[int, int] | None:
        """Return the (top row, highlighted row) restoring ``view_anchor``, if any.

        Only deferred content (see ``load_content``) restores an anchor.
        """
        anchor = self.view_anchor
        if anchor is None or not self.phrase_indices:
            return None
        top_content_row = self.resolve_anchor_row(anchor.top_line, anchor.top_line_text)
        if top_content_row is None:
            return None
        top_row = top_content_row
        # Re-include structural rows (eg, a section heading) which were above
        # the top content line, when they're still there.
        leading_rows = 0
        while (
            leading_rows < anchor.top_leading_rows
            and top_row > 0
            and self.content_line_index(self.phrase_indices[top_row - 1]) is None
        ):
            top_row -= 1
            leading_rows += 1
        highlighted_row = (
            self.resolve_anchor_row(anchor.highlighted_line, anchor.highlighted_line_text)
            if anchor.highlighted_line is not None
            else None
        )
        return (
            top_row,
            top_content_row if highlighted_row is None else highlighted_row,
        )

    def scroll_view_to_row(self, top_row: int) -> None:
        """Put a row at the top of the list, then ensure the highlight is shown.

        The highlight takes precedence: when it isn't fully visible from the
        stored top row (eg, the original top row was partly scrolled off),
        the list scrolls only as far as needed to reveal it.
        """
        option_list = self.query_one("#line-list", NonWrappingOptionList)
        top_y = option_list._index_to_line.get(top_row)
        if top_y is None:
            return
        option_list.scroll_to(y=top_y, animate=False, immediate=True)
        option_list.scroll_to_highlight()

    def exit(
        self,
        result: "EditorClosed | EditorResultT | None" = None,
        return_code: int = 0,
        message: RenderableType | None = None,
    ) -> None:
        """Record the view position while the list is still mounted, then exit."""
        try:
            self.exit_view_anchor = self.capture_view_anchor()
        except Exception:
            # Position memory is a convenience; it must never block an exit
            # (which may follow a completed save).
            self.exit_view_anchor = None
        super().exit(result, return_code, message)

    def format_line_number(self, line_number: int) -> str:
        """Format a user-facing one-based line number as displayed (e.g. "00001")."""
        return f"{line_number:05d}"

    def line_number_text(self, item_index: int) -> str | None:
        """Return the row's displayed line-number text, or None for structural rows."""
        line_index = self.content_line_index(item_index)
        if line_index is None:
            return None
        return self.format_line_number(line_index + 1)

    def find_text_strings(self, item_index: int) -> Sequence[str]:
        """Return the strings a find query is tested against for one visible row.

        Each string is tested independently: a row matches when the folded
        query is a substring of any of them. Keep distinct fields (content,
        metadata) as separate entries rather than joining them, and prefer
        short strings derived from live state over cached copies. Rows which
        display a line number expose its displayed text as the first entry.
        """
        strings: list[str] = []
        if (line_number_text := self.line_number_text(item_index)) is not None:
            strings.append(line_number_text)
        strings.append(self.project.phrase_groups[item_index].presentable_text)
        return strings

    def content_line_index(self, item_index: int) -> int | None:
        """Map a backing item to its actionable Project line, if it has one.

        Structural rows such as section headings override this hook to return
        ``None``. The base then excludes those rows from line counts, inactive
        selection styling, manual selection, and content mutations.
        """
        return item_index

    def highlighted_content_line_index(self) -> int | None:
        """Return the highlighted actionable Project line, if any."""
        if self.selected_index is None:
            return None
        return self.content_line_index(self.phrase_indices[self.selected_index])

    def selected_content_line_indices(self) -> set[int]:
        """Return actionable Project lines represented by the current selection."""
        return {
            content_line_index
            for visible_index in self.selected_indices
            if (
                content_line_index := self.content_line_index(
                    self.phrase_indices[visible_index]
                )
            )
            is not None
        }

    def make_confirmation_dialog(self) -> SaveChangesDialog:
        """Build the dialog shown before concrete staged changes are committed."""
        return SaveChangesDialog()

    def commit_changes_and_exit(self) -> None:
        """Commit concrete staged changes; concrete editors must implement this."""
        raise NotImplementedError

    def compose_side_panel(self) -> ComposeResult:
        """Yield optional panel widgets without coupling the shell to their types."""
        yield from ()

    def compose_content_top(self) -> ComposeResult:
        """Yield optional widgets above the shared list within the content column."""
        yield from ()

    def compose_content_bottom_panel(self) -> ComposeResult:
        """Yield optional widgets below the shared list within the content column."""
        yield from ()

    def compose_content_main(self) -> Vertical:
        """Build the optional top widgets, shared list, empty-state pane, and bottom panel."""
        return Vertical(
            *self.compose_content_top(),
            NonWrappingOptionList(
                *(
                    Option(self.format_line(index), id=self.option_id(index))
                    for index in range(len(self.phrase_indices))
                ),
                id="line-list",
                markup=False,
                compact=True,
                collapse_selection=self.collapse_current_selection,
                multi_select_enabled=self.multi_select_enabled,
            ),
            Static(
                (
                    self.empty_state_text
                    if self.content_initialized
                    else self.loading_state_text or self.empty_state_text
                ),
                id="empty-state",
                markup=False,
            ),
            *self.compose_content_bottom_panel(),
            id="content-main",
        )

    def compose(self) -> ComposeResult:
        header = Vertical(
            *(
                Static(
                    Text.from_ansi(f"{Ansi.RESET}{line}"),
                    id=f"header-line-{index}",
                    classes="header-line",
                    markup=False,
                )
                for index, line in enumerate(self.header_lines)
            ),
            id="header",
        )
        header.styles.height = len(self.header_lines)
        yield header
        yield Rule(id="header-divider")
        content_children: list[Widget] = [self.compose_content_main()]
        if self.side_panel_enabled:
            content_children.extend(
                (
                    Rule(orientation="vertical", id="side-panel-divider"),
                    Vertical(*self.compose_side_panel(), id="side-panel"),
                )
            )
        yield Horizontal(*content_children, id="content-shell")
        yield Horizontal(
            Static(self.status_content.left, id="status-left", markup=False),
            Static(self.status_content.right, id="status-right", markup=False),
            id="status-bar",
            classes=f"status-{self.status_mode}",
        )
        yield Horizontal(
            Static(self.find_label_text, id="find-label", markup=False),
            Input(id="find-input", compact=True, select_on_focus=False),
            Static("", id="find-result", markup=False),
            id="find-bar",
        )

    @property
    def find_label_text(self) -> str:
        return "Search text: "

    def on_mount(self) -> None:
        self.sync_empty_state()
        self.update_inactive_selection_style()
        if not self.content_initialized:
            self.call_after_refresh(self.load_content)

    def sync_empty_state(self) -> None:
        """Show either the selectable list or its non-selectable empty state."""
        option_list = self.query_one("#line-list", OptionList)
        empty_state = self.query_one("#empty-state", Static)
        has_items = bool(self.phrase_indices)
        option_list.display = has_items
        empty_state.display = not has_items
        if has_items:
            option_list.focus()
        elif option_list.has_focus:
            self.set_focus(None)

    def update_empty_state_text(self, text: str) -> None:
        """Replace the fallback copy, including in an already-mounted view."""
        self.empty_state_text = text
        if self.is_running:
            self.query_one("#empty-state", Static).update(text)

    def update_header(self, lines: list[str]) -> None:
        """Replace the fixed-height header, truncating overflow and clearing gaps."""
        header_height = len(self.header_lines)
        self.header_lines = [
            *lines[:header_height],
            *("" for _ in range(header_height - len(lines))),
        ]
        if self.is_mounted:
            for index, line in enumerate(self.header_lines):
                self.query_one(f"#header-line-{index}", Static).update(
                    Text.from_ansi(f"{Ansi.RESET}{line}")
                )

    @property
    def selection_status_text(self) -> str:
        """Describe selected content lines, excluding structural rows."""
        selection_count = sum(
            self.content_line_index(self.phrase_indices[index]) is not None
            for index in self.selected_indices
        )
        if selection_count < 2:
            return ""
        return f"{selection_count} lines selected"

    @property
    def status_mode(self) -> str:
        """Return the highest-priority active status layer."""
        if self.toast_timer is not None:
            return "toast"
        if self.selected_status.left or self.selected_status.right:
            return "selected"
        return "pinned"

    @property
    def status_content(self) -> _StatusContent:
        """Return both sides of the highest-priority active status layer."""
        if self.toast_timer is not None:
            return self.toast_status
        if self.selected_status.left or self.selected_status.right:
            return self.selected_status
        return self.pinned_status

    def update_status_line(self) -> None:
        """Render both sides of the current status layer when mounted."""
        if not self.is_running:
            return
        status_bars = self.query("#status-bar")
        if not status_bars:
            return
        status_content = self.status_content
        status_bar = status_bars.first(Horizontal)
        status_bar.query_one("#status-left", Static).update(status_content.left)
        status_bar.query_one("#status-right", Static).update(status_content.right)
        status_bar.set_classes(f"status-{self.status_mode}")

    def set_pinned_status(
        self,
        *,
        left: str | None = None,
        right: str | None = None,
    ) -> None:
        """Update either side of the pinned (lowest-priority) status mode."""
        self.pinned_status = self.pinned_status.updated(left=left, right=right)
        self.update_status_line()

    def set_selected_status(
        self,
        *,
        left: str | None = None,
        right: str | None = None,
    ) -> None:
        """Update either side of the selected status mode."""
        self.selected_status = self.selected_status.updated(left=left, right=right)
        self.update_status_line()

    def update_selection_status(self) -> None:
        """Format the current selection into the selected mode's right side."""
        self.set_selected_status(right=self.selection_status_text)

    def show_status_toast(self, *, left: str = "", right: str = "") -> None:
        """Show a two-sided status toast for 1.5 seconds, restarting its timer."""
        if self.toast_timer is not None:
            self.toast_timer.stop()
        self.toast_status = _StatusContent(left=left, right=right)
        self.toast_timer = self.set_timer(
            TOAST_DURATION_SECONDS,
            self.clear_status_toast,
            name="clear-status-toast",
        )
        self.update_status_line()

    def clear_status_toast(self) -> None:
        """Clear toast feedback and reveal the selected or pinned status mode."""
        self.toast_status = _StatusContent()
        self.toast_timer = None
        self.update_status_line()

    def option_id(self, index: int) -> str:
        return f"line-{index}"

    def refresh_line(self, index: int, *, reflow: bool = True) -> None:
        """Refresh one visible option from its backing data.

        Pass reflow=False when the change is style-only and cannot alter row
        heights, to avoid rebuilding geometry for the full option list.
        """
        self.refresh_lines([index], reflow=reflow)

    def refresh_lines(self, indices: Iterable[int], *, reflow: bool = True) -> None:
        """Refresh several options while invalidating list caches only once."""
        option_list = self.query_one("#line-list", NonWrappingOptionList)
        option_list.replace_option_prompts(
            ((index, self.format_line(index)) for index in indices),
            reflow=reflow,
        )

    def update_inactive_selection_style(self) -> None:
        """Style inactive content lines while leaving structural rows unchanged."""
        inactive_indices = self.selected_indices - (
            {self.selected_index} if self.selected_index is not None else set()
        )
        selectable_inactive_indices = {
            index
            for index in inactive_indices
            if self.content_line_index(self.phrase_indices[index]) is not None
        }
        option_lists = self.query("#line-list")
        if option_lists:
            option_lists.first(NonWrappingOptionList).set_inactive_selection_indices(
                selectable_inactive_indices
            )

    def replace_selection(
        self,
        anchor_index: int,
        target_index: int,
    ) -> None:
        """Select the contiguous inclusive range between an anchor and target."""
        first_index = min(anchor_index, target_index)
        last_index = max(anchor_index, target_index)
        new_selected_indices = set(range(first_index, last_index + 1))
        self.selection_anchor_index = anchor_index
        self.selected_indices = new_selected_indices
        self.update_inactive_selection_style()
        self.update_selection_status()

    def collapse_selection(self, index: int) -> None:
        """Select only one index and make it the anchor for future extension."""
        self.replace_selection(index, index)

    def collapse_current_selection(self) -> None:
        """Collapse selection to the current highlight, including at list edges."""
        if self.selected_index is not None:
            self.collapse_selection(self.selected_index)

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        """Move or extend selection to the newly highlighted row."""
        self.selected_index = event.option_index
        option_list = self.query_one("#line-list", NonWrappingOptionList)
        if (
            self.multi_select_enabled
            and option_list.extend_selection
            and self.selection_anchor_index is not None
        ):
            self.replace_selection(
                self.selection_anchor_index,
                self.selected_index,
            )
        else:
            self.replace_selection(
                self.selected_index,
                self.selected_index,
            )

    def action_quit_editor(self) -> None:
        if self.find_active:
            self.close_find()
            return
        self.request_exit()

    def action_open_find(self) -> None:
        """Open find at the current row, retaining and selecting its query."""
        # Guard against opening find while a concrete editor is mid-edit (e.g.
        # TextEditor's in-place line editing). This binding is registered with
        # priority=True, so it is resolved by the App before a subclass's
        # on_key handler ever sees the key event - a local prevent_default()
        # there is not enough to stop it.
        if getattr(self, "is_editing", False):
            return
        find_input = self.query_one("#find-input", Input)
        if not self.find_active:
            self.find_active = True
            self.find_search_start_index = self.selected_index
            self.find_query_submitted = False
            status_bar = self.query_one("#status-bar", Horizontal)
            status_bar.display = False
            for child in status_bar.children:
                child.display = False
            self.query_one("#find-bar", Horizontal).display = True
            self.query_one("#find-result", Static).update("")
        find_input.focus()
        find_input.select_all()

    def close_find(self) -> None:
        """Hide the find bar and return keyboard control to the content list."""
        if not self.find_active:
            return
        previous_match_index = self.find_match_index
        self.find_match_index = None
        self.find_active = False
        self.query_one("#find-bar", Horizontal).display = False
        status_bar = self.query_one("#status-bar", Horizontal)
        status_bar.display = True
        for child in status_bar.children:
            child.display = True
        self.query_one("#line-list", OptionList).focus()
        if previous_match_index is not None:
            self.refresh_line(previous_match_index, reflow=False)

    def find_relative_match(
        self, match_indices: list[int], direction: int
    ) -> int | None:
        """Find a match in one direction from the current search start."""
        if not match_indices:
            return None
        phrase_count = len(self.phrase_indices)
        search_start = self.find_search_start_index
        if search_start is None or not 0 <= search_start < phrase_count:
            return match_indices[0]
        match_index_set = set(match_indices)
        indices = (
            (search_start + (direction * offset)) % phrase_count
            for offset in range(1, phrase_count + 1)
        )
        return next((index for index in indices if index in match_index_set), None)

    def find_match_indices(self, query: str) -> list[int]:
        """Return visible rows containing a case/typography-insensitive query.

        A row matches when the normalized query is a substring of any of the
        row's normalized ``find_text_strings`` (content and metadata fields).
        """
        if not query:
            return []
        folded_query = normalize_find_text(query)
        return [
            index
            for index, item_index in enumerate(self.phrase_indices)
            if any(
                folded_query in normalize_find_text(text)
                for text in self.find_text_strings(item_index)
            )
        ]

    def on_input_changed(self, event: Input.Changed) -> None:
        """Clear stale match feedback without moving the line selection."""
        if event.input.id == "find-input" and self.find_active:
            self.find_query_submitted = False
            previous_match_index = self.find_match_index
            self.find_match_index = None
            self.query_one("#find-result", Static).update("")
            if previous_match_index is not None:
                self.refresh_line(previous_match_index, reflow=False)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Advance to the next match while retaining find focus."""
        if event.input.id != "find-input" or not self.find_active:
            return
        self.find_query_submitted = True
        self.advance_find(event.value, 1)

    def action_find_previous(self) -> None:
        """Move backward after the current query has been submitted."""
        if not self.find_active or not self.find_query_submitted:
            return
        self.advance_find(self.query_one("#find-input", Input).value, -1)

    def show_find_match(
        self, match_index: int, match_number: int, match_count: int
    ) -> None:
        """Select and present one find result while retaining input focus."""
        previous_match_index = self.find_match_index
        self.find_match_index = match_index
        self.query_one("#line-list", OptionList).highlighted = match_index
        if previous_match_index is not None and previous_match_index != match_index:
            self.refresh_lines(
                [previous_match_index, match_index], reflow=False
            )
        else:
            self.refresh_line(match_index, reflow=False)
        self.query_one("#find-result", Static).update(
            f"{match_number} of {match_count}"
        )

    def advance_find(self, query: str, direction: int) -> None:
        """Advance through matches and update right-aligned feedback."""
        match_indices = self.find_match_indices(query)
        if not match_indices:
            self.query_one("#find-result", Static).update("No matches")
            return
        self.find_search_start_index = self.selected_index
        match_index = self.find_relative_match(match_indices, direction)
        if match_index is not None:
            match_number = match_indices.index(match_index) + 1
            self.show_find_match(match_index, match_number, len(match_indices))

    def on_input_blurred(self, event: Input.Blurred) -> None:
        if event.input.id == "find-input":
            self.close_find()

    def on_click(self, event: events.Click) -> None:
        """Dismiss find mode for clicks anywhere outside its text input."""
        if self.find_active and event.widget is not self.query_one(
            "#find-input", Input
        ):
            self.close_find()

    def action_select_all(self) -> None:
        """Select every visible row while retaining the current row as anchor."""
        if getattr(self, "is_editing", False):
            return  # prevents ctrl+a from selecting all segments outside the TextArea
        if self.find_active:
            self.query_one("#find-input", Input).select_all()
            return
        if not self.multi_select_enabled:
            return
        if self.selected_index is None:
            return
        new_selected_indices = set(range(len(self.phrase_indices)))
        self.selection_anchor_index = self.selected_index
        self.selected_indices = new_selected_indices
        self.update_inactive_selection_style()
        self.update_selection_status()

    def manual_selection_line_count(self) -> int:
        """Return the number of one-based lines accepted by manual selection."""
        return len(self.project.phrase_groups)

    def manual_selection_line_index(self, item_index: int) -> int | None:
        """Map one backing item to its zero-based manual line, if selectable."""
        return self.content_line_index(item_index)

    def action_show_manual_selection(self) -> None:
        """Show the manual line-selection dialog for the concrete editor."""
        if (
            not self.multi_select_enabled
            or not self.content_initialized
            or self.find_active
        ):
            return
        line_count = self.manual_selection_line_count()
        if line_count <= 0:
            return
        self.push_screen(
            ManualSelectionDialog(line_count),
            self.handle_manual_selection,
        )

    def handle_manual_selection(self, line_indices: set[int] | None) -> None:
        """Select visible rows mapped to the entered editor line numbers."""
        if line_indices is None:
            return
        matching_rows = [
            (visible_index, manual_line_index)
            for visible_index, item_index in enumerate(self.phrase_indices)
            if (manual_line_index := self.manual_selection_line_index(item_index))
            is not None
            and manual_line_index in line_indices
        ]
        if not matching_rows:
            return

        highest_visible_index = max(matching_rows, key=lambda row: row[1])[0]
        self.apply_selection(
            {visible_index for visible_index, _ in matching_rows},
            highest_visible_index,
        )
        count = len(matching_rows)
        line_noun = "line" if count == 1 else "lines"
        self.show_status_toast(left=f"Selected {count} {line_noun}")

    def apply_selection(self, selected_indices: set[int], highlighted_index: int) -> None:
        """Replace the selection with rows chosen by an operation (not by
        cursor navigation), highlighting and anchoring ``highlighted_index``.

        The highlighted row is treated as the end of the selection: the view
        favors keeping earlier selected rows visible above it (see
        ``NonWrappingOptionList.highlight_selection_end``).
        """
        selected_indices = selected_indices | {highlighted_index}
        option_list = self.query_one("#line-list", NonWrappingOptionList)
        with option_list.prevent(OptionList.OptionHighlighted):
            option_list.highlight_selection_end(
                highlighted_index, min(selected_indices)
            )
        self.selected_index = highlighted_index
        self.selection_anchor_index = highlighted_index
        self.selected_indices = selected_indices
        self.update_inactive_selection_style()
        self.update_selection_status()

    def mutate_selected_items(
        self,
        mutator: SelectedItemMutator,
        *,
        reflow: bool = True,
    ) -> list[int]:
        """Mutate selected content lines, excluding all structural rows."""
        if self.find_active or not self.selected_indices:
            return []
        selected_content_items = [
            (index, content_line_index)
            for index in sorted(self.selected_indices)
            if (
                content_line_index := self.content_line_index(
                    self.phrase_indices[index]
                )
            )
            is not None
        ]
        if not selected_content_items:
            return []
        changed_indices: list[int] = []
        for index, content_line_index in selected_content_items:
            if mutator(index, content_line_index):
                changed_indices.append(index)
        self.refresh_lines(changed_indices, reflow=reflow)
        self.collapse_current_selection()
        return changed_indices

    def replace_phrase_indices(
        self,
        phrase_indices: Iterable[int],
        selected_phrase_index: int | None = None,
        reconcile_items: Iterable[OptionReconcileItem] | None = None,
    ) -> None:
        """Replace the visible Project mapping and rebuild the option list."""
        self.phrase_indices = list(phrase_indices)
        if selected_phrase_index in self.phrase_indices:
            self.selected_index = self.phrase_indices.index(selected_phrase_index)
        else:
            self.selected_index = 0 if self.phrase_indices else None
        self.selection_anchor_index = self.selected_index
        self.selected_indices = (
            {self.selected_index} if self.selected_index is not None else set()
        )
        self.find_match_index = None

        if not self.is_running:
            return

        option_list = self.query_one("#line-list", NonWrappingOptionList)
        if reconcile_items is None:
            option_list.set_options(
                Option(self.format_line(index), id=self.option_id(index))
                for index in range(len(self.phrase_indices))
            )
        else:
            option_list.reconcile_options(reconcile_items)
        option_list.highlighted = self.selected_index
        self.sync_empty_state()
        self.update_inactive_selection_style()
        self.update_selection_status()

    def should_confirm_exit(self) -> bool:
        """Whether exiting requires a decision from the confirmation dialog."""
        return self.has_changes

    def exit_without_confirmation(self) -> None:
        """Complete an exit which does not require a confirmation dialog."""
        self.exit(EditorClosed())

    def confirm_exit(self) -> None:
        """Complete an exit explicitly confirmed by the user."""
        self.commit_changes_and_exit()

    def discard_exit(self) -> None:
        """Complete an exit after the user declines to commit changes."""
        self.exit(EditorClosed())

    def cancel_exit(self) -> None:
        """Handle cancellation of the exit dialog while keeping the editor open."""

    def request_exit(self) -> None:
        """Apply concrete exit policy, prompting for a decision when required."""
        if not self.should_confirm_exit():
            self.exit_without_confirmation()
            return
        self.push_screen(self.make_confirmation_dialog(), self.handle_exit_decision)

    def handle_exit_decision(self, decision: ExitDecision | None) -> None:
        """Dispatch a dialog result through the concrete editor's exit policy."""
        if decision == ExitDecision.CONFIRM:
            self.confirm_exit()
        elif decision == ExitDecision.DISCARD:
            self.discard_exit()
        elif decision == ExitDecision.CANCEL:
            self.cancel_exit()

    def action_ignore_ctrl_q(self) -> None:
        """Override Textual's built-in Ctrl+Q quit binding."""


def run_content_textual_app(
    app: ContentTextualApp[EditorResultT],
    view_anchors: EditorViewAnchors | None = None,
) -> ContentAppRunResult[EditorClosed | EditorResultT]:
    """Run one editor and translate Textual infrastructure into a typed result.

    When ``view_anchors`` is given, the editor reopens at its previous view
    position and its exit position is stored back, keyed per editor class.
    """
    if not can_textual():
        return ContentAppUnavailable(
            "The current terminal environment does not support full-screen editor"
        )

    view_anchor_key = type(app).__name__
    if view_anchors is not None:
        app.view_anchor = view_anchors.get(view_anchor_key)

    try:
        result = app.run(inline=False)
    except Exception as exception:
        return ContentAppFailed(f"{type(exception).__name__}: {exception}")

    if view_anchors is not None and app.exit_view_anchor is not None:
        view_anchors[view_anchor_key] = app.exit_view_anchor

    exception = app._exception
    if isinstance(exception, StylesheetError):
        return ContentAppStylesheetFailed("Couldn't load textual css")
    if exception is not None:
        return ContentAppFailed(f"{type(exception).__name__}: {exception}")
    if result is None:
        return ContentAppMissingResult(
            "Textual editor closed without returning a result"
        )
    return ContentAppCompleted(result)