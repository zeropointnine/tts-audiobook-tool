from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.widgets import Rule, Static
from textual.widgets import TextArea as BaseTextArea

from tts_audiobook_tool.app_support import app_text
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.constants import (
    COL_ACCENT,
    COL_DEFAULT,
    COL_DIM,
    COL_DIM_ITALICS,
    COL_ERROR,
)
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.project_text_edit_util import (
    ProjectTextEditUtil,
)
from tts_audiobook_tool.project_support.project_text_io_util import (
    ProjectTextIOUtil,
)
from tts_audiobook_tool.speaker_assign.attribution_invalidation import AttributionInvalidation
from tts_audiobook_tool.text_ops.text_edit_session import (
    PhraseGroupSplitPoint,
    TextEditMutationResult,
    TextEditSession,
)
from tts_audiobook_tool.textual.alert_dialog import AlertDialog
from tts_audiobook_tool.textual.book_title_dialog import BookTitleDialog
from tts_audiobook_tool.textual.content_textual_app import (
    ContentTextualApp,
    EditorSaveFailed,
    EditorSaved,
)
from tts_audiobook_tool.textual.phrase_group_split_dialog import (
    PhraseGroupSplitDialog,
)
from tts_audiobook_tool.textual.save_changes_dialog import SaveChangesDialog
from tts_audiobook_tool.textual.segmentation_info_dialog import (
    SegmentationInfoDialog,
)
from tts_audiobook_tool.textual.textual_shared import (
    HangingIndentText,
    NonWrappingOptionList,
    OptionReconcileItem,
    STYLE_DIM,
    dialog_marker,
    has_dialog_detection,
)
from tts_audiobook_tool.util import make_noun


_HEADER_LINES_DEFAULT = [
    f"{COL_ACCENT}View/edit text",
    f"{COL_DIM}- Navigation keys: [UP], [DOWN], [PAGE UP/DOWN], [HOME/END]  - [CTRL-F] Find text",
    f"{COL_DIM}- Select multiple lines: [SHIFT]+navigation keys  [CTRL-A] Select all  [M] Enter manually",
    f"{COL_DIM}- Press [{COL_ACCENT}X{COL_DIM}] Delete  [E] Edit  [S] Split  [I] Import info  [B] Book title",
    f"{COL_DIM}- Press [ESC] to finish",
]
@dataclass
class TextEditorPhraseGroupItem:
    """A staged phrase group and its one-based ordinal in the whole book."""

    phrase_group: PhraseGroup
    ordinal: int
    item_id: int = -1

    @property
    def searchable_text(self) -> str:
        return self.phrase_group.presentable_text


@dataclass
class TextEditorSectionItem:
    """A staged section which owns its editable phrase-group items."""

    ordinal: int
    section_count: int
    title: str
    phrase_group_items: list[TextEditorPhraseGroupItem]
    item_id: int = -1

    @property
    def display_text(self) -> str:
        title_text = f": {self.title}" if self.title else ""
        line_count = len(self.phrase_group_items)
        line_noun = "line" if line_count == 1 else "lines"
        return (
            f"Section {self.ordinal}/{self.section_count}{title_text} "
            f"({line_count} {line_noun})"
        )

    @property
    def searchable_text(self) -> str:
        return self.display_text


TextEditorListItem = TextEditorSectionItem | TextEditorPhraseGroupItem


class TextEditor(ContentTextualApp[EditorSaved | EditorSaveFailed]):

    CSS = ContentTextualApp.CSS + """
    TextArea .text-area--selection {
        color: $text;
        background: $accent 60%;
    }

    #edit-panel {
        display: none;
        height: 9;
        min-height: 9;
        max-height: 10;
        border: round #808080;
    }

    #edit-panel-title-row, #edit-panel-title, #edit-panel-word-count,
    #edit-panel-help, #edit-panel-sound-warning, #edit-panel-input-divider {
        height: 1;
    }

    #edit-panel-title, #edit-panel-word-count, #edit-panel-help,
    #edit-panel-sound-warning {
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    #edit-panel-sound-warning {
        display: none;
    }

    #edit-panel-title {
        width: auto;
    }

    #edit-panel-word-count {
        width: 1fr;
        text-align: right;
    }

    #edit-panel-input-divider {
        margin: 0;
        color: #808080;
    }

    #edit-area {
        height: 4;
        border: none;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        *ContentTextualApp.BINDINGS,
        Binding("x", "delete_phrase_groups", show=False),
        Binding("s", "split_phrase_group", show=False),
        Binding("e", "edit_current_line", show=False),
        Binding("i", "show_segmentation_info", show=False),
        Binding("b", "edit_book_title", show=False),
        Binding("escape", "cancel_edit", show=False, priority=True),
        Binding("enter", "confirm_edit", show=False, priority=True),
    ]

    def __init__(self, project: Project) -> None:
        self.project = project
        self.edit_session_or_none: TextEditSession | None = None
        self.section_items: list[TextEditorSectionItem] = []
        self.list_items: list[TextEditorListItem] = []
        # Fixed at load so the column doesn't vanish if every dialog line is deleted
        self.show_dialog_markers = False

        # State of manual line editing (in-place with TextArea).
        self.editor_widget: BaseTextArea | None = None
        self.is_editing = False
        self.editing_index: int | None = None
        self._edit_original_text: str | None = None

        super().__init__(
            project,
            list(_HEADER_LINES_DEFAULT),
            empty_state_text="No text lines",
            loading_state_text="...",
        )

    def compose_content_bottom_panel(self) -> ComposeResult:
        """Compose the persistent editor pane below the shared line list."""
        self.editor_widget = BaseTextArea(id="edit-area", theme="vscode_dark")
        yield Vertical(
            Horizontal(
                Static(
                    Text.from_ansi(f"{COL_ACCENT}Spot edit:"),
                    id="edit-panel-title",
                    markup=False,
                ),
                Static(
                    self.make_edit_word_count_text(0),
                    id="edit-panel-word-count",
                    markup=False,
                ),
                id="edit-panel-title-row",
            ),
            Static(
                Text.from_ansi(
                    f"{COL_DIM}Press [ENTER] to confirm  [ESC] to cancel"
                ),
                id="edit-panel-help",
                markup=False,
            ),
            Static("", id="edit-panel-sound-warning", markup=False),
            Rule(id="edit-panel-input-divider"),
            self.editor_widget,
            id="edit-panel",
        )

    def initialize_content(self) -> range:
        """Construct the complete editable row model after first draw."""
        if self.edit_session_or_none is not None:
            return range(len(self.list_items))
        edit_session = TextEditSession(self.project.book)
        section_items = self.make_section_items_from_session(edit_session)
        list_items = self.make_list_items(section_items)

        self.edit_session_or_none = edit_session
        self.show_dialog_markers = has_dialog_detection(
            self.project.book.segmentation_settings.dialog_segmentation,
            (phrase_group.is_dialog for phrase_group in self.project.book.phrase_groups),
        )
        self.section_items = section_items
        self.list_items = list_items
        return range(len(list_items))

    @property
    def edit_session(self) -> TextEditSession:
        """Return the loaded edit model to code which requires initialization."""
        edit_session = self.edit_session_or_none
        if edit_session is None:
            raise RuntimeError("Text editor has not finished loading")
        return edit_session

    @property
    def has_changes(self) -> bool:
        edit_session = self.edit_session_or_none
        return edit_session is not None and edit_session.has_changes

    @staticmethod
    def make_section_items(project: Project) -> list[TextEditorSectionItem]:
        """Build a detached hierarchy which can later support staged text edits."""
        return TextEditor.make_section_items_from_session(TextEditSession(project.book))

    @staticmethod
    def make_section_items_from_session(
        edit_session: TextEditSession,
    ) -> list[TextEditorSectionItem]:
        """Project canonical staged hierarchy into newly numbered UI items."""
        section_count = len(edit_session.sections)
        next_phrase_ordinal = 1
        section_items: list[TextEditorSectionItem] = []
        for section_ordinal, section in enumerate(edit_session.sections, start=1):
            phrase_group_items: list[TextEditorPhraseGroupItem] = []
            for phrase_group in section.phrase_groups:
                phrase_group_items.append(
                    TextEditorPhraseGroupItem(
                        phrase_group=phrase_group.phrase_group,
                        ordinal=next_phrase_ordinal,
                        item_id=phrase_group.item_id,
                    )
                )
                next_phrase_ordinal += 1
            section_items.append(
                TextEditorSectionItem(
                    ordinal=section_ordinal,
                    section_count=section_count,
                    title=section.title,
                    phrase_group_items=phrase_group_items,
                    item_id=section.item_id,
                )
            )
        return section_items

    @staticmethod
    def make_list_items(
        section_items: list[TextEditorSectionItem],
    ) -> list[TextEditorListItem]:
        """Project staged sections into the ordered rows shown by the editor."""
        if not any(section.phrase_group_items for section in section_items):
            return []
        show_sections = len(section_items) > 1
        list_items: list[TextEditorListItem] = []
        for section_item in section_items:
            if show_sections:
                list_items.append(section_item)
            list_items.extend(section_item.phrase_group_items)
        return list_items

    def format_line(self, index: int) -> HangingIndentText:
        """Format one row, styling selected/found/edited rows except headings."""
        item_index = self.phrase_indices[index]
        list_item = self.list_items[item_index]

        if isinstance(list_item, TextEditorSectionItem):
            return self.format_section_list_item(list_item.display_text, index)
        else:
            is_find_match = index == self.find_match_index
            is_being_edited = self.is_editing and index == self.editing_index
            if is_find_match:
                style = f"{STYLE_DIM} reverse"
            elif is_being_edited:
                style = "reverse"
            else:
                style = ""
            phrase_group = list_item.phrase_group
            if self.show_dialog_markers:
                dialog_column = f"{dialog_marker(phrase_group.is_dialog)}  "
            else:
                dialog_column = ""
            prefix_ansi = (
                f"{COL_DIM}{self.format_line_number(list_item.ordinal)}  "
                f"{COL_DEFAULT}{dialog_column}"
            )
            ansi_text = f"{prefix_ansi}{COL_DEFAULT}{phrase_group.presentable_text_lf_ansi}"
            return HangingIndentText.from_ansi(
                ansi_text=ansi_text,
                content_start=len(prefix_ansi),
                max_lines=3,
                style=style,
            )

    def find_text_strings(self, item_index: int) -> Sequence[str]:
        """Return searchable text from the staged row rather than the Project."""
        item = self.list_items[item_index]
        if isinstance(item, TextEditorSectionItem):
            return [item.searchable_text]
        return [self.format_line_number(item.ordinal), item.searchable_text]

    def option_id(self, index: int) -> str:
        """Use staged identities so options can survive structural mutations."""
        return self.stable_option_id(self.list_items[self.phrase_indices[index]])

    def content_line_index(self, item_index: int) -> int | None:
        """Map staged phrase rows by current ordinal, excluding section rows."""
        item = self.list_items[item_index]
        if isinstance(item, TextEditorSectionItem):
            return None
        return item.ordinal - 1

    def content_line_text(self, item_index: int) -> str:
        """Use staged text, which may differ from the Project after a discard."""
        item = self.list_items[item_index]
        if isinstance(item, TextEditorSectionItem):
            return ""
        return item.phrase_group.presentable_text

    def manual_selection_line_count(self) -> int:
        """Return the number of currently staged phrase-group lines."""
        return sum(
            isinstance(item, TextEditorPhraseGroupItem) for item in self.list_items
        )

    def apply_mutation_result(self, result: TextEditMutationResult) -> None:
        """Rebuild all derived rows and focus the mutation's surviving target."""
        edit_session = self.edit_session_or_none
        if not result.changed or edit_session is None:
            return
        old_items_by_id = {
            self.stable_option_id(item): item for item in self.list_items
        }
        self.section_items = self.make_section_items_from_session(edit_session)
        self.list_items = self.make_list_items(self.section_items)
        selected_visible_index = next(
            (
                index
                for index, item in enumerate(self.list_items)
                if (
                    isinstance(item, TextEditorPhraseGroupItem)
                    and item.item_id == result.focus_item_id
                )
            ),
            0 if self.list_items else None,
        )
        # Reconciliation formats against the new projection before the shared
        # replacement helper installs its final selection state.
        self.phrase_indices = list(range(len(self.list_items)))
        self.replace_phrase_indices(
            self.phrase_indices,
            selected_visible_index,
            self.make_mutation_reconcile_items(old_items_by_id),
        )

    @staticmethod
    def stable_option_id(item: TextEditorListItem) -> str:
        """Return an option identity which survives ordinal and position changes."""
        item_kind = (
            "section" if isinstance(item, TextEditorSectionItem) else "phrase"
        )
        return f"text-{item_kind}-{item.item_id}"

    def make_mutation_reconcile_items(
        self,
        old_items_by_id: dict[str, TextEditorListItem],
    ) -> list[OptionReconcileItem]:
        """Describe changed prompts without reformatting unaffected editor rows."""
        items: list[OptionReconcileItem] = []
        for index, item in enumerate(self.list_items):
            option_id = self.stable_option_id(item)
            old_item = old_items_by_id.get(option_id)
            prompt_changed = old_item is None
            reflow = old_item is None
            if isinstance(item, TextEditorSectionItem):
                if not isinstance(old_item, TextEditorSectionItem):
                    prompt_changed = True
                    reflow = True
                elif item.display_text != old_item.display_text:
                    prompt_changed = True
                    reflow = True
            elif not isinstance(old_item, TextEditorPhraseGroupItem):
                prompt_changed = True
                reflow = True
            else:
                if item.phrase_group is not old_item.phrase_group:
                    prompt_changed = True
                    reflow = True
                elif item.ordinal != old_item.ordinal:
                    prompt_changed = True

            items.append(
                (
                    option_id,
                    self.format_line(index) if prompt_changed else None,
                    reflow,
                )
            )
        return items

    # ---------------------------------------------------
    # Manual line editing (in-place, with TextArea)
    # ---------------------------------------------------

    def get_edit_word_count(self) -> int:
        """Count editor words, or 0 when the text isn't vocalizable.

        A PhraseGroup must be vocalizable to be legal, so text with no
        letter/number content reports 0 words and is rejected until it gains
        vocalizable content. Vocalizable text uses the same counting convention
        as ``Phrase.num_words``.
        """
        editor_widget = self.editor_widget
        text = editor_widget.text if editor_widget else ""
        if not app_text.is_vocalizable(text):
            return 0
        return app_text.get_word_count(text)

    def is_edit_word_count_valid(self, word_count: int) -> bool:
        """Return whether edited text satisfies the book's segmentation limit."""
        max_words = self.project.book.segmentation_settings.max_words_per_segment
        return 0 < word_count <= max_words

    def make_edit_word_count_text(self, word_count: int) -> Text:
        """Format the live word count, highlighting an invalid current count."""
        count_color = (
            COL_DIM if self.is_edit_word_count_valid(word_count) else COL_ERROR
        )
        max_words = self.project.book.segmentation_settings.max_words_per_segment
        return Text.from_ansi(
            f"{COL_DIM}Words: {count_color}{word_count}{COL_DIM}/{max_words}"
        )

    def refresh_edit_word_count(self) -> int:
        """Refresh the live editor count and return its current value."""
        word_count = self.get_edit_word_count()
        self.query_one("#edit-panel-word-count", Static).update(
            self.make_edit_word_count_text(word_count)
        )
        return word_count

    def on_text_area_changed(self, event: BaseTextArea.Changed) -> None:
        """Refresh validation feedback whenever the spot-edit text changes."""
        if event.text_area is self.editor_widget:
            self.refresh_edit_word_count()

    def update_edit_sound_warning(self, original_index: int) -> None:
        """Show whether editing this generated line will invalidate its audio."""
        warning = self.query_one("#edit-panel-sound-warning", Static)
        has_sound_segment = bool(
            self.project.sound_segments.get_filenames_for(original_index)
        )
        if has_sound_segment:
            already_edited = original_index in self.edit_session.edited_original_indices
            message = (
                "This line has a sound segment which will be deleted because it has "
                "been edited"
                if already_edited
                else "This line has a sound segment which will be deleted if edited"
            )
            warning.update(Text.from_ansi(f"{COL_DIM_ITALICS}{message}"))
        else:
            warning.update("")
        warning.display = has_sound_segment
        self.query_one("#edit-panel", Vertical).styles.height = (
            10 if has_sound_segment else 9
        )

    def action_edit_current_line(self) -> None:
        """Open a TextArea for editing the currently selected line."""
        if self.is_editing:
            return
        if self.selected_index is None:
            return
        if self.find_active:
            return

        item = self.list_items[self.phrase_indices[self.selected_index]]

        # Block editing of SectionItem
        if isinstance(item, TextEditorSectionItem):
            return

        item_id = item.item_id
        phrase_group = self.edit_session.get_phrase_group(item_id)
        if phrase_group is None:
            return

        original_text = phrase_group.phrase_group.text

        # Normalize \r\n / \r to \n before handing text to the TextArea widget.
        # Pure \n round-trips through TextArea unchanged, but a *mixed*
        # \r\n/\n string gets coalesced by the widget to all \r\n - so we
        # normalize here and keep this same normalized value as the baseline
        # for the change-detection comparison in action_confirm_edit, instead
        # of re-reading the raw (un-normalized) phrase_group.text there.
        original_text = app_text.normalize_line_terminators(original_text)
        self._edit_original_text = original_text

        editor_widget = self.editor_widget
        if editor_widget is None:
            return
        editor_widget.text = original_text
        self.refresh_edit_word_count()
        self.update_edit_sound_warning(phrase_group.original_index)
        self.query_one("#edit-panel", Vertical).display = True

        # Enter editing mode. Keep editing_index/selected_index untouched so
        # the line being edited remains the one visually selected/highlighted.
        self.is_editing = True
        self.editing_index = self.selected_index

        # Refresh the line to apply the "reverse" style to the edited line
        self.refresh_line(self.editing_index)

        # Disable the OptionList so it can't respond to clicks or keyboard
        # navigation while editing is in progress.
        option_list = self.query_one("#line-list", NonWrappingOptionList)
        option_list.disabled = True
        option_list.highlighted = self.selected_index

        # Focus the TextArea last, to make sure it (and not the OptionList)
        # ends up holding keyboard focus.
        editor_widget.focus()

        # Defer the scroll until after layout has been recalculated with the
        # newly shown edit panel taking up space, so the visible area used for
        # the scroll calculation is accurate.
        self.call_after_refresh(option_list.scroll_to_highlight, top=True)

    def action_confirm_edit(self) -> None:
        """Confirm the text edit by applying the changes to the edit session."""
        if self.editor_widget is None or self.editing_index is None:
            return

        try:
            self.query_one("#edit-area")
        except Exception:
            return

        edited_text = self.editor_widget.text

        # Reject empty or over-limit text, leaving the editor open so the user
        # can keep fixing it. The live counter is refreshed here so its error
        # state stays authoritative even if a Changed event was missed.
        word_count = self.get_edit_word_count()
        if not self.is_edit_word_count_valid(word_count):
            self.refresh_edit_word_count()
            return

        item = self.list_items[self.phrase_indices[self.editing_index]]
        if isinstance(item, TextEditorSectionItem):
            return

        item_id = item.item_id
        phrase_group = self.edit_session.get_phrase_group(item_id)
        if phrase_group is None:
            return

        # Use the same normalized baseline stored when the editor was opened,
        # instead of re-reading phrase_group.phrase_group.text raw - keeps
        # both sides of the comparison consistent with what the TextArea
        # widget can actually preserve unchanged.
        if self._edit_original_text is None:
            return
        original_text = self._edit_original_text

        if edited_text == original_text:
            # Text did not change, remove the widget and finish
            self._end_edit()
            return

        result = self.edit_session.update_phrase_group_text(
            item_id=item_id,
            new_text=edited_text,
            max_words=self.project.book.segmentation_settings.max_words_per_segment,
            pysbd_lang=self.project.book.segmentation_settings.language_code,
        )

        # Apply the mutation to update list_items and refresh the UI
        self.apply_mutation_result(result)

        self._end_edit()
        self.refresh()

    def action_cancel_edit(self) -> None:
        """Cancel the text edit by discarding the changes."""
        self._end_edit()

    def check_action(
        self, action: str, parameters: tuple[object, ...]
    ) -> bool | None:
        """Disable app-level bindings that would otherwise shadow in-editor keys.

        With priority=True, these bindings would intercept keys unconditionally:
        - "escape" -> "cancel_edit" would shadow the inherited "escape" ->
        "quit_editor" binding from ContentTextualApp, preventing the TUI from
        closing when not editing.
        - "enter" -> "confirm_edit" must only capture Enter during an edit.
        - "ctrl+a" -> "select_all" would prevent Ctrl+A from reaching the
        focused TextArea. Note: Textual's TextArea binds Ctrl+A to
        cursor_line_start by default (readline-style), not select-all, so we
        explicitly call the TextArea's own select_all() here to get
        VS Code-style "select all" behavior instead.
        Also, "ctrl+a" behaves weirdly here. To make it work as commonly intended
        ("selec all") is necessary to "ctrl+a" and then "ctrl+c" (only tested on Windows).

        Returning False tells Textual to skip the binding, letting the key fall
        through to the next candidate (e.g. the TextArea's own bindings).
        """
        if action in {"cancel_edit", "confirm_edit"} and not self.is_editing:
            return False
        if action == "select_all" and self.is_editing:
            if self.editor_widget:
                self.editor_widget.select_all()
            return False
        return True

    def _end_edit(self) -> None:
        """End editing the current line and hide its persistent pane."""
        edit_panels = self.query("#edit-panel")
        if edit_panels:
            edit_panels.first(Vertical).display = False

        previously_editing_index = self.editing_index
        self.is_editing = False
        self.editing_index = None
        self._edit_original_text = None

        # Refresh the line to remove the "reverse" style
        if previously_editing_index is not None:
            self.refresh_line(previously_editing_index)

        # Re-enable the OptionList and restore focus/highlight to it.
        try:
            option_list = self.query_one("#line-list", NonWrappingOptionList)
            option_list.disabled = False
            if self.selected_index is not None:
                option_list.highlighted = self.selected_index
            self.set_focus(option_list)
        except Exception:
            pass

    def on_key(self, event: events.Key) -> None:
        """Prevent TextArea from consuming Enter, Escape, or Ctrl+F while editing."""
        if self.is_editing and event.key in {"enter", "escape", "ctrl+f"}:
            event.prevent_default()
            if event.key == "escape" and self.editor_widget:
                self.action_cancel_edit()
            elif event.key == "enter" and self.editor_widget:
                self.action_confirm_edit()

    # ---------------------------------------------------

    def action_delete_phrase_groups(self) -> None:
        """Delete phrase rows, or one section when it is the sole selected row."""
        edit_session = self.edit_session_or_none
        if self.is_editing or self.find_active or edit_session is None:
            return
        selected_items = [
            self.list_items[self.phrase_indices[index]]
            for index in sorted(self.selected_indices)
        ]
        if len(selected_items) == 1 and isinstance(
            selected_items[0], TextEditorSectionItem
        ):
            result = edit_session.delete_section(selected_items[0].item_id)
        else:
            item_ids = {
                item.item_id
                for item in selected_items
                if isinstance(item, TextEditorPhraseGroupItem)
            }
            result = edit_session.delete_phrase_groups(item_ids)
        self.apply_mutation_result(result)
        if result.deleted_count:
            line_noun = "line" if result.deleted_count == 1 else "lines"
            self.show_status_toast(left=f"{result.deleted_count} {line_noun} deleted")

    def action_split_phrase_group(self) -> None:
        """Open a boundary chooser for exactly one selected phrase-group row."""
        if self.is_editing or self.find_active or self.edit_session_or_none is None:
            return
        phrase_items = [
            item
            for index in sorted(self.selected_indices)
            if isinstance(
                item := self.list_items[self.phrase_indices[index]],
                TextEditorPhraseGroupItem,
            )
        ]
        if len(phrase_items) != 1 or len(phrase_items[0].phrase_group.phrases) < 2:
            return
        item = phrase_items[0]
        self.push_screen(
            PhraseGroupSplitDialog(item.phrase_group),
            lambda split_point: self.handle_split_point(item.item_id, split_point),
        )

    def handle_split_point(
        self,
        item_id: int,
        split_point: PhraseGroupSplitPoint | None,
    ) -> None:
        """Apply a chosen split point when the chooser was not cancelled."""
        if split_point is None:
            return
        edit_session = self.edit_session_or_none
        if edit_session is None:
            return
        self.apply_mutation_result(
            edit_session.split_phrase_group(item_id, split_point)
        )

    def action_show_segmentation_info(self) -> None:
        """Show the segmentation settings captured when the text was imported."""
        if self.find_active:
            return
        self.push_screen(SegmentationInfoDialog(self.project))

    def action_edit_book_title(self) -> None:
        """Open the book-title dialog; unlike line edits, it saves immediately."""
        if self.is_editing or self.find_active or self.edit_session_or_none is None:
            return
        self.push_screen(
            BookTitleDialog(self.project.book.title), self.handle_book_title
        )

    def handle_book_title(self, title: str | None) -> None:
        """Save a changed title to the Project and adopt it into the session."""
        edit_session = self.edit_session_or_none
        if title is None or edit_session is None:
            return
        current = self.project.book.title
        if title == current:
            return
        self.project.book.title = title
        error = ProjectTextIOUtil.save_book(self.project)
        if error:
            self.project.book.title = current
            self.push_screen(AlertDialog("Couldn't save title", error))
            return
        edit_session.adopt_committed_title(title)
        self.show_status_toast(left="Title set" if title else "Title cleared")

    def make_confirmation_dialog(self) -> SaveChangesDialog:
        """Preview all derived data removed when the staged text is saved."""
        edit_session = self.edit_session_or_none
        if edit_session is None:
            return SaveChangesDialog()
        cleanup = AttributionInvalidation.plan(self.project.dir_path, edit_session.to_book())
        if isinstance(cleanup, str):
            return SaveChangesDialog(
                ["Cannot save changes until dialog assignments can be checked.", "", f"{COL_ERROR}{cleanup}"],
                confirmation_enabled=False,
            )
        removals = self._make_audio_removal_items()
        if cleanup.removed_count:
            removals.append(self._make_assignment_removal_item(cleanup))
        if not removals:
            return SaveChangesDialog()
        heading = (
            "The text edits made are structural changes which will result in the removal of:"
            if edit_session.did_structural_change
            else "The text edits made will result in the removal of:"
        )
        return SaveChangesDialog(
            [
                "Save changes before exiting?",
                "",
                heading,
                *(f"{COL_ERROR}• {item}" for item in removals),
            ],
            left_align_from_line=3,
        )

    @staticmethod
    def _make_assignment_removal_item(cleanup: AttributionInvalidation) -> str:
        """Describe the saved step-2 results lost, and that applied voices stay."""
        chunks = f"{cleanup.removed_count} {make_noun('chunk', 'chunks', cleanup.removed_count)}"
        line_count = cleanup.removed_line_count
        if line_count:
            lines = f"{line_count:,} dialog {make_noun('line', 'lines', line_count)}"
            head = f"Saved dialog assignments for {lines} ({chunks})."
        else:
            head = f"Saved dialog assignments ({chunks})."
        return (
            f"{head} Re-run step 2 to reassign them; voices already "
            "applied to lines are kept."
        )

    def _make_audio_removal_items(self) -> list[str]:
        """List generated audio and markers invalidated by the staged edit."""
        edit_session = self.edit_session_or_none
        if edit_session is None:
            return []

        if edit_session.did_structural_change:
            first_index = edit_session.earliest_affected_original_index
            if first_index is None:
                return []
            segment_count = len(
                self.project.sound_segments.snapshot_paths_from_index(first_index)
            )
            marker_count = len(
                [marker for marker in self.project.markers if marker >= first_index]
            )
            deletion_parts: list[str] = []
            if segment_count > 0:
                segment_word = "segment" if segment_count == 1 else "segments"
                deletion_parts.append(
                    f"{segment_count} generated audio {segment_word} "
                    f"from line {first_index + 1} onward."
                )
            if marker_count > 0:
                marker_label = app_text.get_section_marker_label(
                    self.project,
                    is_title_case=False,
                    is_singular=marker_count == 1,
                )
                deletion_parts.append(
                    f"{marker_count} {marker_label} from line {first_index + 1} onward."
                )
            return deletion_parts

        # Edit-only: only the edited segments' audio is invalidated; markers
        # and later segments are untouched.
        segment_count = len(
            self.project.sound_segments.snapshot_paths_at_indices(
                edit_session.edited_original_indices
            )
        )
        if segment_count == 0:
            return []
        segment_word = "segment" if segment_count == 1 else "segments"
        return [f"{segment_count} generated audio {segment_word}."]

    def commit_changes_and_exit(self) -> None:
        """Commit the detached Book and remove generated audio invalidated by it."""
        edit_session = self.edit_session_or_none
        if edit_session is None:
            self.exit(EditorSaveFailed("Text editor was not initialized"))
            return
        if edit_session.did_structural_change:
            error = ProjectTextEditUtil.commit(
                project=self.project,
                staged_book=edit_session.to_book(),
                original_snapshot=edit_session.original_snapshot,
                earliest_affected_original_index=(
                    edit_session.earliest_affected_original_index
                ),
                edited_segment_indices=None,
            )
        else:
            error = ProjectTextEditUtil.commit(
                project=self.project,
                staged_book=edit_session.to_book(),
                original_snapshot=edit_session.original_snapshot,
                earliest_affected_original_index=None,
                edited_segment_indices=edit_session.edited_original_indices,
            )
        if error:
            result = EditorSaveFailed(f"Save failed: {error}")
        else:
            result = EditorSaved()
        self.exit(result)

    def save_changes_and_exit(self) -> None:
        """Backward-compatible name for committing the staged voice values."""
        self.commit_changes_and_exit()