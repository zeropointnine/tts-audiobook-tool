from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from rich.console import Console, ConsoleOptions, RenderResult
from rich.measure import Measurement
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.widgets import OptionList, Rule, Static
from textual.timer import Timer

from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.constants import COL_ACCENT, COL_DEFAULT, COL_DIM
from tts_audiobook_tool.sound.play_sound_util import PlaySoundUtil
from tts_audiobook_tool.sound.sound_output import get_sound_output_error
from tts_audiobook_tool.sound.sound_pipeline import SoundPipeline
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_ops.whitelist import Whitelist
from tts_audiobook_tool.textual.content_textual_app import (
    ContentTextualApp,
    EditorSaveFailed,
    EditorSaved,
)
from tts_audiobook_tool.textual.quick_gen_modal import (
    QuickGenModal,
    QuickGenResult,
    make_preview_job,
)
from tts_audiobook_tool.textual.textual_shared import STYLE_DIM, STYLE_HIGHLIGHT
from tts_audiobook_tool.textual.uncommon_words_dialog import (
    UncommonWordItem,
    UncommonWordsDialog,
    collect_uncommon_words,
)
from tts_audiobook_tool.textual.word_substitutions_dialog import (
    WordSubstitutionEdit,
    WordSubstitutionsDialog,
)
from tts_audiobook_tool.util import make_error_string

NO_ITEMS_LABEL = "No items currently"
ADD_ITEM_LABEL = "Add substitution word"
# Kept within 80 cells: header lines don't wrap.
HEADER_DESCRIPTION = (
    "Word swaps applied before TTS, for fixing mispronounced names and unusual words"
)


def make_word_substitution_preview_prompt(
    original: str, substitution: str
) -> str:
    """Build the literal diagnostic prompt spoken by the preview action."""
    return f"Original word: {original}. Substitute word: {substitution}"


def make_uncommon_word_preview_prompt(word: str) -> str:
    """Build the literal diagnostic prompt for an uncommon-words list entry."""
    return f"Original word: {word}"


@dataclass(frozen=True)
class WordSubstitutionItem:
    """One staged original/replacement pair shown as an editable row."""

    original: str
    substitution: str
    ordinal: int


@dataclass(frozen=True)
class WordSubstitutionSentinel:
    """A non-editable row such as "No items currently" or "Add substitution word"."""

    label: str
    is_add: bool


WordSubstitutionListItem = WordSubstitutionItem | WordSubstitutionSentinel


WordSubstitutionsResult = EditorSaved | EditorSaveFailed


def fit_cell(
    value: str,
    width: int,
    *,
    align: str = "left",
    ellipsis: bool = False,
) -> str:
    """Truncate or pad one table cell to an exact display-cell width.

    Long values are hard cropped by default, which suits the ordinal column,
    where a cropped digit would read as a different number.

    `ellipsis=True` truncates with a trailing "…" and keeps the cell's final
    column blank, so a truncated value stays a full character clear of whatever
    is drawn after the cell. Values that already fit are padded, not truncated,
    so keeping the margin costs no visible text.
    """
    if width <= 0:
        return ""
    text = Text(value)
    if text.cell_len > width:
        if ellipsis:
            # max(..., 1): rich's truncate(0, overflow="ellipsis") is a no-op,
            # and a one-cell column has no room for a margin anyway.
            text.truncate(max(width - 1, 1), overflow="ellipsis")
        else:
            text.truncate(width, overflow="crop")
        value = text.plain
    padding = width - Text(value).cell_len
    if padding <= 0:
        return value
    if align == "right":
        return (" " * padding) + value
    return value + (" " * padding)


class WordSubstitutionTableRow:
    """Render one three-column table row sized to the given width."""

    ORDINAL_WIDTH = 3
    ORDINAL_GAP = 2
    COLUMN_GAP = 1

    def __init__(
        self,
        ordinal: str,
        original: str,
        substitution: str,
        style: str = "",
        *,
        span: bool = False,
    ) -> None:
        self.ordinal = ordinal
        self.original = original
        self.substitution = substitution
        self.style = style
        # Let `original` run across both word columns (sentinel labels).
        self.span = span

    def render_line(self, width: int) -> Text:
        """Lay out the ordinal, original, and substitution columns.

        The word cells ellipsize with a one-column margin inside the cell, so a
        truncated value never touches the column gap or the row's end.
        """
        width = max(width, 0)
        remaining = max(
            width - self.ORDINAL_WIDTH - self.ORDINAL_GAP - self.COLUMN_GAP, 0
        )
        original_width = remaining // 2
        substitution_width = remaining - original_width
        text = Text()
        ordinal_cell = fit_cell(self.ordinal, self.ORDINAL_WIDTH, align="right")
        if self.ordinal:
            text.append(Text.from_ansi(f"{COL_DIM}{ordinal_cell}"))
        else:
            text.append(ordinal_cell)
        text.append(" " * self.ORDINAL_GAP)
        if self.span:
            text.append(
                fit_cell(
                    self.original,
                    original_width + self.COLUMN_GAP + substitution_width,
                    ellipsis=True,
                )
            )
        else:
            text.append(fit_cell(self.original, original_width, ellipsis=True))
            text.append(" " * self.COLUMN_GAP)
            text.append(
                fit_cell(self.substitution, substitution_width, ellipsis=True)
            )
        if text.cell_len > width:
            text.truncate(width, overflow="crop")
        if self.style:
            text.stylize(self.style)
        return text

    def __rich_measure__(
        self, _console: Console, options: ConsoleOptions
    ) -> Measurement:
        maximum = options.max_width
        return Measurement(min(maximum, 1), maximum)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        yield self.render_line(options.max_width)


class WordSubstitutionsApp(ContentTextualApp[WordSubstitutionsResult]):
    """Edit the project's inference-time word substitutions as a table."""

    CSS = ContentTextualApp.CSS + """
    #table-header {
        width: 1fr;
        height: 1;
        padding: 0 2 0 0;
        text-wrap: nowrap;
    }

    #table-header-divider {
        height: 1;
        margin: 0;
        color: $col-dim;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        *ContentTextualApp.BINDINGS,
        Binding("q", "quick_preview", show=False),
        Binding("x", "delete_item", show=False),
        Binding("u", "show_uncommon_words", show=False),
    ]

    def __init__(self, state: State) -> None:
        self.state = state
        project = state.project
        self.original = dict(project.word_substitutions)
        self.staged = dict(project.word_substitutions)
        self.list_items: list[WordSubstitutionListItem] = self.make_list_items()
        self.preview_sound_id = ""
        self._preview_playback_request: object | None = None
        self.preview_status_timer: Timer | None = None
        # Only first-class languages (with a common-words dictionary) have
        # anything to inspect; supports_language handles code normalization.
        self.uncommon_words_available = Whitelist.supports_language(
            project.language_code
        ) and bool(project.phrase_groups)
        # Computed on first use; the project text can't change in this editor.
        self.uncommon_words: list[UncommonWordItem] | None = None
        uncommon_hint = (
            f"[{COL_ACCENT}U{COL_DIM}] Uncommon words list  - "
            if self.uncommon_words_available
            else ""
        )
        header_lines = [
            f"{COL_ACCENT}Edit word substitutions",
            f"{COL_DEFAULT}{HEADER_DESCRIPTION}",
            f"{COL_DIM}- Navigation keys: [UP], [DOWN], [PAGE UP/DOWN], [HOME/END]"
            f"  - [CTRL-F] Find text",
            f"{COL_DIM}- [{COL_ACCENT}ENTER{COL_DIM}] Edit or add item"
            f"  - [{COL_ACCENT}Q{COL_DIM}] Preview pronunciation"
            f"  - [{COL_ACCENT}X{COL_DIM}] Delete item",
            f"{COL_DIM}- {uncommon_hint}[{COL_ACCENT}ESC{COL_DIM}] Finish",
        ]
        super().__init__(
            project,
            header_lines,
            phrase_indices=list(range(len(self.list_items))),
            empty_state_text=NO_ITEMS_LABEL,
            multi_select_enabled=False,
        )

    def item_index_for_original(self, original: str | None) -> int | None:
        """Return the backing row index for a stable substitution key."""
        if original is None:
            return None
        return next(
            (
                index
                for index, item in enumerate(self.list_items)
                if isinstance(item, WordSubstitutionItem)
                and item.original == original
            ),
            None,
        )

    def make_list_items(self) -> list[WordSubstitutionListItem]:
        """Order staged items by key and append the sentinel rows."""
        ordered = sorted(self.staged.items(), key=lambda item: item[0].casefold())
        rows: list[WordSubstitutionListItem] = [
            WordSubstitutionItem(original, substitution, ordinal)
            for ordinal, (original, substitution) in enumerate(ordered, start=1)
        ]
        if not rows:
            rows.append(WordSubstitutionSentinel(NO_ITEMS_LABEL, is_add=False))
        rows.append(WordSubstitutionSentinel(ADD_ITEM_LABEL, is_add=True))
        return rows

    @property
    def has_changes(self) -> bool:
        return self.staged != self.original

    def compose_content_top(self) -> ComposeResult:
        """Pin the table header and its rule above the scrolling row list."""
        yield Static(self.table_header_row(), id="table-header", markup=False)
        yield Rule(id="table-header-divider")

    @staticmethod
    def table_header_row() -> WordSubstitutionTableRow:
        return WordSubstitutionTableRow(
            "", "Original word:", "Substitution word:", style=STYLE_DIM
        )

    def format_line(self, index: int) -> WordSubstitutionTableRow:
        """Format one visible row, styling sentinels and find matches."""
        item = self.list_items[self.phrase_indices[index]]
        find_style = f"{STYLE_DIM} reverse" if index == self.find_match_index else ""
        if isinstance(item, WordSubstitutionSentinel):
            sentinel_style = STYLE_HIGHLIGHT if item.is_add else STYLE_DIM
            return WordSubstitutionTableRow(
                "", item.label, "", style=find_style or sentinel_style, span=True
            )
        return WordSubstitutionTableRow(
            str(item.ordinal),
            item.original,
            item.substitution,
            style=find_style,
        )

    def content_line_index(self, item_index: int) -> int | None:
        """Map editable item rows to their backing index; sentinels are structural."""
        item = self.list_items[item_index]
        if isinstance(item, WordSubstitutionSentinel):
            return None
        return item_index

    def find_text_strings(self, item_index: int) -> Sequence[str]:
        item = self.list_items[item_index]
        if isinstance(item, WordSubstitutionSentinel):
            return [item.label]
        return [str(item.ordinal), item.original, item.substitution]

    def on_option_list_option_selected(
        self, event: OptionList.OptionSelected
    ) -> None:
        """Open the add or edit dialog for the activated row."""
        item = self.list_items[self.phrase_indices[event.option_index]]
        existing_keys = list(self.staged.keys())
        if isinstance(item, WordSubstitutionSentinel):
            if not item.is_add:
                return
            dialog = WordSubstitutionsDialog.for_add(existing_keys)
        else:
            dialog = WordSubstitutionsDialog.for_edit(
                item.original, item.substitution, existing_keys
            )
        self.push_screen(dialog, self.handle_dialog_result)

    def handle_dialog_result(self, result: WordSubstitutionEdit | None) -> None:
        """Stage a committed edit and rebuild the rows."""
        if result is None:
            return
        if result.previous_original is not None:
            self.staged.pop(result.previous_original, None)
        self.staged[result.original] = result.substitution
        self.rebuild_rows(result.original)

    def action_quick_preview(self) -> None:
        """Speak a literal pronunciation preview of the highlighted pair."""
        if self.find_active or self.selected_index is None:
            return
        # Unhandled keys bubble from a modal screen (save-changes alert,
        # quick-generation modal) up to the app's bindings; without this guard
        # "q" would bypass an open save/discard decision or stack sessions.
        if len(self.screen_stack) > 1 or self.modal_session_active:
            return
        item = self.list_items[self.phrase_indices[self.selected_index]]
        if not isinstance(item, WordSubstitutionItem):
            return
        self.start_pronunciation_preview(
            item.original,
            make_word_substitution_preview_prompt(item.original, item.substitution),
        )

    def start_pronunciation_preview(self, word: str, prompt: str) -> None:
        """Open the preview modal over the current screen for one prompt."""
        if self.modal_session_active:
            return
        error = get_sound_output_error()
        if error:
            self._show_pronunciation_error(error)
            return
        job = make_preview_job(self.state, f"Preview pronunciation - {word}", prompt)
        self.modal_session_active = True
        self.push_screen(
            QuickGenModal(self.state, job),
            lambda result: self.handle_preview_result(result, word),
        )

    def check_action(
        self, action: str, parameters: tuple[object, ...]
    ) -> bool | None:
        """Keep the editor's priority bindings (find, ...) out of the word list."""
        if (
            isinstance(self.screen, UncommonWordsDialog)
            and action in self._PRIORITY_EDITOR_ACTIONS
        ):
            return False
        return super().check_action(action, parameters)

    def action_show_uncommon_words(self) -> None:
        """Show the project's uncommon words, sorted by frequency."""
        if not self.uncommon_words_available or self.find_active:
            return
        if len(self.screen_stack) > 1 or self.modal_session_active:
            return
        if self.uncommon_words is None:
            self.uncommon_words = collect_uncommon_words(self.project)
        self.push_screen(
            UncommonWordsDialog(
                self.uncommon_words,
                self.project.language_code,
                self.preview_uncommon_word,
                self.add_uncommon_word,
            )
        )

    def add_uncommon_word(self, word: str) -> None:
        """Open the add dialog prefilled with an uncommon word.

        A word that already has a substitution (case-insensitively) opens that
        row's edit dialog instead. The uncommon-words list stays open beneath.
        """
        if self.modal_session_active:
            return
        existing_keys = list(self.staged.keys())
        existing = next(
            (key for key in existing_keys if key.casefold() == word.casefold()),
            None,
        )
        if existing is None:
            dialog = WordSubstitutionsDialog.for_add(existing_keys, original=word)
        else:
            dialog = WordSubstitutionsDialog.for_edit(
                existing, self.staged[existing], existing_keys
            )
        self.push_screen(dialog, self.handle_uncommon_word_result)

    def handle_uncommon_word_result(
        self, result: WordSubstitutionEdit | None
    ) -> None:
        """Stage an edit made from the uncommon-words list and confirm it."""
        if result is None:
            return
        self.handle_dialog_result(result)
        verb = "Added" if result.previous_original is None else "Updated"
        self.show_status_toast(left=f"{verb} substitution: {result.original}")

    def preview_uncommon_word(self, word: str) -> None:
        self.start_pronunciation_preview(
            word, make_uncommon_word_preview_prompt(word)
        )

    def handle_preview_result(
        self, result: QuickGenResult | None, original: str
    ) -> None:
        """Autoplay a completed preview once its modal has closed."""
        self.modal_session_active = False
        if result is None or not result.completed or result.sound is None:
            return
        self.play_preview_sound(result.sound, original)

    def update_preview_playback_status(self) -> None:
        """Clear the preview status after its asynchronous playback finishes."""
        if (
            self.preview_sound_id
            and PlaySoundUtil.current_sound_id() != self.preview_sound_id
        ):
            self._clear_preview_playback_status()

    def _clear_preview_playback_status(self) -> None:
        self.preview_sound_id = ""
        if self.preview_status_timer is not None:
            self.preview_status_timer.stop()
            self.preview_status_timer = None
        self.update_selection_status()

    def _show_pronunciation_error(self, error: str) -> None:
        self.show_status_toast(left=f"Couldn't play pronunciation preview: {error}")

    def _handle_preview_playback_error(self, request: object, error: str) -> None:
        if self._preview_playback_request is request:
            self._preview_playback_request = None
            self._clear_preview_playback_status()
            self._show_pronunciation_error(error)

    def play_preview_sound(self, sound: Sound, original: str | None) -> None:
        """Play a completed preview for the row that requested it.

        The status line names the requested row; playback follows the
        request, not the current highlight.
        """
        sound = SoundPipeline.prepare_generated_sound_for_playback(
            sound,
            high_shelf=self.project.get_high_shelf(),
            limit_silence_gaps=self.project.limit_silence_gaps,
            limit_silence_gaps_duration=self.project.limit_silence_gaps_duration,
            loudness=self.project.normalization_type.value,
        )
        request = self._preview_playback_request = object()

        def on_error(error: str) -> None:
            self.call_later(self._handle_preview_playback_error, request, error)

        self.preview_sound_id, error = PlaySoundUtil.play_sound_async(sound, on_error=on_error)
        if error:
            self._handle_preview_playback_error(request, error)
            return
        if self.preview_status_timer is not None:
            self.preview_status_timer.stop()
        self.preview_status_timer = self.set_interval(
            0.1,
            self.update_preview_playback_status,
        )
        label = (
            f"Playing pronunciation preview: {original}"
            if original is not None
            else "Playing pronunciation preview"
        )
        self.set_selected_status(right=label)

    def on_unmount(self) -> None:
        """Stop preview playback owned by this editor when it closes."""
        self._preview_playback_request = None
        if (
            self.preview_sound_id
            and PlaySoundUtil.current_sound_id() == self.preview_sound_id
        ):
            PlaySoundUtil.stop_sound_async()
        self.preview_sound_id = ""
        if self.preview_status_timer is not None:
            self.preview_status_timer.stop()
            self.preview_status_timer = None

    def action_delete_item(self) -> None:
        """Delete the highlighted substitution; sentinel rows are not deletable."""
        if self.find_active or self.selected_index is None:
            return
        # Unhandled keys bubble up from a modal screen (eg the uncommon-words
        # list) to the app's bindings.
        if len(self.screen_stack) > 1:
            return
        item = self.list_items[self.phrase_indices[self.selected_index]]
        if not isinstance(item, WordSubstitutionItem):
            return
        del self.staged[item.original]
        self.rebuild_rows_at(self.selected_index)
        self.show_status_toast(left="Deleted item")

    def rebuild_rows_at(self, selected_index: int) -> None:
        """Re-derive rows, keeping the highlight near the given visible position."""
        self.list_items = self.make_list_items()
        selected_index = min(selected_index, len(self.list_items) - 1)
        self.replace_phrase_indices(range(len(self.list_items)), selected_index)

    def rebuild_rows(self, select_original: str) -> None:
        """Re-derive rows and keep the selection on the edited key."""
        self.list_items = self.make_list_items()
        selected_index = 0
        for index, item in enumerate(self.list_items):
            if (
                isinstance(item, WordSubstitutionItem)
                and item.original == select_original
            ):
                selected_index = index
                break
        self.replace_phrase_indices(range(len(self.list_items)), selected_index)

    def commit_changes_and_exit(self) -> None:
        """Persist staged substitutions, rolling memory back on failure."""
        self.project.word_substitutions = dict(self.staged)
        try:
            error = self.project.save()
        except Exception as exception:
            error = make_error_string(exception)
        if error:
            self.project.word_substitutions = dict(self.original)
            self.exit(EditorSaveFailed(f"Save failed: {error}"))
            return
        self.exit(EditorSaved())
