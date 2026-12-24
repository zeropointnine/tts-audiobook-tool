from __future__ import annotations

from tts_audiobook_tool.app_types import FileDialogType, Hint

"""Business operations for the resumable enhance-audiobook submenu."""

from collections.abc import Callable
import contextlib
import os
from pathlib import Path
import select
import sys
import tempfile
import time

from tts_audiobook_tool import ask, text_util
from tts_audiobook_tool.app_support import app_hint_util, hints, path_norm
from tts_audiobook_tool.app_support.interrupts import Interrupts
from tts_audiobook_tool.app_support.system_sleep import prevent_system_sleep
from tts_audiobook_tool.app_types.app_metadata import AppMetadata, AppMetadataTextSegment
from tts_audiobook_tool.constants import ABR_VERSION, ALL_FILES_LABEL, COL_ACCENT, COL_DEFAULT, COL_DIM, COL_DIM_ITALICS
from tts_audiobook_tool.constants_hints import HINT_ENHANCE_ORPHANS, HINT_STT_ENHANCE, HINT_STT_ENHANCE_CACHED
from tts_audiobook_tool.enhance import enhance_alignment, enhance_text
from tts_audiobook_tool.enhance.enhance_artifacts import (
    EnhanceArtifacts,
    count_misalignments,
    delete_temporary_files,
    load_output_timed_phrases,
    load_timed_phrases,
    load_transcription,
    make_enhance_state,
    save_book,
    save_timed_phrases,
    save_transcription,
)
from tts_audiobook_tool.enhance.unmatched_lines_app import UnmatchedLinesApp
from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.state import State
from tts_audiobook_tool.textual.content_textual_app import ContentAppCompleted, run_content_textual_app
from tts_audiobook_tool.textual.fspicker import Filters, PickerScreen, PickSpec
from tts_audiobook_tool.textual.picker_app import run_picker
from tts_audiobook_tool.system_support.ansi import Ansi
from tts_audiobook_tool.textual.sound_picker_screen import SoundPickerScreen
from tts_audiobook_tool.util import (
    duration_string,
    make_error_string,
    print_accent_separator,
    print_feedback,
    printt,
)


SUPPORTED_AUDIO_SUFFIXES = {".mp3", ".flac", ".mp4", ".m4a", ".m4b"}
COPY_AUDIO_SUFFIXES = {".m4a", ".m4b"}

# Each tkinter `filetypes` list and its Textual `Filters` counterpart offer the same choices
AUDIO_FILETYPES = [
    ("Supported audio", "*.mp3 *.flac *.mp4 *.m4a *.m4b"),
    (ALL_FILES_LABEL, "*.*"),
]
AUDIO_FILTERS = Filters(
    ("Supported audio", lambda path: path.suffix.lower() in SUPPORTED_AUDIO_SUFFIXES),
    (ALL_FILES_LABEL, lambda _path: True),
)
TEXT_FILETYPES = [
    ("Text and EPUB files", "*.txt *.epub"),
    ("Text files", "*.txt"),
    ("EPUB files", "*.epub"),
    (ALL_FILES_LABEL, "*.*"),
]
TEXT_FILTERS = Filters(
    ("Text and EPUB files", lambda path: path.suffix.lower() in {".txt", ".epub"}),
    ("Text files", lambda path: path.suffix.lower() == ".txt"),
    ("EPUB files", lambda path: path.suffix.lower() == ".epub"),
    (ALL_FILES_LABEL, lambda _path: True),
)


def _ask_file_path(
        prefs: Prefs,
        console_message: str,
        dialog_title: str,
        *,
        filetypes: list[tuple[str, str]],
        filters: Filters,
        initialdir: str,
        picker_class: type[PickerScreen] = PickerScreen,
) -> str:
    """Ask for an existing file using the file dialog preference. Returns a normalized path, or "" on cancel."""
    match prefs.file_dialog_type:
        case FileDialogType.CONSOLE:
            return ask.ask_console_path(console_message)
        case FileDialogType.GUI:
            return ask.ask_file_path(
                console_message, dialog_title, filetypes=filetypes, initialdir=initialdir
            )
        case _:
            spec = PickSpec.choose_file(filters=filters)
            return run_picker(picker_class(spec, initialdir, title=dialog_title))


def _validate_audio(path: Path) -> str:
    if not path.exists():
        return f"Audio file does not exist: {path}"
    if not path.is_file():
        return f"Audio path is not a regular file: {path}"
    if path.suffix.lower() not in SUPPORTED_AUDIO_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_AUDIO_SUFFIXES))
        return f"Audio file suffix must be one of: {supported}"
    try:
        return SoundFileUtil.is_valid_sound_file(str(path))
    except Exception as exception:
        return f"Could not read audio file: {make_error_string(exception)}"


def _selected_artifacts(state: State) -> tuple[EnhanceArtifacts | None, str]:
    selected = state.prefs.enhance_audio_path
    if not selected:
        return None, "Enter an audiobook file path first."
    artifacts = EnhanceArtifacts.from_audio_path(selected)
    audio_error = _validate_audio(artifacts.audio_path)
    if audio_error:
        return None, audio_error
    return artifacts, ""


def _existing_output_path(artifacts: EnhanceArtifacts) -> Path | None:
    """
    Return the parallel enhanced audiobook for this audio, if any.

    The expected suffix depends on the book's text_source_kind, which is not
    knowable until source text is entered (the book artifact may be missing
    entirely), so both candidate names are checked.
    """
    for candidate in (artifacts.epub_output_path, artifacts.flat_output_path):
        if candidate.is_file():
            return candidate
    return None


def select_audio(state: State) -> None:
    current = state.prefs.enhance_audio_path
    current_parent = Path(current).parent if current else None
    if state.prefs.last_enhanced_dir and Path(state.prefs.last_enhanced_dir).is_dir():
        initial_dir = state.prefs.last_enhanced_dir
    elif current_parent and current_parent.is_dir():
        initial_dir = str(current_parent)
    else:
        initial_dir = ""
    selected = _ask_file_path(
        state.prefs,
        "Enter source audiobook file path: ",
        "Select audiobook file",
        filetypes=AUDIO_FILETYPES,
        filters=AUDIO_FILTERS,
        initialdir=initial_dir,
        picker_class=SoundPickerScreen,
    )
    if not selected:
        return

    # Not resolved: a symlinked audio file is validated by its own name, and
    # the work files and output go beside the link, not its target
    path = Path(path_norm.normalize_native_path(selected))
    state.prefs.remember_picker_directory("last_enhanced_dir", path.parent)
    error = _validate_audio(path)
    if error:
        ask.ask_error(error)
        return

    try:
        metadata = AppMetadata.load_from_file(str(path))
    except Exception as exception:
        ask.ask_error(f"Could not inspect audiobook metadata: {make_error_string(exception)}")
        return
    if metadata is not None and not ask.ask_confirm(
        "Audio file already has tts-audiobook-tool metadata. Continue anyway? "
    ):
        return

    # Existing sibling work files belong to a resumable run; Clear is the
    # explicit place to delete them, not selecting this audio.
    state.prefs.enhance_audio_path = str(path)
    save_error = state.prefs.save()
    if save_error:
        state.prefs.enhance_audio_path = current
        ask.ask_error(f"Could not save audiobook selection: {save_error}")
        return

    existing = _existing_output_path(EnhanceArtifacts.from_audio_path(path))
    if existing is not None:
        existing = text_util.make_terminal_hyperlink(str(existing), is_file=True)
        hints.show_hint(
            Hint(
                "",
                f"FYI",
                (

                    f"An enhanced audiobook already exists at {existing}.\n"
                    "You can review it from the menu, or redo the intermediate steps to replace it."
                )
            ),
            and_prompt=True
        )

def select_text(state: State) -> None:
    artifacts, error = _selected_artifacts(state)
    if artifacts is None:
        ask.ask_error(error)
        return

    hints.show_hint_if_necessary(state.prefs, HINT_STT_ENHANCE)
    selected = _ask_file_path(
        state.prefs,
        "Enter text or EPUB file path: ",
        "Select text or EPUB file",
        filetypes=TEXT_FILETYPES,
        filters=TEXT_FILTERS,
        initialdir=(
            state.prefs.last_text_dir
            if state.prefs.last_text_dir and Path(state.prefs.last_text_dir).is_dir()
            else ""
        ),
    )
    if not selected:
        return
    source_path = Path(selected)
    state.prefs.remember_picker_directory("last_text_dir", source_path.parent)
    if not source_path.is_file():
        ask.ask_error(f"Source text file does not exist: {source_path}")
        return
    if source_path.suffix.lower() not in {".txt", ".epub"}:
        ask.ask_error("Source text file must have a .txt or .epub suffix.")
        return

    if artifacts.book_path.exists() and not ask.ask_confirm(
        "Replace the existing imported source text? ",
        echo_yes=True,
    ):
        return

    book = enhance_text.import_source_book(state, source_path)
    if book is None:
        return
    if isinstance(book, str):
        ask.ask_error(book)
        return

    save_error = save_book(artifacts, book)
    if save_error:
        ask.ask_error(save_error)
        return

    # Only the timed alignment depends on the source text; the audio-only
    # transcription can be reused. A completed final output deliberately
    # remains until Create is explicitly selected again.
    try:
        artifacts.timed_phrases_path.unlink(missing_ok=True)
    except OSError as exception:
        ask.ask_error(
            "Source text was saved, but the old timed-phrases cache could not be removed: "
            f"{make_error_string(exception)}"
        )
        return

    if book.text_source_kind == "plain_text":
        count = len(enhance_text.flatten_book(book).phrases)
        noun = "line" if count == 1 else "lines"
        print_feedback(f"Imported text ({count} {noun})")
    else:
        ask.ask_enter_to_continue()


def transcribe(state: State) -> None:
    artifacts, error = _selected_artifacts(state)
    if artifacts is None:
        ask.ask_error(error)
        return
    snapshot = make_enhance_state(state.prefs.enhance_audio_path)
    if snapshot.transcription_valid and not ask.ask_confirm(
        "Replace the existing transcription? ",
        echo_yes=True,
    ):
        return
    from tts_audiobook_tool.enhance import enhance_menu

    # Transcription needs only the audio, so no book is required here. The
    # chain question needs the book (for its output suffix), and alignment
    # requires it anyway, so skip it when no source text has been entered yet.
    align_when_finished = False
    if snapshot.book is not None:
        suffix = enhance_menu.output_suffix(snapshot)
        align_when_finished = ask.ask_confirm(
            f"When transcription is finished, perform force-alignment step and create the \"{suffix}\" file? ",
            echo_yes=True,
        )

    transcribing_line = (
        "Transcribing audio "
        f"{COL_DIM_ITALICS}(This may take some time...){COL_DEFAULT}"
    )
    print_accent_separator(transcribing_line)

    try:
        # Hold the sleep inhibitor only for the transcription work itself;
        # it is released before the post-transcription prompts so an idle
        # machine is not held awake while the user reads them.
        with prevent_system_sleep():
            words = enhance_alignment.transcribe_to_words(
                str(artifacts.audio_path), state.prefs, state.project.language_code
            )
    except Exception as exception:
        ask.ask_error(f"Transcription failed: {make_error_string(exception)}")
        return
    if words is None:
        printt()
        print_feedback("Interrupted")
        return

    save_error = save_transcription(artifacts, words)
    if save_error:
        ask.ask_error(save_error)
        return
    try:
        artifacts.timed_phrases_path.unlink(missing_ok=True)
    except OSError as exception:
        ask.ask_error(
            "Transcription was saved, but the old timed-phrases cache could not be removed: "
            f"{make_error_string(exception)}"
        )
        return

    printt("\a")
    print_feedback("Transcribing finished")
    hints.show_hint_if_necessary(state.prefs, HINT_STT_ENHANCE_CACHED)
    if align_when_finished:
        align_source_text(state, create_when_finished=True)


def align_source_text(state: State, *, create_when_finished: bool | None = None) -> None:
    artifacts, error = _selected_artifacts(state)
    if artifacts is None:
        ask.ask_error(error)
        return
    snapshot = make_enhance_state(state.prefs.enhance_audio_path)
    if snapshot.book is None:
        ask.ask_error(snapshot.book_error or "Source text required.")
        return
    words, transcription_error = load_transcription(artifacts)
    if words is None:
        ask.ask_error(transcription_error or "Transcription required.")
        return

    flattened = enhance_text.flatten_book(snapshot.book)
    if not flattened.phrases:
        ask.ask_error("The imported source book has no text segments.")
        return

    if create_when_finished is None:
        from tts_audiobook_tool.enhance import enhance_menu

        suffix = enhance_menu.output_suffix(snapshot)
        create_when_finished = ask.ask_confirm(
            f"Create the \"{suffix}\" file when alignment is finished? ",
            echo_yes=True,
        )

    alignment_line = "Performing forced alignment..."
    print_accent_separator(alignment_line)
    try:
        timed_phrases, did_interrupt = enhance_text.align_book(snapshot.book, words)
    except Exception as exception:
        ask.ask_error(f"Alignment failed: {make_error_string(exception)}")
        return
    if did_interrupt:
        print_feedback("Interrupted")
        return
    if not timed_phrases:
        ask.ask_error("Alignment produced no timed text segments.")
        return

    timed_error = save_timed_phrases(artifacts, timed_phrases)
    if timed_error:
        ask.ask_error(timed_error)
        return

    if create_when_finished:
        create_output(state, overwrite=True)

    # The orphan review belongs to the alignment flow: it fires whether or not
    # the user opted into creating the output file, and after that step if so.
    orphan_count = count_misalignments(timed_phrases)
    if orphan_count and ask.ask_confirm("Review orphaned lines now? "):
        review_discontinuities(state)


def _make_staging_path(destination: Path) -> Path:
    descriptor, value = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
    )
    os.close(descriptor)
    path = Path(value)
    path.unlink()
    return path


# Minimum wall-clock gap between redraws of the in-place encode progress
# line; the decoder yields far more blocks per second than a terminal can usefully
# repaint. The final (100%) report is always drawn, throttling or not.
_ENCODE_PROGRESS_MIN_INTERVAL = 0.25
# Show an ETA only once enough of the encode has run for the average rate to
# be meaningful, mirroring transcription's sample gate.
_ENCODE_PROGRESS_ETA_MIN_ELAPSED = 10.0
_ENCODE_PROGRESS_ETA_ROUNDING_SECONDS = 5


def _padded_encode_time(seconds: float) -> str:
    """Left-pads duration_string() output so successive progress readouts stay right-aligned (eg, "  3m5s", " 33m5s")."""
    s = duration_string(seconds)
    hours = int(round(seconds) // 3600)
    width = (len(f"{hours}h") if hours else 0) + len("00m00s")
    return s.rjust(width)


# ESC is a keypress, not a signal, and the console path has no background
# key listener: poll stdin from the progress callback (invoked per decoded
# block) with a zero timeout, mirroring ask._read_hotkey_posix's lone-ESC
# discrimination. The only blocking wait is the short follow-up that tells a
# lone ESC apart from an arrow-key sequence. POSIX polling needs per-byte
# reads, so _cbreak_terminal() puts stdin in cbreak mode for the transcode.
_ESCAPE_FOLLOW_UP_TIMEOUT = 0.05
_ESCAPE_SEQUENCE_MAX_BYTES = 8


@contextlib.contextmanager
def _cbreak_terminal():
    """Per-byte stdin reads (no canonical-mode line buffering, no echo) for
    the duration of the transcode, restoring the previous mode afterwards.

    Unlike tty.setcbreak, ISIG is kept so Ctrl-C still raises SIGINT for the
    Interrupts handler. Windows needs no mode change (kbhit/getwch), and a
    non-TTY stdin (tests, pipes) is left alone.
    """
    if sys.platform == "win32" or not sys.stdin.isatty():
        yield
        return
    import termios

    fd = sys.stdin.fileno()
    try:
        old_settings = termios.tcgetattr(fd)
    except Exception:
        yield
        return
    new_settings = list(old_settings)
    new_settings[3] &= ~(termios.ICANON | termios.ECHO | termios.IEXTEN)
    new_settings[6][termios.VMIN] = 1
    new_settings[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, new_settings)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old_settings)


def _poll_escape_key() -> bool:
    """Consume one pending keypress if any; True only for a lone ESC.

    Polling must never break the encode, so any failure (non-TTY stdin,
    closed pipe, platform quirk) reads as "no key".
    """
    try:
        if sys.platform == "win32":
            return _poll_escape_key_windows()
        return _poll_escape_key_posix()
    except Exception:
        return False


def _poll_escape_key_posix() -> bool:
    if not sys.stdin.isatty():
        return False
    fd = sys.stdin.fileno()
    if not select.select([sys.stdin], [], [], 0)[0]:
        return False
    first = os.read(fd, 1)
    if first != b"\x1b":
        return False  # stray keystroke: discard it
    if not select.select([sys.stdin], [], [], _ESCAPE_FOLLOW_UP_TIMEOUT)[0]:
        return True
    # A longer sequence (eg, an arrow key): consume its remaining bytes so
    # they do not linger in the input buffer for the next prompt
    for _ in range(_ESCAPE_SEQUENCE_MAX_BYTES - 1):
        if not select.select([sys.stdin], [], [], 0)[0]:
            break
        if not os.read(fd, 1):
            break
    return False


def _poll_escape_key_windows() -> bool:
    import msvcrt

    if not msvcrt.kbhit():  # type: ignore
        return False
    # Arrow keys and other special keys arrive as \x00/\xe0 prefixes, so a
    # bare \x1b is a lone ESC (mirrors ask._read_hotkey_windows)
    return msvcrt.getwch() == "\x1b"  # type: ignore


def _make_encode_progress() -> tuple[
    Callable[[float, float | None], None], Callable[[], None], Callable[[], bool]
]:
    """Returns (on_progress, finish, escape_requested) for the encode.

    `on_progress(done_seconds, total_seconds_or_None)` redraws the progress
    line in place and polls stdin for ESC; `finish()` terminates the line
    with a newline and must be called unconditionally after the transcode,
    success or failure; `escape_requested()` reports whether a lone ESC was
    seen, for use as part of the encode's cancel check.
    """
    started_at = time.monotonic()
    last_print_at = 0.0
    finished = False
    escape_seen = False

    def show_progress(done_seconds: float, total_seconds: float | None) -> None:
        nonlocal last_print_at, escape_seen
        if not escape_seen and _poll_escape_key():
            escape_seen = True
        now = time.monotonic()
        at_total = total_seconds is not None and done_seconds >= total_seconds
        if now - last_print_at < _ENCODE_PROGRESS_MIN_INTERVAL and not at_total:
            return
        last_print_at = now
        elapsed = now - started_at
        line = f"{Ansi.LINE_HOME}{COL_DIM_ITALICS}Encoding {_padded_encode_time(done_seconds)}"
        if total_seconds:
            line += f" / {duration_string(total_seconds)}"
            line += f" ({min(done_seconds / total_seconds, 1.0):.0%})"
            if elapsed >= _ENCODE_PROGRESS_ETA_MIN_ELAPSED and 0 < done_seconds < total_seconds:
                eta = elapsed / done_seconds * (total_seconds - done_seconds)
                eta = int(round(eta / _ENCODE_PROGRESS_ETA_ROUNDING_SECONDS)) * _ENCODE_PROGRESS_ETA_ROUNDING_SECONDS
                line += f" {COL_DIM}(eta: {duration_string(max(eta, 0))}){COL_DEFAULT}"
        else:
            line += f" {COL_DIM}(elapsed: {duration_string(elapsed)}){COL_DEFAULT}"
        print(f"{line}{Ansi.RESET}{Ansi.ERASE_REST_OF_LINE}", end="", flush=True)

    def finish() -> None:
        nonlocal finished
        if not finished:
            finished = True
            print()

    def escape_requested() -> bool:
        return escape_seen

    return show_progress, finish, escape_requested


def _write_staged_output(
    state: State,
    artifacts: EnhanceArtifacts,
    destination: Path,
    metadata: AppMetadata,
) -> str:
    staging: Path | None = None
    try:
        staging = _make_staging_path(destination)
        source_suffix = artifacts.audio_path.suffix.lower()
        if source_suffix in COPY_AUDIO_SUFFIXES:
            printt("Adding metadata...")
            error = AppMetadata.save_to_mp4(
                metadata,
                str(artifacts.audio_path),
                str(staging),
            )
        else:
            show_progress, finish_progress, escape_requested = _make_encode_progress()
            with _cbreak_terminal():
                Interrupts().set("enhancing")
                try:
                    error = SoundFileUtil.transcode_to_aac_at(
                        str(artifacts.audio_path),
                        str(staging),
                        state.prefs.aac_bitrate,
                        cancel_check=lambda: escape_requested() or Interrupts().did_interrupt,
                        on_progress=show_progress,
                    )
                finally:
                    finish_progress()
                    Interrupts().clear()
            if not error:
                printt("Adding metadata...")
                error = AppMetadata.save_to_mp4(metadata, str(staging))
        if error:
            return error
        printt("Verifying metadata...")
        try:
            readback = AppMetadata.load_from_file(str(staging))
        except Exception as exception:
            return f"Could not verify staged audiobook metadata: {make_error_string(exception)}"
        if readback is None:
            return "Could not verify staged audiobook metadata"
        os.replace(staging, destination)
        return ""
    except Exception as exception:
        return f"Could not create enhanced audiobook: {make_error_string(exception)}"
    finally:
        if staging is not None:
            try:
                staging.unlink(missing_ok=True)
            except OSError:
                pass


def create_output(state: State, overwrite: bool = False) -> None:
    artifacts, error = _selected_artifacts(state)
    if artifacts is None:
        ask.ask_error(error)
        return
    snapshot = make_enhance_state(state.prefs.enhance_audio_path)
    if snapshot.book is None:
        if snapshot.timed_phrases_valid:
            ask.ask_error(
                snapshot.book_error
                or (
                    "Source text required. The alignment was built from a book that is no "
                    "longer present; re-enter the source text (its alignment will be redone)."
                )
            )
        else:
            ask.ask_error(snapshot.book_error or "Source text required.")
        return
    timed_phrases, timed_error = load_timed_phrases(artifacts)
    if timed_phrases is None:
        ask.ask_error(timed_error or "Align source text with transcription before creating the output.")
        return
    if not timed_phrases:
        ask.ask_error("Alignment has no timed text segments. Align source text with transcription first.")
        return

    try:
        destination = artifacts.expected_output_path(snapshot.book)
    except ValueError as exception:
        ask.ask_error(str(exception))
        return
    if not overwrite and destination.exists() and not ask.ask_confirm(
        f"Replace the existing enhanced audiobook at {destination}? ",
        echo_yes=True,
    ):
        return

    metadata_timed_phrases: list[AppMetadataTextSegment] = list(timed_phrases)
    metadata = AppMetadata(
        timed_phrases=metadata_timed_phrases,
        title=snapshot.book.title or artifacts.audio_path.stem,
        version=ABR_VERSION,
        bookmark_indices=[],
        raw_text="",
        has_break_audio=False,
        project_snapshot={},
        sections=enhance_text.make_app_metadata_sections(
            snapshot.book,
            len(timed_phrases),
        ),
        type="conversion",
    )
    saving_line = (
        "Creating audio file with added custom metadata "
        f"{COL_DIM_ITALICS}(ESC to cancel){COL_DEFAULT}"
    )
    print_accent_separator(saving_line)
    output_error = _write_staged_output(state, artifacts, destination, metadata)
    if output_error == "Interrupted":
        # A user cancellation (ESC or Ctrl-C) is reported by the transcode
        # path as exactly "Interrupted"; show it as feedback, not an error
        print_feedback("Interrupted")
        return
    if output_error:
        ask.ask_error(output_error)
        return

    # print_feedback adds the nominal pause so the menu redraw doesn't
    # clear the "Saved" line before it can be read.
    print_feedback(
        f"\n{COL_ACCENT}Saved {COL_DEFAULT}{text_util.make_terminal_hyperlink(str(destination), is_file=True)}",
        no_preformat=True,
    )
    # These hints are followed by the menu redraw, which clears the screen;
    # the default 2-second hint animation is not long enough to read them.
    # Shown together so the user only has to press enter once.
    hints.show_hints_if_necessary(
        state.prefs,
        [app_hint_util.make_player_hint(), HINT_ENHANCE_ORPHANS],
        and_prompt=True,
    )


def review_discontinuities(state: State) -> None:
    snapshot = make_enhance_state(state.prefs.enhance_audio_path)
    if snapshot.artifacts is None:
        ask.ask_error("Align source text before reviewing unmatched lines.")
        return

    if snapshot.can_review_alignment:
        # Use the same saved alignment that triggered the post-align prompt,
        # even when an older enhanced output exists.
        timed_phrases, error = load_timed_phrases(snapshot.artifacts)
        audio_path = snapshot.artifacts.audio_path
    elif snapshot.output_valid and snapshot.expected_output_path is not None:
        timed_phrases, error = load_output_timed_phrases(snapshot.expected_output_path)
        audio_path = snapshot.expected_output_path
    else:
        ask.ask_error(
            snapshot.output_error or snapshot.timed_phrases_error
            or "Align source text before reviewing unmatched lines."
        )
        return

    if timed_phrases is None:
        ask.ask_error(error)
        return
    audio_duration = AudioMetaUtil.get_audio_duration(str(audio_path))
    result = run_content_textual_app(
        UnmatchedLinesApp(state.project, timed_phrases, audio_path, audio_duration)
    )
    if not isinstance(result, ContentAppCompleted):
        ask.ask_error(result.message)


def clear_selection(state: State) -> None:
    current = state.prefs.enhance_audio_path
    if not current:
        return
    snapshot = make_enhance_state(current)
    errors: list[str] = []

    if (
        snapshot.artifacts is not None
        and any(path.exists() for path in snapshot.artifacts.temporary_paths)
        and ask.ask_confirm("Also delete the intermediate files created by this workflow?")
    ):
        errors.extend(delete_temporary_files(snapshot.artifacts))

    state.prefs.enhance_audio_path = ""
    save_error = state.prefs.save()
    if save_error:
        state.prefs.enhance_audio_path = current
        errors.append(f"Could not save the cleared audiobook selection: {save_error}")

    if errors:
        errors.append(
            "Reselecting the source audiobook makes any retained sibling work files discoverable again."
        )
        ask.ask_error("\n".join(errors))
