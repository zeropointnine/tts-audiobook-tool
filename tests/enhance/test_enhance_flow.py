from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tts_audiobook_tool.app_types import (
    Book,
    BookSection,
    BookSegmentationSettings,
    ConcreteWord,
    FileDialogType,
    SegmentationStrategy,
)
from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.enhance import enhance_flow, enhance_menu
from tts_audiobook_tool.textual.content_textual_app import ContentAppCompleted, ContentAppUnavailable, EditorClosed
from tts_audiobook_tool.enhance.enhance_artifacts import (
    EnhanceArtifacts,
    load_transcription,
    save_book,
    save_timed_phrases,
    save_transcription,
)
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.sound_picker_screen import SoundPickerScreen


def make_book(source_kind: str = "plain_text") -> Book:
    return Book(
        sections=[BookSection([PhraseGroup([Phrase("Hello.", Reason.SENTENCE)])], "One")],
        title="Book",
        text_source_kind=source_kind,
        audio_source_kind="pre_existing",
        segmentation_settings=BookSegmentationSettings(),
    )


def make_state(audio_path: Path | None = None):
    prefs = Prefs(hints={}, enhance_audio_path=str(audio_path) if audio_path else "")
    project = SimpleNamespace(
        max_words=55,
        segmentation_strategy=SegmentationStrategy.SENTENCE_PLUS,
        language_code="en",
        dialog_segmentation=False,
    )
    return SimpleNamespace(prefs=prefs, project=project)


def prepare(tmp_path: Path, source_kind="plain_text"):
    audio = tmp_path / "novel.mp3"
    audio.write_bytes(b"audio")
    artifacts = EnhanceArtifacts.from_audio_path(audio)
    assert save_book(artifacts, make_book(source_kind)) == ""
    state = make_state(audio)
    return state, artifacts


def silence_ui(monkeypatch):
    monkeypatch.setattr(enhance_flow, "printt", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(enhance_flow, "print_accent_separator", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(enhance_flow, "print_feedback", lambda *_args, **_kwargs: None)


def test_select_audio_saves_directory_before_validation_and_selection_after(tmp_path: Path, monkeypatch) -> None:
    old = tmp_path / "old.m4b"
    selected = tmp_path / "sub" / ".." / "selected.mp3"
    normalized = tmp_path / "selected.mp3"
    normalized.write_bytes(b"audio")
    state = make_state(old)
    saves: list[tuple[str, str]] = []

    def validate(path):
        assert path == normalized
        assert saves == [(str(tmp_path), str(old))]
        return ""

    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(selected))
    monkeypatch.setattr(enhance_flow, "_validate_audio", validate)
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: None))
    monkeypatch.setattr(
        state.prefs, "save",
        lambda: saves.append((state.prefs.last_enhanced_dir, state.prefs.enhance_audio_path)) or "",
    )

    enhance_flow.select_audio(state)

    assert state.prefs.enhance_audio_path == str(normalized)
    assert saves == [(str(tmp_path), str(old)), (str(tmp_path), str(normalized))]


@pytest.mark.parametrize("valid_audio", [False, True])
def test_select_audio_remembers_rejected_selection_folder(tmp_path: Path, monkeypatch, valid_audio: bool) -> None:
    # Neither a validation error nor declining the metadata prompt switches the audio,
    # but the next picker opens in the folder the user chose from.
    new_dir = tmp_path / "other"
    new_dir.mkdir()
    old = tmp_path / "old.m4b"
    state = make_state(old)
    selections = iter([str(new_dir / "candidate.mp3"), ""])
    starts: list[str] = []

    def pick(*_args, initialdir, **_kwargs):
        starts.append(initialdir)
        return next(selections)

    save = Mock(return_value="")
    monkeypatch.setattr(state.prefs, "save", save)
    monkeypatch.setattr(enhance_flow, "_ask_file_path", pick)
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "" if valid_audio else "Invalid audio")
    monkeypatch.setattr(enhance_flow.ask, "ask_error", Mock())
    monkeypatch.setattr(AppMetadata, "load_from_file", Mock(return_value=object()))
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", Mock(return_value=False))

    enhance_flow.select_audio(state)
    enhance_flow.select_audio(state)

    assert state.prefs.last_enhanced_dir == str(new_dir)
    assert state.prefs.enhance_audio_path == str(old)
    assert starts == [str(tmp_path), str(new_dir)]
    save.assert_called_once_with()


def test_select_audio_keeps_a_symlinked_audio_path(tmp_path: Path, monkeypatch) -> None:
    # The link is validated by its own suffix and the work files and output
    # go beside it, rather than beside its (here suffixless) target elsewhere
    target_dir = tmp_path / "store"
    target_dir.mkdir()
    (target_dir / "blob").write_bytes(b"audio")
    link = tmp_path / "novel.mp3"
    try:
        os.symlink(target_dir / "blob", link)
    except (OSError, NotImplementedError) as error:  # eg, Windows without the symlink privilege
        pytest.skip(f"can't create symlinks: {error}")
    state = make_state()
    validated: list[Path] = []
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(link))
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda path: validated.append(path) or "")
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: None))
    monkeypatch.setattr(state.prefs, "save", lambda: "")

    enhance_flow.select_audio(state)

    assert validated == [link]
    assert state.prefs.enhance_audio_path == str(link)
    assert state.prefs.last_enhanced_dir == str(tmp_path)


@pytest.mark.parametrize("clear_first", [False, True])
def test_select_audio_preserves_existing_work_files(tmp_path: Path, monkeypatch, clear_first: bool) -> None:
    audio = tmp_path / "novel.mp3"
    audio.write_bytes(b"audio")
    artifacts = EnhanceArtifacts.from_audio_path(audio)
    assert save_book(artifacts, make_book()) == ""
    assert save_transcription(artifacts, [ConcreteWord(0, 0.5, "hello", 1)]) == ""
    assert save_timed_phrases(artifacts, [TimedPhrase("Hello.", 0, 0.5)]) == ""
    original_files = {path: path.read_bytes() for path in artifacts.temporary_paths}

    # Both switching from another book and reselecting after Clear must resume
    # the work already stored alongside the newly selected audio file.
    state = make_state(audio if clear_first else tmp_path / "other.mp3")
    monkeypatch.setattr(state.prefs, "save", lambda: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args: False)
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(audio))
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: None))
    if clear_first:
        enhance_flow.clear_selection(state)
        assert state.prefs.enhance_audio_path == ""
        assert all(path.read_bytes() == contents for path, contents in original_files.items())

    enhance_flow.select_audio(state)

    assert state.prefs.enhance_audio_path == str(audio)
    assert all(path.read_bytes() == contents for path, contents in original_files.items())


def test_select_audio_notifies_when_parallel_output_already_exists(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "novel.mp3"
    audio.write_bytes(b"audio")
    artifacts = EnhanceArtifacts.from_audio_path(audio)
    artifacts.epub_output_path.write_bytes(b"existing output")  # suffix unknowable pre-book
    shown: list[tuple[object, bool]] = []
    state = make_state(audio)
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: None))
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(audio))
    monkeypatch.setattr(
        enhance_flow.hints, "show_hint", lambda hint, **kwargs: shown.append((hint, kwargs.get("and_prompt")))
    )
    monkeypatch.setattr(state.prefs, "save", lambda: "")

    enhance_flow.select_audio(state)

    assert state.prefs.enhance_audio_path == str(audio)
    assert len(shown) == 1
    hint, and_prompt = shown[0]
    assert and_prompt is True
    assert hint.heading == "FYI"
    assert "An enhanced audiobook already exists" in hint.text
    assert str(artifacts.epub_output_path) in hint.heading + hint.text
    assert "review" in hint.text


def test_select_audio_save_failure_restores_previous_selection(tmp_path: Path, monkeypatch) -> None:
    old = tmp_path / "old.m4b"
    selected = tmp_path / "selected.mp3"
    selected.write_bytes(b"audio")
    state = make_state(old)
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(selected))
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: None))
    monkeypatch.setattr(state.prefs, "save", lambda: "disk full")
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)

    enhance_flow.select_audio(state)

    assert state.prefs.enhance_audio_path == str(old)
    assert state.prefs.last_enhanced_dir == str(tmp_path)
    assert "disk full" in errors[0]


def test_select_text_remembers_missing_source_directory(tmp_path: Path, monkeypatch) -> None:
    # The source directory is saved even if the typed file does not exist.
    state, _artifacts = prepare(tmp_path)
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", Mock())
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(tmp_path / "missing.txt"))
    save = Mock(return_value="")
    monkeypatch.setattr(state.prefs, "save", save)

    def show_error(_message):
        save.assert_called_once_with()
        assert state.prefs.last_text_dir == str(tmp_path)

    error = Mock(side_effect=show_error)
    monkeypatch.setattr(enhance_flow.ask, "ask_error", error)

    enhance_flow.select_text(state)

    error.assert_called_once()


def test_select_text_atomically_replaces_book_then_invalidates_timed_cache(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    source = tmp_path / "source.txt"
    source.write_text("Replacement", encoding="utf-8")
    words = [ConcreteWord(0, 0.5, "hello", 1)]
    assert save_transcription(artifacts, words) == ""
    original_transcription = artifacts.transcription_path.read_bytes()
    assert save_timed_phrases(artifacts, [TimedPhrase("old", 0, 0)]) == ""
    replacement = make_book("plain_text")
    replacement.title = "Replacement"
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(source))
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(enhance_flow.enhance_text, "import_source_book", lambda *_args: replacement)
    # Failing to save picker history must not block importing a valid source.
    monkeypatch.setattr(state.prefs, "save", lambda: "disk full")

    enhance_flow.select_text(state)

    assert artifacts.book_path.exists()
    assert artifacts.transcription_path.read_bytes() == original_transcription
    cached_words, error = load_transcription(artifacts)
    assert error == ""
    assert cached_words is not None
    assert [(word.start, word.end, word.word, word.probability) for word in cached_words] == [
        (0, 0.5, "hello", 1)
    ]
    assert not artifacts.timed_phrases_path.exists()
    assert state.prefs.last_text_dir == str(tmp_path)


def test_failed_book_save_preserves_old_book_and_timed_cache(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    source = tmp_path / "source.txt"
    source.write_text("Replacement", encoding="utf-8")
    original = artifacts.book_path.read_bytes()
    assert save_timed_phrases(artifacts, [TimedPhrase("old", 0, 0)]) == ""
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(enhance_flow, "run_picker", lambda _picker: str(source))
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(enhance_flow.enhance_text, "import_source_book", lambda *_args: make_book())
    monkeypatch.setattr(state.prefs, "save", lambda: "")
    monkeypatch.setattr(enhance_flow, "save_book", lambda *_args: "disk full")
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)

    enhance_flow.select_text(state)

    assert artifacts.book_path.read_bytes() == original
    assert artifacts.timed_phrases_path.exists()
    assert errors == ["disk full"]


@pytest.mark.parametrize("dialog_type", list(FileDialogType))
@pytest.mark.parametrize("which", ["audio", "text"])
def test_path_prompts_follow_file_dialog_preference(
        tmp_path: Path, monkeypatch, dialog_type: FileDialogType, which: str,
) -> None:
    # Each preference opens only its own UI; the Textual picker and tkinter dialog
    # get the prompt's file filters and start in the remembered directory
    state, _artifacts = prepare(tmp_path)
    state.prefs.file_dialog_type = dialog_type
    state.prefs.last_enhanced_dir = str(tmp_path)
    state.prefs.last_text_dir = str(tmp_path)
    calls: dict[str, object] = {}
    monkeypatch.setattr(enhance_flow, "run_picker", lambda picker: calls.setdefault("tui", picker) and "")
    monkeypatch.setattr(enhance_flow.ask, "ask_console_path", lambda *a, **kw: calls.setdefault("console", (a, kw)) and "")
    monkeypatch.setattr(enhance_flow.ask, "ask_file_path", lambda *a, **kw: calls.setdefault("gui", (a, kw)) and "")
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)

    if which == "audio":
        enhance_flow.select_audio(state)
        picker_class, filters, filetypes = SoundPickerScreen, enhance_flow.AUDIO_FILTERS, enhance_flow.AUDIO_FILETYPES
        console_message, title = "Enter source audiobook file path: ", "Select audiobook file"
    else:
        enhance_flow.select_text(state)
        picker_class, filters, filetypes = PickerScreen, enhance_flow.TEXT_FILTERS, enhance_flow.TEXT_FILETYPES
        console_message, title = "Enter text or EPUB file path: ", "Select text or EPUB file"

    expected = {FileDialogType.TUI: "tui", FileDialogType.CONSOLE: "console", FileDialogType.GUI: "gui"}
    assert list(calls) == [expected[dialog_type]]
    if dialog_type is FileDialogType.TUI:
        picker = calls["tui"]
        assert type(picker) is picker_class
        assert picker.spec == PickSpec.choose_file(filters=filters)  # type: ignore[attr-defined]
        assert picker.dialog_title == title  # type: ignore[attr-defined]
        assert picker._location == tmp_path.absolute()  # type: ignore[attr-defined]
    elif dialog_type is FileDialogType.CONSOLE:
        assert calls["console"] == ((console_message,), {})
    else:
        args, kwargs = calls["gui"]  # type: ignore[misc]
        assert args == (console_message, title)
        assert kwargs == {"filetypes": filetypes, "initialdir": str(tmp_path)}


@pytest.mark.parametrize("which", ["audio", "text"])
def test_picker_filters_match_suffixes_case_insensitively(which: str) -> None:
    # The default filter lists exactly the accepted suffixes, in any case
    if which == "audio":
        default, accepted = enhance_flow.AUDIO_FILTERS[0], enhance_flow.SUPPORTED_AUDIO_SUFFIXES
    else:
        default, accepted = enhance_flow.TEXT_FILTERS[0], {".txt", ".epub"}
    assert all(default(Path(f"book{suffix.upper()}")) for suffix in accepted)
    assert not default(Path("book.wav" if which == "text" else "book.txt"))


def test_transcription_heading_has_exactly_one_blank_line_before_progress(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    state, _ = prepare(tmp_path)
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: False)

    def show_first_progress(*_args):
        print("TRANSCRIPTION_START")
        return None

    monkeypatch.setattr(
        enhance_flow.enhance_alignment, "transcribe_to_words", show_first_progress
    )
    enhance_flow.transcribe(state)

    output = enhance_flow.text_util.strip_ansi_codes(capsys.readouterr().out)
    assert "Transcribing audio (This may take some time...)\n\nTRANSCRIPTION_START\n" in output


def test_transcription_success_saves_sibling_and_invalidates_timing(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    state.project.language_code = "fr"
    assert save_timed_phrases(artifacts, [TimedPhrase("old", 0, 0)]) == ""
    words = [ConcreteWord(0.0, 0.5, "hello", 1.0)]
    calls = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(
        enhance_flow.enhance_alignment, "transcribe_to_words",
        lambda *args: calls.append(args) or words,
    )
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.transcribe(state)

    assert calls == [(str(artifacts.audio_path), state.prefs, "fr")]
    assert artifacts.transcription_path.exists()
    assert not artifacts.timed_phrases_path.exists()


def test_transcription_prompt_chains_alignment_and_output_only_if_accepted(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "epub")
    words = [ConcreteWord(0.0, 0.5, "hello", 1.0)]
    timed = [TimedPhrase("Hello.", 0.0, 0.5), TimedPhrase("orphan", 0.0, 0.0)]
    prompts: list[str] = []
    outputs: list[Path] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.enhance_alignment, "transcribe_to_words", lambda *_args: words)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: (timed, False))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda _state, _artifacts, path, _meta: outputs.append(path) or "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda message, *, echo_yes=False: prompts.append(message) or True)
    monkeypatch.setattr(enhance_flow.hints, "show_hints_if_necessary", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.transcribe(state)

    assert prompts == [
        'When transcription is finished, perform force-alignment step and create the ".abr.m4b" file? ',
        "Review orphaned lines now? ",
    ]
    assert artifacts.transcription_path.exists()
    assert artifacts.timed_phrases_path.exists()
    assert outputs == [artifacts.epub_output_path]


def test_transcription_declined_chain_saves_only_transcription(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    prompts: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.enhance_alignment, "transcribe_to_words", lambda *_args: [ConcreteWord(0, 0.5, "hello", 1)])
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda message, *, echo_yes: prompts.append(message) or False)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: pytest.fail("must not align"))
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.transcribe(state)

    assert prompts == ['When transcription is finished, perform force-alignment step and create the ".abr.m4a" file? ']
    assert artifacts.transcription_path.exists()
    assert not artifacts.timed_phrases_path.exists()


def test_transcription_chained_alignment_interruption_preserves_existing_output(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    artifacts.flat_output_path.write_bytes(b"old output")
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.enhance_alignment, "transcribe_to_words", lambda *_args: [ConcreteWord(0, 0.5, "hello", 1)])
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: ([], True))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.transcribe(state)

    assert artifacts.transcription_path.exists()
    assert not artifacts.timed_phrases_path.exists()
    assert artifacts.flat_output_path.read_bytes() == b"old output"


def test_transcription_without_book_transcribes_without_chain_prompt(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    artifacts.book_path.unlink()
    prompts: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.enhance_alignment, "transcribe_to_words", lambda *_args: [ConcreteWord(0, 0.5, "hello", 1)])
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda message: prompts.append(message) or pytest.fail("must not confirm"))
    monkeypatch.setattr(enhance_flow.hints, "show_hint_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.transcribe(state)

    assert prompts == []
    assert artifacts.transcription_path.exists()


def test_transcription_error_preserves_previous_cache(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    old = [ConcreteWord(0.0, 0.5, "old", 1.0)]
    assert save_transcription(artifacts, old) == ""
    before = artifacts.transcription_path.read_bytes()
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        enhance_flow.enhance_alignment,
        "transcribe_to_words",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("worker died")),
    )
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)
    silence_ui(monkeypatch)

    enhance_flow.transcribe(state)

    assert artifacts.transcription_path.read_bytes() == before
    assert "worker died" in errors[0]


def metadata() -> AppMetadata:
    return AppMetadata(
        timed_phrases=[TimedPhrase("Hello", 0.0, 1.0)],
        title="Book",
        version=4,
        bookmark_indices=[],
        raw_text="",
        has_break_audio=False,
        project_snapshot={},
        sections=[],
    )


@pytest.mark.no_ffmpeg_exe
@pytest.mark.parametrize("source_name", ["Hörbuch.mp3", "book.flac"])
def test_staged_output_reencodes_real_audio_and_replaces_existing_output(
    tmp_path: Path, source_name: str
) -> None:
    # End to end without mocks: decode, AAC writer, Mutagen ABR tag, staged
    # replacement over an existing output. Every handle on the source,
    # staging, and destination files must be closed by then (Windows).
    from audio_fixture_support import assert_no_handles, sine, write_encoded
    import soundfile as sf

    folder = tmp_path / "Bücher"
    folder.mkdir()
    source = folder / source_name
    if source.suffix == ".mp3":
        write_encoded(source, sine(440, 44100, 3.0), 44100, codec="libmp3lame")
    else:
        sf.write(str(source), sine(440, 48000, 3.0), 48000, subtype="PCM_16")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.flat_output_path
    destination.write_bytes(b"old output")
    state = make_state(source)
    state.prefs.aac_bitrate = "64k"

    assert enhance_flow._write_staged_output(state, artifacts, destination, metadata()) == ""

    readback = AppMetadata.load_from_file(str(destination))
    assert readback is not None
    from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil
    assert AudioMetaUtil.get_audio_duration(str(destination)) == pytest.approx(3.0, abs=0.05)
    assert sorted(path.name for path in folder.iterdir()) == sorted([source.name, destination.name])
    assert_no_handles(source, destination, *folder.iterdir())


@pytest.mark.no_ffmpeg_exe
def test_staged_output_decode_failure_preserves_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "book.mp3"
    source.write_bytes(b"not an mp3" * 100)
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.flat_output_path
    destination.write_bytes(b"known-good")

    error = enhance_flow._write_staged_output(make_state(source), artifacts, destination, metadata())

    assert error
    assert destination.read_bytes() == b"known-good"
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted([source.name, destination.name])


def test_staged_output_copies_m4a_without_reencoding(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "book.m4a"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.flat_output_path
    state = make_state(source)
    transcode = Mock(return_value="")
    monkeypatch.setattr(enhance_flow.SoundFileUtil, "transcode_to_aac_at", transcode)

    def save_meta(_meta, src, dest=""):
        Path(dest).write_bytes(Path(src).read_bytes() + b"+meta")
        return ""

    monkeypatch.setattr(AppMetadata, "save_to_mp4", staticmethod(save_meta))
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: metadata()))

    assert enhance_flow._write_staged_output(state, artifacts, destination, metadata()) == ""
    assert destination.read_bytes() == b"source+meta"
    transcode.assert_not_called()


def test_staged_output_transcodes_mp3_with_bitrate_and_strips_via_helper(tmp_path: Path, monkeypatch, capsys) -> None:
    source = tmp_path / "book.mp3"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.epub_output_path
    state = make_state(source)
    calls: list[tuple[str, str, str]] = []

    def transcode(src, dest, bitrate, cancel_check=None, on_progress=None):
        calls.append((src, dest, bitrate))
        Path(dest).write_bytes(b"aac")
        if on_progress is not None:
            on_progress(1.5, 3.0)
            on_progress(3.0, 3.0)
        return ""

    monkeypatch.setattr(enhance_flow.SoundFileUtil, "transcode_to_aac_at", transcode)
    monkeypatch.setattr(AppMetadata, "save_to_mp4", staticmethod(lambda *_args, **_kwargs: ""))
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: metadata()))

    assert enhance_flow._write_staged_output(state, artifacts, destination, metadata()) == ""
    assert destination.read_bytes() == b"aac"
    assert calls[0][0] == str(source)
    assert calls[0][2] == state.prefs.aac_bitrate
    # The encode progress line and the phase labels are user-visible feedback
    output = enhance_flow.text_util.strip_ansi_codes(capsys.readouterr().out)
    assert "Encoding" in output
    assert "100%" in output
    assert "Adding metadata..." in output
    assert "Verifying metadata..." in output


def test_staged_output_terminates_progress_line_when_transcode_fails(tmp_path: Path, monkeypatch, capsys) -> None:
    # The in-place progress line must be newline-terminated even on failure,
    # or the error feedback would garble onto it
    source = tmp_path / "book.mp3"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.epub_output_path

    def transcode(src, dest, bitrate, cancel_check=None, on_progress=None):
        if on_progress is not None:
            on_progress(1.0, 3.0)
        return "encode failed"

    monkeypatch.setattr(enhance_flow.SoundFileUtil, "transcode_to_aac_at", transcode)

    assert enhance_flow._write_staged_output(make_state(source), artifacts, destination, metadata()) == "encode failed"
    raw = capsys.readouterr().out
    assert "Encoding" in enhance_flow.text_util.strip_ansi_codes(raw)
    assert raw.endswith("\n")


def test_encode_progress_caps_percent_and_omits_eta_when_done_exceeds_total(monkeypatch, capsys) -> None:
    # Decoded audio can overshoot the container's nominal duration; the
    # readout must cap at 100% and must not show a negative ETA
    clock = [1000.0]
    monkeypatch.setattr(enhance_flow, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    show_progress, _finish, _escape_requested = enhance_flow._make_encode_progress()
    clock[0] += 20.0  # past the ETA gate
    show_progress(10.0, 3.0)
    output = enhance_flow.text_util.strip_ansi_codes(capsys.readouterr().out)
    assert "(100%)" in output
    assert "eta:" not in output


def _install_fake_stdin(monkeypatch, byte_stream: list[bytes], *, tty: bool = True):
    """A stdin whose scripted bytes become readable one at a time, so the
    ESC poll sees exactly the keypresses under test."""
    stdin = SimpleNamespace(
        queue=list(byte_stream),
        isatty=lambda: tty,
        fileno=lambda: 0,
    )
    monkeypatch.setattr(enhance_flow.sys, "stdin", stdin)

    class FakeSelect:
        @staticmethod
        def select(rlist, wlist, elist, timeout=None):
            return ([stdin] if stdin.queue else [], [], [])

    monkeypatch.setattr(enhance_flow, "select", FakeSelect)
    monkeypatch.setattr("os.read", lambda _fd, n: stdin.queue.pop(0)[:n] if stdin.queue else b"")
    return stdin


@pytest.mark.parametrize("byte_stream,expected", [
    ([], False),                        # no keypress waiting
    ([b"\x1b"], True),                  # lone ESC
    ([b"\x1b", b"[", b"A"], False),    # arrow key: ESC is the head of a sequence
    ([b"x"], False),                    # stray keystroke, discarded
])
def test_poll_escape_key_posix(monkeypatch, byte_stream, expected) -> None:
    monkeypatch.setattr(enhance_flow.sys, "platform", "posix")
    stdin = _install_fake_stdin(monkeypatch, byte_stream)
    assert enhance_flow._poll_escape_key() is expected
    if byte_stream and byte_stream[0] == b"\x1b" and len(byte_stream) > 1:
        assert stdin.queue == []  # the whole sequence is consumed


def test_poll_escape_key_posix_stray_key_then_esc(monkeypatch) -> None:
    monkeypatch.setattr(enhance_flow.sys, "platform", "posix")
    _install_fake_stdin(monkeypatch, [b"x", b"\x1b"])
    assert enhance_flow._poll_escape_key() is False
    assert enhance_flow._poll_escape_key() is True


def test_poll_escape_key_posix_non_tty_is_ignored(monkeypatch) -> None:
    monkeypatch.setattr(enhance_flow.sys, "platform", "posix")
    stdin = _install_fake_stdin(monkeypatch, [b"\x1b"], tty=False)
    assert enhance_flow._poll_escape_key() is False
    assert stdin.queue == [b"\x1b"]  # untouched


def test_poll_escape_key_windows(monkeypatch) -> None:
    monkeypatch.setattr(enhance_flow.sys, "platform", "win32")
    queue = ["\x1b"]
    fake_msvcrt = SimpleNamespace(
        kbhit=lambda: bool(queue),
        getwch=lambda: queue.pop(0),
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    assert enhance_flow._poll_escape_key() is True
    queue.append("\x00")  # special-key prefix, eg an arrow key
    assert enhance_flow._poll_escape_key() is False
    assert enhance_flow._poll_escape_key() is False  # nothing waiting


def test_staged_output_esc_interrupt_preserves_existing_output(tmp_path: Path, monkeypatch) -> None:
    # A lone ESC seen by the progress callback must trip the cancel check,
    # abort the encode, and leave any existing output untouched
    source = tmp_path / "book.mp3"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.epub_output_path
    destination.write_bytes(b"known-good")
    monkeypatch.setattr(enhance_flow.sys, "platform", "posix")
    _install_fake_stdin(monkeypatch, [b"\x1b"])

    def transcode(src, dest, bitrate, cancel_check=None, on_progress=None):
        Path(dest).write_bytes(b"partial")
        if on_progress is not None:
            on_progress(1.0, 3.0)
        assert cancel_check is not None and cancel_check()
        return "Interrupted"

    monkeypatch.setattr(enhance_flow.SoundFileUtil, "transcode_to_aac_at", transcode)

    assert enhance_flow._write_staged_output(make_state(source), artifacts, destination, metadata()) == "Interrupted"
    assert destination.read_bytes() == b"known-good"
    assert list(tmp_path.glob(".book.abr.*.m4b")) == []
    assert not enhance_flow.Interrupts().did_interrupt  # cleared after the encode


def test_create_output_reports_interruption_as_feedback(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "plain_text")
    assert save_timed_phrases(artifacts, [TimedPhrase("Hello.", 0.0, 0.5)]) == ""
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: "Interrupted")
    silence_ui(monkeypatch)
    feedback: list[str] = []
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "print_feedback", lambda message, **_kwargs: feedback.append(message))
    monkeypatch.setattr(enhance_flow.ask, "ask_error", lambda message: errors.append(message))

    enhance_flow.create_output(state)

    assert feedback == ["Interrupted"]
    assert errors == []


def test_failed_staging_preserves_existing_output(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "book.mp3"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.flat_output_path
    destination.write_bytes(b"known-good")
    state = make_state(source)
    monkeypatch.setattr(
        enhance_flow.SoundFileUtil,
        "transcode_to_aac_at",
        lambda *_args, **_kwargs: "ffmpeg failed",
    )

    assert "ffmpeg failed" in enhance_flow._write_staged_output(state, artifacts, destination, metadata())
    assert destination.read_bytes() == b"known-good"
    assert list(tmp_path.glob(".book.abr.*.m4a")) == []


def test_metadata_exception_preserves_existing_output(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "book.m4a"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.flat_output_path
    destination.write_bytes(b"known-good")
    state = make_state(source)
    monkeypatch.setattr(
        AppMetadata,
        "save_to_mp4",
        staticmethod(lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("tag failed"))),
    )

    error = enhance_flow._write_staged_output(state, artifacts, destination, metadata())

    assert "tag failed" in error
    assert destination.read_bytes() == b"known-good"


def test_final_replace_failure_preserves_existing_output(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "book.m4a"
    source.write_bytes(b"source")
    artifacts = EnhanceArtifacts.from_audio_path(source)
    destination = artifacts.flat_output_path
    destination.write_bytes(b"known-good")
    state = make_state(source)

    def save_meta(_meta, src, dest=""):
        Path(dest).write_bytes(Path(src).read_bytes() + b"+meta")
        return ""

    monkeypatch.setattr(AppMetadata, "save_to_mp4", staticmethod(save_meta))
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: metadata()))
    monkeypatch.setattr(
        enhance_flow.os,
        "replace",
        lambda *_args: (_ for _ in ()).throw(OSError("rename failed")),
    )

    error = enhance_flow._write_staged_output(state, artifacts, destination, metadata())

    assert "rename failed" in error
    assert destination.read_bytes() == b"known-good"


def test_alignment_requires_transcription_before_prompting(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args: pytest.fail("must not confirm"))
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: pytest.fail("must not align"))

    enhance_flow.align_source_text(state)

    assert errors and "transcription" in errors[0]
    assert not artifacts.timed_phrases_path.exists()


def test_manual_alignment_declines_output_and_saves_timed_phrases(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    assert save_transcription(artifacts, [ConcreteWord(0, 0.5, "hello", 1)]) == ""
    prompts: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda message, *, echo_yes: prompts.append(message) or False)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: ([TimedPhrase("Hello.", 0, 0.5)], False))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))
    silence_ui(monkeypatch)

    enhance_flow.align_source_text(state)

    assert prompts == ['Create the ".abr.m4a" file when alignment is finished? ']
    assert artifacts.timed_phrases_path.exists()
    assert not artifacts.flat_output_path.exists()


@pytest.mark.parametrize("review_now", [False, True])
def test_alignment_without_create_still_prompts_orphan_review_after_save(tmp_path: Path, monkeypatch, review_now: bool) -> None:
    state, artifacts = prepare(tmp_path)
    assert save_transcription(artifacts, [ConcreteWord(0, 0.5, "hello", 1)]) == ""
    prompts: list[str] = []
    reviewed = []
    timed = [TimedPhrase("Hello.", 0.0, 0.5), TimedPhrase("orphan", 0.0, 0.0)]
    def confirm(message: str, *, echo_yes: bool=False) -> bool:
        prompts.append(message)
        is_review = message.startswith("Review")
        # Review opens a full-screen editor; Create prints alignment progress.
        assert echo_yes is not is_review
        return is_review and review_now  # always decline Create

    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", confirm)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: (timed, False))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))
    # Exercise the real review operation: accepting the prompt must work before Create.
    monkeypatch.setattr(enhance_flow.AudioMetaUtil, "get_audio_duration", lambda _path: 65.0)
    monkeypatch.setattr(enhance_flow, "run_content_textual_app", lambda app: reviewed.append(app) or ContentAppCompleted(EditorClosed()))
    monkeypatch.setattr(enhance_flow.ask, "ask_error", lambda message: pytest.fail(message))
    silence_ui(monkeypatch)

    enhance_flow.align_source_text(state)

    assert prompts == ['Create the ".abr.m4a" file when alignment is finished? ', "Review orphaned lines now? "]
    assert artifacts.timed_phrases_path.exists()
    assert not artifacts.flat_output_path.exists()
    # Declining immediate review must still offer it on the next menu render.
    snapshot = enhance_flow.make_enhance_state(state.prefs.enhance_audio_path)
    items = enhance_menu.build_items(state, snapshot)
    # The optional items sit under an "Options" menu subheader (index 5).
    assert "Review unmatched lines" in items[6].label
    assert "(1 of 2 lines)" in items[6].label
    if not review_now:
        assert not reviewed
        items[6].handler(state, items[6])
    assert len(reviewed) == 1
    assert reviewed[0].audio_path == artifacts.audio_path
    assert [(p.text, p.time_start, p.time_end) for p in reviewed[0].timed_phrases] == [
        (p.text, p.time_start, p.time_end) for p in timed
    ]


def test_manual_alignment_yes_creates_epub_output(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "epub")
    assert save_transcription(artifacts, [ConcreteWord(0, 0.5, "hello", 1)]) == ""
    prompts: list[str] = []
    outputs: list[Path] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda message, *, echo_yes=False: prompts.append(message) or True)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: ([TimedPhrase("Hello.", 0, 0.5)], False))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda _state, _artifacts, path, _meta: outputs.append(path) or "")
    monkeypatch.setattr(enhance_flow.hints, "show_hints_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.align_source_text(state)

    # No orphans in the alignment, so no orphan-review prompt.
    assert prompts == ['Create the ".abr.m4b" file when alignment is finished? ']
    assert artifacts.timed_phrases_path.exists()
    assert outputs == [artifacts.epub_output_path]


def test_create_uses_saved_alignment_and_section_metadata_without_realigning(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "plain_text")
    timed = [TimedPhrase("Hello.", 0.0, 0.5)]
    assert save_timed_phrases(artifacts, timed) == ""
    captured: list[tuple[Path, AppMetadata]] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: pytest.fail("must not realign"))
    monkeypatch.setattr(
        enhance_flow,
        "_write_staged_output",
        lambda _state, _artifacts, path, meta: captured.append((path, meta)) or "",
    )
    monkeypatch.setattr(enhance_flow.hints, "show_hints_if_necessary", lambda *_args, **_kwargs: None)
    silence_ui(monkeypatch)

    enhance_flow.create_output(state)

    assert artifacts.timed_phrases_path.exists()
    assert captured[0][0] == artifacts.flat_output_path
    assert captured[0][1].raw_text == ""
    assert captured[0][1].type == "conversion"
    assert [(item.start_index, item.end_index) for item in captured[0][1].sections] == [(0, 1)]


def test_create_output_batches_player_and_orphan_hints_behind_one_prompt(tmp_path: Path, monkeypatch) -> None:
    # Neither hint has been shown yet, so both should print but the user
    # should only have to press enter once before the menu redraw.
    state, artifacts = prepare(tmp_path, "plain_text")
    assert save_timed_phrases(artifacts, [TimedPhrase("Hello.", 0.0, 0.5)]) == ""
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: "")
    prompts: list[bool] = []
    monkeypatch.setattr(
        enhance_flow.ask, "ask_enter_to_continue", lambda *_args, **_kwargs: prompts.append(True)
    )
    silence_ui(monkeypatch)

    enhance_flow.create_output(state)

    assert prompts == [True]
    assert state.prefs.get_hint("player")
    assert state.prefs.get_hint("enhance_orphans")


def test_align_interruption_preserves_prior_cache_and_does_not_create_output(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "epub")
    assert save_transcription(artifacts, [ConcreteWord(0.0, 0.5, "hello", 1.0)]) == ""
    old = [TimedPhrase("Old", 0, 0.2)]
    assert save_timed_phrases(artifacts, old) == ""
    before = artifacts.timed_phrases_path.read_bytes()
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: ([], True))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))
    silence_ui(monkeypatch)

    enhance_flow.align_source_text(state)

    assert artifacts.timed_phrases_path.read_bytes() == before
    assert not artifacts.epub_output_path.exists()


def test_create_with_missing_book_and_cached_alignment_explains_stale_state(
    tmp_path: Path, monkeypatch
) -> None:
    state, artifacts = prepare(tmp_path, "plain_text")
    artifacts.book_path.unlink()
    assert save_timed_phrases(artifacts, [TimedPhrase("Hello.", 0.0, 0.5)]) == ""
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args: pytest.fail("must not confirm"))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))

    enhance_flow.create_output(state)

    assert errors == [
        "Source text required. The alignment was built from a book that is no "
        "longer present; re-enter the source text (its alignment will be redone)."
    ]
    assert not artifacts.flat_output_path.exists()


@pytest.mark.parametrize("cache", ["missing", "corrupt", "empty"])
def test_create_rejects_invalid_alignment_without_touching_output(tmp_path: Path, monkeypatch, cache: str) -> None:
    state, artifacts = prepare(tmp_path)
    artifacts.flat_output_path.write_bytes(b"old output")
    if cache == "corrupt":
        artifacts.timed_phrases_path.write_bytes(b"not pickle")
    elif cache == "empty":
        assert save_timed_phrases(artifacts, []) == ""
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args: pytest.fail("must not confirm"))
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: pytest.fail("must not align"))
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))

    enhance_flow.create_output(state)

    assert errors and ("timed" in errors[0] or "Alignment" in errors[0])
    assert artifacts.flat_output_path.read_bytes() == b"old output"


def test_create_existing_output_requires_confirmation(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    assert save_timed_phrases(artifacts, [TimedPhrase("Hello.", 0, 0.5)]) == ""
    artifacts.flat_output_path.write_bytes(b"old output")
    confirmations: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda message, *, echo_yes: confirmations.append(message) or False)
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))

    enhance_flow.create_output(state)

    assert confirmations == [f"Replace the existing enhanced audiobook at {artifacts.flat_output_path}? "]
    assert artifacts.flat_output_path.read_bytes() == b"old output"


def test_align_failure_and_save_failure_preserve_existing_cache(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    assert save_transcription(artifacts, [ConcreteWord(0, 0.5, "hello", 1)]) == ""
    assert save_timed_phrases(artifacts, [TimedPhrase("old", 0, 0.5)]) == ""
    original = artifacts.timed_phrases_path.read_bytes()
    artifacts.flat_output_path.write_bytes(b"old output")
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow, "_validate_audio", lambda _path: "")
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)
    monkeypatch.setattr(enhance_flow, "_write_staged_output", lambda *_args: pytest.fail("must not write"))
    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: (_ for _ in ()).throw(RuntimeError("align failed")))
    silence_ui(monkeypatch)

    enhance_flow.align_source_text(state)
    assert "align failed" in errors.pop()
    assert artifacts.timed_phrases_path.read_bytes() == original

    monkeypatch.setattr(enhance_flow.enhance_text, "align_book", lambda *_args: ([TimedPhrase("new", 0, 0.5)], False))
    monkeypatch.setattr(enhance_flow, "save_timed_phrases", lambda *_args: "disk full")
    enhance_flow.align_source_text(state)
    assert errors == ["disk full"]
    assert artifacts.timed_phrases_path.read_bytes() == original
    assert artifacts.flat_output_path.read_bytes() == b"old output"


def test_review_prefers_current_alignment_over_older_output(tmp_path: Path, monkeypatch) -> None:
    # Re-aligning must review the same phrases counted by the post-align prompt.
    state, artifacts = prepare(tmp_path, "plain_text")
    artifacts.flat_output_path.write_bytes(b"final")
    cached = [TimedPhrase("New text", 0, 0), TimedPhrase("Extra line", 0, 0)]
    assert save_timed_phrases(artifacts, cached) == ""
    embedded = metadata()
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: embedded))
    monkeypatch.setattr(
        enhance_flow.AudioMetaUtil, "get_audio_duration",
        lambda path: 123.0 if path == str(artifacts.audio_path) else pytest.fail("wrong audio path"),
    )
    reviewed = []
    monkeypatch.setattr(enhance_flow, "run_content_textual_app", lambda app: reviewed.append(app) or ContentAppCompleted(EditorClosed()))
    monkeypatch.setattr(enhance_flow.ask, "ask_enter_to_continue", lambda: pytest.fail("must not pause separately"))

    enhance_flow.review_discontinuities(state)

    assert len(reviewed) == 1
    assert reviewed[0].project is state.project
    assert reviewed[0].audio_path == artifacts.audio_path
    assert reviewed[0].audio_duration == 123.0
    assert [(p.text, p.time_start, p.time_end) for p in reviewed[0].timed_phrases] == [
        (p.text, p.time_start, p.time_end) for p in cached
    ]


@pytest.mark.parametrize("cache_kind", ["missing", "corrupt", "empty"])
def test_review_falls_back_to_embedded_output_metadata(tmp_path: Path, monkeypatch, cache_kind: str) -> None:
    # A finished output remains reviewable when the intermediate cache is unusable.
    state, artifacts = prepare(tmp_path, "plain_text")
    if cache_kind == "corrupt":
        artifacts.timed_phrases_path.write_bytes(b"not a pickle")
    elif cache_kind == "empty":
        assert save_timed_phrases(artifacts, []) == ""
    artifacts.flat_output_path.write_bytes(b"final")
    embedded = metadata()
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: embedded))
    monkeypatch.setattr(enhance_flow.AudioMetaUtil, "get_audio_duration", lambda _path: 65.0)
    reviewed = []
    monkeypatch.setattr(enhance_flow, "run_content_textual_app", lambda app: reviewed.append(app) or ContentAppCompleted(EditorClosed()))

    enhance_flow.review_discontinuities(state)

    assert len(reviewed) == 1
    assert reviewed[0].audio_path == artifacts.flat_output_path
    assert reviewed[0].audio_duration == 65.0
    assert reviewed[0].timed_phrases == embedded.timed_phrases


def test_review_reports_textual_unavailable(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    artifacts.flat_output_path.write_bytes(b"final")
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: metadata()))
    monkeypatch.setattr(enhance_flow.AudioMetaUtil, "get_audio_duration", lambda _path: None)
    monkeypatch.setattr(enhance_flow, "run_content_textual_app", lambda app: ContentAppUnavailable("No terminal"))
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)

    enhance_flow.review_discontinuities(state)

    assert errors == ["No terminal"]


def test_review_reports_unreadable_output_without_pausing(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "plain_text")
    artifacts.flat_output_path.write_bytes(b"not metadata")
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: None))
    errors: list[str] = []
    monkeypatch.setattr(enhance_flow.ask, "ask_error", errors.append)
    monkeypatch.setattr(
        enhance_flow.ask,
        "ask_enter_to_continue",
        lambda: (_ for _ in ()).throw(AssertionError("must not pause separately")),
    )

    enhance_flow.review_discontinuities(state)

    assert errors and "metadata" in errors[0]


def test_clear_with_output_deletes_only_work_files_and_saves_empty_path(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path, "plain_text")
    artifacts.audio_path.write_bytes(b"audio")
    artifacts.flat_output_path.write_bytes(b"final")
    assert save_transcription(artifacts, []) == ""
    assert save_timed_phrases(artifacts, []) == ""
    monkeypatch.setattr(AppMetadata, "load_from_file", staticmethod(lambda _path: metadata()))
    confirmations: list[str] = []
    monkeypatch.setattr(
        enhance_flow.ask,
        "ask_confirm",
        lambda message: confirmations.append(message) or True,
    )
    saved: list[str] = []
    monkeypatch.setattr(state.prefs, "save", lambda: saved.append(state.prefs.enhance_audio_path) or "")

    enhance_flow.clear_selection(state)

    assert confirmations == ["Also delete the intermediate files created by this workflow?"]
    assert all(not path.exists() for path in artifacts.temporary_paths)
    assert artifacts.audio_path.exists()
    assert artifacts.flat_output_path.exists()
    assert state.prefs.enhance_audio_path == ""
    assert saved == [""]


def test_clear_without_output_still_prompts_when_work_files_exist(tmp_path: Path, monkeypatch) -> None:
    state, artifacts = prepare(tmp_path)
    confirmations: list[str] = []
    monkeypatch.setattr(
        enhance_flow.ask,
        "ask_confirm",
        lambda message: confirmations.append(message) or True,
    )
    monkeypatch.setattr(state.prefs, "save", lambda: "")

    enhance_flow.clear_selection(state)

    assert confirmations == ["Also delete the intermediate files created by this workflow?"]
    assert not artifacts.book_path.exists()


def test_clear_skips_prompt_when_no_work_files_exist(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "novel.mp3"
    audio.write_bytes(b"audio")
    state = make_state(audio)
    confirm = Mock(return_value=True)
    monkeypatch.setattr(enhance_flow.ask, "ask_confirm", confirm)
    monkeypatch.setattr(state.prefs, "save", lambda: "")

    enhance_flow.clear_selection(state)

    confirm.assert_not_called()
