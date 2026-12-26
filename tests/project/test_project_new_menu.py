"""
Regression coverage for the "Enter the path to an empty directory:" prompt.

A path to an existing *file* must be rejected with a clean error string, not
raise NotADirectoryError out of State.make_and_set_new_project. The plain
"Make new project" flow has no try/except around that call, so before the
guard existed it crashed the app; the ABR flow swallowed it into an errno
message.
"""

from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tts_audiobook_tool import ask
from tts_audiobook_tool.app_types import SegmentationStrategy, SttVariant
from tts_audiobook_tool.app_types.app_metadata import AppMetadata
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.voice import Voice, VoiceCrop
from tts_audiobook_tool.constants import (
    PROJECT_IMAGES_SUBDIR,
    PROJECT_JSON_FILE_NAME,
    PROJECT_SOUND_SEGMENTS_SUBDIR,
    PROJECT_SPEC_VERSION,
    PROJECT_TEXT_EPUB_FILE_NAME,
    PROJECT_TEXT_FILE_NAME,
    PROJECT_TEXT_RAW_FILE_NAME,
    PROJECT_VOICE_SUBDIR,
)
from tts_audiobook_tool.menus.project_new_menu import ProjectNewMenu
from tts_audiobook_tool.menus import project_new_menu as project_new_menu_module
from tts_audiobook_tool.project_support.project_text_io_util import ProjectTextIOUtil
from tts_audiobook_tool.project_support.project_transfer_util import ProjectTransferUtil
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.speaker_assign.speaker_assign_file_util import SpeakerAssignFileUtil
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.state import State


@contextmanager
def _quiet_project_setter():
    """Silences the model/whitelist side effects of State.project = ..."""
    with patch("tts_audiobook_tool.tts.Tts.set_model_params_using_project"), \
            patch("tts_audiobook_tool.tts.Tts.bind_project"), \
            patch("tts_audiobook_tool.state.Whitelist"):
        yield


def _make_state() -> State:
    state = State.for_worker(Prefs(project_dir="", stt_variant=SttVariant.DISABLED))
    with _quiet_project_setter():
        state.project = Project(dir_path="")
    return state


def _stub_prompt(monkeypatch, path: str) -> None:
    monkeypatch.setattr(ProjectNewMenu, "ask_new_project_dir_path", staticmethod(lambda *_args, **_kwargs: path))


def _stub_abr_prompt(monkeypatch, path: str) -> None:
    monkeypatch.setattr(ProjectNewMenu, "ask_abr_file_path", staticmethod(lambda *_args, **_kwargs: path))


def _stub_preserve_text_prompt(monkeypatch, answer: bool, prompts: list[str] | None = None) -> None:
    """Stubs the confirmation to preserve book text and assignments."""
    def confirm(message: str = "", *, echo_yes: bool = False) -> bool:
        if prompts is not None:
            prompts.append(message)
        return answer

    monkeypatch.setattr(ask, "ask_confirm", confirm)


def _collect_exits(monkeypatch) -> tuple[list[str], list[int]]:
    """Records the two ways the ABR flow can end: an error, or a press-enter wait."""
    errors: list[str] = []
    continues: list[int] = []
    monkeypatch.setattr(ask, "ask_error", lambda message: errors.append(message))
    monkeypatch.setattr(ask, "ask_enter_to_continue", lambda *_args, **_kwargs: continues.append(1))
    return errors, continues


def _collect_feedback(monkeypatch) -> list[str]:
    feedback: list[str] = []
    monkeypatch.setattr(project_new_menu_module, "print_feedback", lambda message, **_kwargs: feedback.append(message))
    return feedback


# --- State.make_and_set_new_project ---

def test_make_and_set_new_project_rejects_a_file_path(tmp_path):
    state = _make_state()
    file_path = tmp_path / "not_a_directory.flac"
    file_path.write_text("")

    error = state.make_and_set_new_project(str(file_path))

    assert error == f"Not a directory: {file_path}"
    assert list(tmp_path.iterdir()) == [file_path]


def test_make_and_set_new_project_rejects_a_non_empty_directory(tmp_path):
    state = _make_state()
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "existing.txt").write_text("")

    assert state.make_and_set_new_project(str(occupied)) == "Directory is not empty"


def test_make_and_set_new_project_creates_a_missing_directory(tmp_path):
    state = _make_state()
    target = tmp_path / "new_project"

    with _quiet_project_setter():
        error = state.make_and_set_new_project(str(target))

    assert error == ""
    assert (target / PROJECT_SOUND_SEGMENTS_SUBDIR).is_dir()


# --- Menu flows that prompt for the directory ---

def test_make_new_project_reports_file_path_instead_of_raising(monkeypatch, tmp_path, prefs_path):
    state = _make_state()
    file_path = tmp_path / "not_a_directory.flac"
    file_path.write_text("")
    errors, _ = _collect_exits(monkeypatch)
    _stub_prompt(monkeypatch, str(file_path))

    # Even an invalid project destination is remembered before validation runs.
    create = state.make_and_set_new_project

    def check_history_then_create(path):
        assert json.loads(prefs_path.read_text(encoding="utf-8"))["last_project_dir"] == str(tmp_path)
        return create(path)

    monkeypatch.setattr(state, "make_and_set_new_project", check_history_then_create)

    assert ProjectNewMenu.make_new_project(state) is False
    assert errors == [f"Not a directory: {file_path}"]
    assert list(tmp_path.iterdir()) == [file_path]


def test_make_new_project_using_abr_reports_file_path_instead_of_errno(monkeypatch, tmp_path):
    state = _make_state()
    file_path = tmp_path / "not_a_directory.flac"
    file_path.write_text("")
    errors, _ = _collect_exits(monkeypatch)
    _stub_prompt(monkeypatch, str(file_path))

    _stub_abr_prompt(monkeypatch, str(file_path))
    monkeypatch.setattr(
        project_new_menu_module.AppMetadata,
        "load_from_file",
        staticmethod(lambda _path: SimpleNamespace(project_snapshot={"version": 2, "max_words": 50})),
    )

    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert errors == [f"Not a directory: {file_path}"]
    assert list(tmp_path.iterdir()) == [file_path]


# --- Cancellation of the path prompts ---

def test_abr_flow_reports_cancelled_when_the_abr_prompt_is_cancelled(monkeypatch, tmp_path):
    state = _make_state()
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    _, continues = _collect_exits(monkeypatch)
    feedback = _collect_feedback(monkeypatch)
    _stub_prompt(monkeypatch, str(dest_dir))
    # The file prompt is asked first; canceling it records no picker history.
    _stub_abr_prompt(monkeypatch, "")

    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert feedback == ["\nCancelled"]
    assert continues == []
    assert state.prefs.last_project_dir == ""
    assert list(dest_dir.iterdir()) == []


def test_abr_flow_reports_cancelled_when_the_directory_prompt_is_cancelled(monkeypatch, tmp_path):
    state = _make_state()
    _, continues = _collect_exits(monkeypatch)
    feedback = _collect_feedback(monkeypatch)
    # The file prompt passes validation first, so the flow reaches the
    # directory prompt; canceling that records no picker history.
    _stub_abr_prompt(monkeypatch, str(tmp_path / "book.abr.flac"))
    monkeypatch.setattr(
        project_new_menu_module.AppMetadata,
        "load_from_file",
        staticmethod(lambda _path: SimpleNamespace(project_snapshot={"version": 2, "max_words": 50})),
    )
    _stub_prompt(monkeypatch, "")

    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert feedback == ["\nCancelled"]
    assert continues == []
    assert state.prefs.last_project_dir == ""


def test_abr_flow_asks_for_the_abr_file_before_the_directory(monkeypatch, tmp_path):
    # The file prompt comes first, so a missing or invalid ABR snapshot is
    # reported before the user has picked a destination.
    state = _make_state()
    order: list[str] = []

    def ask_abr(*_args, **_kwargs):
        order.append("abr")
        return str(tmp_path / "book.abr.flac")

    def ask_dir(*_args, **_kwargs):
        order.append("dir")
        return ""

    monkeypatch.setattr(ProjectNewMenu, "ask_abr_file_path", staticmethod(ask_abr))
    monkeypatch.setattr(ProjectNewMenu, "ask_new_project_dir_path", staticmethod(ask_dir))
    monkeypatch.setattr(
        project_new_menu_module.AppMetadata,
        "load_from_file",
        staticmethod(lambda _path: SimpleNamespace(project_snapshot={"version": 2, "max_words": 50})),
    )
    errors, _ = _collect_exits(monkeypatch)

    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert order == ["abr", "dir"]  # cancelled at the directory prompt
    assert not errors


def test_abr_flow_does_not_add_a_second_enter_prompt_after_a_validation_error(monkeypatch, tmp_path):
    state = _make_state()
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    errors, continues = _collect_exits(monkeypatch)
    feedback = _collect_feedback(monkeypatch)
    _stub_prompt(monkeypatch, str(dest_dir))
    _stub_abr_prompt(monkeypatch, str(tmp_path / "notes.txt"))

    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert errors == ["Please select a .flac, .m4a, or .m4b file"]
    assert continues == []  # ask_error already waits for enter
    assert feedback == []


# --- Project cloned from an ABR file ---

def _run_abr_import(
    monkeypatch,
    tmp_path,
    state,
    source_dir: str | None = None,
) -> list[str]:
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    _stub_prompt(monkeypatch, str(dest_dir))
    _stub_abr_prompt(monkeypatch, str(tmp_path / "book.abr.flac"))
    monkeypatch.setattr(
        project_new_menu_module.AppMetadata,
        "load_from_file",
        staticmethod(lambda _path: SimpleNamespace(project_snapshot={
            "dir_path": source_dir if source_dir is not None else str(tmp_path / "source_project"),
            "language_code": "en",
        })),
    )
    errors, _ = _collect_exits(monkeypatch)

    assert ProjectNewMenu.make_new_project_using_abr(state) is True, errors
    return errors


# --- Supporting files for a project cloned from another computer ---

def test_abr_import_explains_a_source_project_that_is_not_here(monkeypatch, tmp_path, capsys):
    """
    The settings travelled without the voice samples they refer to. Saying so is
    the difference between a confusingly empty project and a user who knows what
    still has to be copied over.
    """
    state = _make_state()

    with _quiet_project_setter():
        _run_abr_import(monkeypatch, tmp_path, state)

    output = capsys.readouterr().out
    assert "not available on this computer" in output
    assert "Import the book text" in output
    # No voice references, so there is nothing voice-related to ask for.
    assert "The project's book text was not copied" in output
    assert "Copy these voice files" not in output


def test_abr_import_lists_the_voice_files_to_copy_by_hand(monkeypatch, tmp_path, capsys):
    # With no source project, the user is told which files the imported
    # settings refer to and exactly where in the new project they belong.
    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 4,
        "source_dir_display": "C:\\Users\\lee\\mybook",
        "voice_references": [{"file_name": "narrator.flac", "transcript": ""}],
    })
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True, errors

    output = capsys.readouterr().out
    assert "voice samples and book text were not copied" in output
    assert "C:\\Users\\lee\\mybook" in output
    assert str(tmp_path / "dest" / PROJECT_VOICE_SUBDIR) in output
    assert "    narrator.flac" in output


def test_abr_import_names_the_directory_files_were_copied_from(monkeypatch, tmp_path, capsys):
    # The source may be inferred from the ABR file's location rather than
    # recorded, so a successful copy still says where the files came from.
    state = _make_state()
    source_dir = tmp_path / "source_project"
    (source_dir / PROJECT_VOICE_SUBDIR).mkdir(parents=True)
    (source_dir / PROJECT_VOICE_SUBDIR / "narrator.flac").write_bytes(b"voice")
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 4,
        "source_dir_display": str(source_dir),
        "voice_references": [{"file_name": "narrator.flac", "transcript": ""}],
    })
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True, errors

    output = capsys.readouterr().out
    assert "not available on this computer" not in output
    assert "Copied supporting files from" in output
    assert str(source_dir) in output
    assert "- voice/narrator.flac" in output
    assert "Copy these voice files" not in output


# --- Display images, referenced from the copied text ---

def _make_source_project_with_images(source_dir) -> Project:
    """A saved project whose text refers to two images, one of which is missing."""
    project = Project(dir_path=str(source_dir))
    groups = [
        PhraseGroup([Phrase("One.", Reason.SENTENCE)], images_before=["img-0001.jpg"]),
        PhraseGroup([Phrase("Two.", Reason.SENTENCE)], images_after=["img-0002.png", "img-0003.jpg"]),
    ]
    assert ProjectTextIOUtil.set_phrase_groups_and_save(
        project, groups, SegmentationStrategy.SENTENCE_PLUS, 50, "en", "One. Two.",
    ) == ""
    images_dir = source_dir / PROJECT_IMAGES_SUBDIR
    images_dir.mkdir()
    (images_dir / "img-0001.jpg").write_bytes(b"cover")
    (images_dir / "img-0002.png").write_bytes(b"insert")
    return project


def _assert_images_transferred(source_dir, dest_dir, output: str) -> None:
    assert (dest_dir / PROJECT_IMAGES_SUBDIR / "img-0001.jpg").read_bytes() == b"cover"
    assert (dest_dir / PROJECT_IMAGES_SUBDIR / "img-0002.png").read_bytes() == b"insert"
    assert str(source_dir / PROJECT_IMAGES_SUBDIR / "img-0003.jpg") in output
    assert "Re-apply formatting and images from EPUB" in output


def test_new_project_from_current_project_copies_its_images(monkeypatch, tmp_path, capsys):
    # The copied text keeps its image references, so the image files must
    # come along too, or every export of the new project reports them missing
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _make_source_project_with_images(source_dir)
    state = _make_state()
    with _quiet_project_setter():
        state.set_existing_project(str(source_dir))
    dest_dir = tmp_path / "dest"
    _stub_prompt(monkeypatch, str(dest_dir))
    _stub_preserve_text_prompt(monkeypatch, True)
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project(state, migrate_current_settings=True) is True

    assert not errors
    assert state.project.dir_path == str(dest_dir)
    assert state.project.phrase_groups[0].images_before == ["img-0001.jpg"]
    _assert_images_transferred(source_dir, dest_dir, capsys.readouterr().out)


def _write_speaker_assignment_files(source_dir: Path) -> list[Path]:
    project_dir = str(source_dir)
    paths = [
        Path(SpeakerAssignFileUtil.roster_path(project_dir)),
        Path(SpeakerAssignFileUtil.attributions_path(project_dir)),
        Path(SpeakerAssignFileUtil.voices_path(project_dir)),
    ]
    paths[0].parent.mkdir()
    for path in paths:
        # The clone treats these artifacts as opaque files.
        path.write_bytes(b"{}")
    return [path.relative_to(source_dir) for path in paths]


def test_new_project_from_current_project_preserves_text_and_assignments_when_confirmed(monkeypatch, tmp_path):
    # Answering Y carries the segmented book and its speaker assignments over.
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _make_source_project_with_images(source_dir)
    assignment_files = _write_speaker_assignment_files(source_dir)
    state = _make_state()
    with _quiet_project_setter():
        state.set_existing_project(str(source_dir))
    dest_dir = tmp_path / "dest"
    _stub_prompt(monkeypatch, str(dest_dir))
    _stub_preserve_text_prompt(monkeypatch, True)
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project(state, migrate_current_settings=True) is True

    assert not errors
    assert (dest_dir / PROJECT_TEXT_FILE_NAME).exists()
    assert len(state.project.phrase_groups) == 2
    for path in assignment_files:
        assert (dest_dir / path).read_bytes() == (source_dir / path).read_bytes()


def test_new_project_from_current_project_skips_text_and_assignments_when_declined(monkeypatch, tmp_path, capsys):
    # Answering anything but Y clones settings/voices only: no text files, no
    # images, and no speaker assignments or markers/ranges from the old book.
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _make_source_project_with_images(source_dir)
    _write_speaker_assignment_files(source_dir)
    state = _make_state()
    with _quiet_project_setter():
        state.set_existing_project(str(source_dir))
    voice = Voice("narrator.flac", "Narrator sample")
    state.project.voice_references = [voice]
    voice_dir = source_dir / PROJECT_VOICE_SUBDIR
    voice_dir.mkdir(exist_ok=True)
    (voice_dir / voice.file_name).write_bytes(b"voice")
    state.project.markers = {1}
    state.project.generate_range_string = "1-2"
    state.project.realtime_line_range = (0, 1)
    prompts: list[str] = []
    _stub_preserve_text_prompt(monkeypatch, False, prompts)
    dest_dir = tmp_path / "dest"
    _stub_prompt(monkeypatch, str(dest_dir))
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project(state, migrate_current_settings=True) is True

    assert not errors
    assert len(prompts) == 1
    assert "also preserve book text" in prompts[0]
    assert "speaker assignments" in prompts[0]
    assert str(source_dir) in prompts[0]
    assert state.project.phrase_groups == []
    assert state.project.markers == set()
    assert state.project.generate_range_string == ""
    assert state.project.realtime_line_range is None
    assert json.loads((dest_dir / PROJECT_JSON_FILE_NAME).read_text(encoding="utf-8"))["markers"] == []
    assert not (dest_dir / PROJECT_TEXT_FILE_NAME).exists()
    assert not (dest_dir / PROJECT_TEXT_RAW_FILE_NAME).exists()
    assert not (dest_dir / PROJECT_TEXT_EPUB_FILE_NAME).exists()
    assert not (dest_dir / PROJECT_IMAGES_SUBDIR).exists()
    assert not Path(SpeakerAssignFileUtil.dir_path(str(dest_dir))).exists()
    assert state.project.voice_references == [voice]
    assert (dest_dir / PROJECT_VOICE_SUBDIR / voice.file_name).read_bytes() == b"voice"
    assert "Import the book text" not in capsys.readouterr().out


def test_new_project_from_current_project_does_not_prompt_without_text(monkeypatch, tmp_path):
    # A current project with no text gets no preserve prompt at all.
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    state = _make_state()
    with _quiet_project_setter():
        state.set_existing_project(str(source_dir))
    monkeypatch.setattr(
        ask, "ask_confirm",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not prompt")),
    )
    _stub_prompt(monkeypatch, str(tmp_path / "dest"))
    _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project(state, migrate_current_settings=True) is True


def test_plain_new_project_does_not_prompt_about_preserving_text(monkeypatch, tmp_path):
    # Only the "using current project's settings" variant asks; a plain new
    # project never prompts about text.
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _make_source_project_with_images(source_dir)
    state = _make_state()
    with _quiet_project_setter():
        state.set_existing_project(str(source_dir))
    monkeypatch.setattr(
        ask, "ask_confirm",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not prompt")),
    )
    _stub_prompt(monkeypatch, str(tmp_path / "dest"))
    _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project(state) is True


def test_abr_import_copies_the_images_its_text_refers_to(monkeypatch, tmp_path, capsys):
    # The ABR snapshot holds no text; image references arrive with the copied
    # project_text.json, and their files come from the same source project
    source_dir = tmp_path / "source_project"
    source_dir.mkdir()
    _make_source_project_with_images(source_dir)
    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 5, "source_dir_display": str(source_dir), "language_code": "en",
    })
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True, errors

    output = capsys.readouterr().out
    assert f"- {PROJECT_IMAGES_SUBDIR}/ (2 images)" in output
    _assert_images_transferred(source_dir, tmp_path / "dest", output)


@pytest.mark.parametrize(
    ("copy_text", "marker", "expected_markers"),
    [(True, 1, [1]), (True, 2, []), (False, 1, [])],
    ids=["valid", "past-last-index", "missing-text"],
)
def test_abr_import_validates_markers_against_copied_text(
    monkeypatch, tmp_path, capsys, copy_text, marker, expected_markers,
):
    # The snapshot has no text, so marker 1 is valid only once both lines are loaded.
    source_dir = tmp_path / "source_project"
    if copy_text:
        source_dir.mkdir()
        _make_source_project_with_images(source_dir)
    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": PROJECT_SPEC_VERSION,
        "source_dir_display": str(source_dir),
        "markers": [marker],
    })
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True, errors

    assert len(state.project.phrase_groups) == (2 if copy_text else 0)
    assert state.project.markers == set(expected_markers)
    settings = json.loads((tmp_path / "dest" / PROJECT_JSON_FILE_NAME).read_text(encoding="utf-8"))
    assert settings["markers"] == expected_markers
    assert capsys.readouterr().out.count("File cut points invalid") == (0 if expected_markers else 1)


# --- Old and damaged ABR settings snapshots ---


def _stub_abr_snapshot(monkeypatch, tmp_path, snapshot):
    _stub_prompt(monkeypatch, str(tmp_path / "dest"))
    _stub_abr_prompt(monkeypatch, str(tmp_path / "book.abr.flac"))
    metadata = AppMetadata.get_from_json_string(json.dumps({
        "version": 2,
        "text_segments": [{"text": "Hello", "time_start": 0, "time_end": 1}],
        "project_snapshot": snapshot,
    }))
    assert isinstance(metadata, AppMetadata)
    monkeypatch.setattr(project_new_menu_module.AppMetadata, "load_from_file", lambda _path: metadata)


def test_abr_import_migrates_old_flat_settings_before_selecting(monkeypatch, tmp_path):
    state = _make_state()
    snapshot = {
        "version": 2,
        "fish_s2_voice_file_name": ["narrator.flac"],
        "fish_s2_temperature": 0.75,
        "fish_s2_seed": 42,
        "fish_s2_server_concurrent_requests": 3,
    }
    _stub_abr_snapshot(monkeypatch, tmp_path, snapshot)
    errors, _ = _collect_exits(monkeypatch)
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True
    assert not errors
    assert state.project.get_model_setting("fish_s2_sglomni", "file_name") == ["narrator.flac"]
    assert state.project.get_model_setting("fish_s2_sglomni", "temperature") == 0.75
    assert state.project.get_model_setting("fish_s2_local", "seed") == 42
    assert state.project.get_model_setting("fish_s2_sglomni", "concurrent_requests") == 3
    assert state.prefs.project_dir == str(tmp_path / "dest")


def test_abr_import_silently_assigns_missing_target_kinds(monkeypatch, tmp_path, capsys):
    # An imported snapshot's untyped targets get their kind at import, without a
    # notice, and the new project is written (and reloads) typed
    from tts_audiobook_tool.app_types.model_target import ModelTarget

    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 5,
        "voice_references": [{"file_name": "", "transcript": "", "room_reverb": "off",
                              "loras": {"omnivoice_local": {"target": "owner/repo/lora"}}}],
        "model_settings": {"models": {"qwen3tts_local": {"parameters": {"target": "/models/q3"}}}, "shared": {}},
    })
    errors, _ = _collect_exits(monkeypatch)
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True, errors

    assert "/models/q3" not in capsys.readouterr().out
    saved = json.loads((tmp_path / "dest" / "project.json").read_text())
    assert saved["model_settings"]["models"]["qwen3tts_local"]["parameters"]["target_type"] == "local"
    assert saved["voice_references"][0]["loras"]["omnivoice_local"]["target_type"] == "hf"
    assert state.project.get_model_target("qwen3tts_local") == ModelTarget.local("/models/q3")


def test_abr_import_rejects_junk_snapshot_without_creating_project(monkeypatch, tmp_path):
    state = _make_state()
    previous = state.project
    _stub_abr_snapshot(monkeypatch, tmp_path, {"settings": {}})
    errors, _ = _collect_exits(monkeypatch)
    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert "no recognizable project settings" in errors[0]
    assert not (tmp_path / "dest").exists()
    assert state.project is previous and state.prefs.project_dir == ""


def test_abr_import_without_snapshot_refuses_before_creating_project(monkeypatch, tmp_path, capsys):
    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {})
    errors, _ = _collect_exits(monkeypatch)
    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert "does not contain project snapshot data" in errors[0]
    assert not (tmp_path / "dest").exists()


def test_abr_import_reports_invalid_metadata_not_old_version(monkeypatch, tmp_path):
    state = _make_state()
    _stub_prompt(monkeypatch, str(tmp_path / "dest"))
    _stub_abr_prompt(monkeypatch, str(tmp_path / "book.abr.flac"))
    monkeypatch.setattr(project_new_menu_module.AppMetadata, "load_from_file", lambda _path: None)
    monkeypatch.setattr(ProjectTransferUtil, "load_raw_abr_metadata_string", lambda _path: "{bad json")
    errors, _ = _collect_exits(monkeypatch)
    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert errors[0].startswith("Invalid ABR metadata:")
    assert not (tmp_path / "dest").exists()


def test_abr_import_does_not_copy_files_from_cwd_without_source(monkeypatch, tmp_path, capsys):
    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 2, "fish_s2_voice_file_name": ["narrator.flac"],
    })
    monkeypatch.chdir(tmp_path)
    (tmp_path / "narrator.flac").write_bytes(b"unrelated")
    _collect_exits(monkeypatch)
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True
    assert not (tmp_path / "dest" / "narrator.flac").exists()
    assert not (tmp_path / "dest" / PROJECT_VOICE_SUBDIR / "narrator.flac").exists()
    assert "does not record which project" in capsys.readouterr().out


def test_abr_import_copy_failure_keeps_previous_project_selected(monkeypatch, tmp_path):
    state = _make_state()
    previous = state.project
    source = tmp_path / "source"
    (source / PROJECT_VOICE_SUBDIR).mkdir(parents=True)
    (source / PROJECT_VOICE_SUBDIR / "narrator.flac").write_bytes(b"voice")
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 2, "dir_path": str(source), "fish_s2_voice_file_name": ["narrator.flac"],
    })
    errors, _ = _collect_exits(monkeypatch)
    monkeypatch.setattr("tts_audiobook_tool.project_support.project_transfer_util.shutil.copy",
                        lambda *_args: (_ for _ in ()).throw(OSError("copy failed")))
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert "Could not copy supporting file" in errors[0]
    assert state.project is previous and state.prefs.project_dir == ""


def test_abr_import_save_failure_keeps_previous_project_selected(monkeypatch, tmp_path):
    state = _make_state()
    previous = state.project
    _stub_abr_snapshot(monkeypatch, tmp_path, {"version": 2, "max_words": 60})
    errors, _ = _collect_exits(monkeypatch)
    monkeypatch.setattr(Project, "save", lambda self, **_kwargs: "disk full")
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert "disk full" in errors[0]
    assert "Partial files may remain" in errors[0]
    assert state.project is previous and state.prefs.project_dir == ""


def test_abr_import_prefs_failure_keeps_previous_project_selected(monkeypatch, tmp_path):
    state = _make_state()
    previous = state.project
    _stub_abr_snapshot(monkeypatch, tmp_path, {"version": 2, "max_words": 60})
    errors, _ = _collect_exits(monkeypatch)
    monkeypatch.setattr(state.prefs, "save", lambda: "prefs disk full")
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert "prefs disk full" in errors[0]
    assert state.project is previous and state.prefs.project_dir == ""


def test_abr_import_voice_choice_blocks_before_destination_creation(monkeypatch, tmp_path):
    state = _make_state()
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 3,
        "glm_voice_file_name": "glm.flac",
        "glm_voice_transcript": "glm text",
        "mira_voice_file_name": "mira.flac",
    })
    errors, _ = _collect_exits(monkeypatch)
    def choose(_message):
        assert not (tmp_path / "dest").exists()
        return "1"
    monkeypatch.setattr(ask, "ask_input", choose)
    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True
    assert not errors
    assert state.project.voice_references == [Voice("glm.flac", "glm text")]
    saved = json.loads((tmp_path / "dest" / "project.json").read_text())
    assert saved["version"] == PROJECT_SPEC_VERSION
    assert saved["voice_references"] == [v.to_dict() for v in state.project.voice_references]
    assert not list((tmp_path / "dest").glob("project.json.pre-*"))


def test_abr_import_cancelled_voice_choice_keeps_destination_and_selection_untouched(monkeypatch, tmp_path):
    state = _make_state()
    previous = state.project
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        "version": 3, "glm_voice_file_name": "glm.flac", "mira_voice_file_name": "mira.flac",
    })
    errors, _ = _collect_exits(monkeypatch)
    monkeypatch.setattr(ask, "ask_input", lambda _message: "0")
    assert ProjectNewMenu.make_new_project_using_abr(state) is False
    assert "cancelled" in errors[0]
    assert not (tmp_path / "dest").exists()
    assert state.project is previous and state.prefs.project_dir == ""


@pytest.mark.parametrize('original_subdir', ['', PROJECT_VOICE_SUBDIR], ids=['legacy-root', 'voice'])
@pytest.mark.parametrize('crop_exists', [True, False], ids=['active-crop', 'missing-crop'])
def test_abr_import_preserves_explicit_crop_and_warns_when_missing(
    monkeypatch, tmp_path, capsys, original_subdir, crop_exists,
):
    state = _make_state()
    source = tmp_path / 'source'
    (source / PROJECT_VOICE_SUBDIR / 'crops').mkdir(parents=True)
    (source / original_subdir / 'narrator.flac').write_bytes(b'original audio')
    if crop_exists:
        (source / PROJECT_VOICE_SUBDIR / 'crops/a.flac').write_bytes(b'trimmed audio')
    else:
        # None of these may stand in for voice/crops/a.flac.
        for name in ['a.flac', 'voice/a.flac', 'crops/a.flac', 'voice/narrator_crop.flac']:
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'unrelated audio')
    entry = {
        'file_name': 'narrator.flac', 'transcript': 'Original transcript.',
        'crop_file_name': 'a.flac', 'crop_start': '1.25', 'crop_end': '4.5',
        'crop_transcript': 'Trimmed transcript.',
    }
    _stub_abr_snapshot(monkeypatch, tmp_path, {
        'version': 4, 'source_dir_display': str(source), 'voice_references': [entry],
    })
    errors, _ = _collect_exits(monkeypatch)

    with _quiet_project_setter():
        assert ProjectNewMenu.make_new_project_using_abr(state) is True

    assert not errors
    dest = tmp_path / 'dest'
    assert state.project.voice_references == [Voice(
        'narrator.flac', 'Original transcript.', VoiceCrop('a.flac', 1.25, 4.5, 'Trimmed transcript.'),
    )]
    saved = json.loads((dest / 'project.json').read_text())
    assert saved['voice_references'] == [{
        **entry, 'crop_start': 1.25, 'crop_end': 4.5, 'room_reverb': 'off',
    }]
    assert (dest / PROJECT_VOICE_SUBDIR / 'narrator.flac').read_bytes() == b'original audio'
    crop_path = dest / PROJECT_VOICE_SUBDIR / 'crops/a.flac'
    output = capsys.readouterr().out
    if crop_exists:
        assert crop_path.read_bytes() == b'trimmed audio'
        assert str(source / PROJECT_VOICE_SUBDIR / 'crops/a.flac') not in output
        expected_pair = ('crops/a.flac', 'Trimmed transcript.')
        expected_path = crop_path
    else:
        assert not crop_path.exists()
        assert str(source / PROJECT_VOICE_SUBDIR / 'crops/a.flac') in output
        assert 'were not copied over' in output
        expected_pair = ('narrator.flac', 'Original transcript.')
        expected_path = dest / PROJECT_VOICE_SUBDIR / 'narrator.flac'
    assert not (dest / PROJECT_VOICE_SUBDIR / 'a.flac').exists()
    model = TtsModelType.require_by_id('fish_s2_local')
    assert ProjectVoiceUtil.effective_voice_reference(state.project, model, 0) == expected_pair
    assert ProjectVoiceUtil.effective_voice_file_path(state.project, state.project.voice_references[0]) == str(expected_path)


# --- Console-fallback path normalization ---

def _no_gui_dialog(*_args, **_kwargs):
    raise RuntimeError("no display")


def test_ask_dir_path_expands_leading_tilde(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("tkinter.filedialog.askdirectory", _no_gui_dialog)
    monkeypatch.setattr(ask, "ask_path_input", lambda *_args, **_kwargs: "~/new_project")

    assert ask.ask_dir_path("Enter the path to an empty directory:", "Select empty directory") == (
        str(home / "new_project")
    )


def test_ask_file_path_expands_leading_tilde(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("tkinter.filedialog.askopenfilename", _no_gui_dialog)
    monkeypatch.setattr(ask, "ask_path_input", lambda *_args, **_kwargs: "~/book.flac")

    assert ask.ask_file_path("Enter the path to an audio file:", "Select audio file") == (
        str(home / "book.flac")
    )
