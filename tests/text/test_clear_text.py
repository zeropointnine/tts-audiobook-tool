"""Clearing the project text returns the project to its no-text state."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from tests.speaker_assign.speaker_assign_test_support import DIALOG, make_book
from tts_audiobook_tool.app_types.phrase import Reason
from tts_audiobook_tool.constants import (
    PROJECT_IMAGES_SUBDIR,
    PROJECT_JSON_FILE_NAME,
    PROJECT_TEXT_EPUB_FILE_NAME,
    PROJECT_TEXT_RAW_FILE_NAME,
)
from tts_audiobook_tool.menus import text_menu
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support import project_text_io_util
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.project_support.project_text_io_util import ProjectTextIOUtil
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil, get_segment_stt_info_path
from tts_audiobook_tool.state import State
from tts_audiobook_tool.speaker_assign.attribution import AttributionsFile, RangeAttribution
from tts_audiobook_tool.speaker_assign.speaker_assign_file_util import SpeakerAssignFileUtil
from tts_audiobook_tool.speaker_assign.utterance_util import UtteranceUtil


def make_project_with_text(tmp_path) -> Project:
    """A saved project with text, its source copies, images, markers and dialog assignments."""
    book = make_book([('“One.”', Reason.PHRASE, DIALOG), ('“Two.”', Reason.PHRASE, DIALOG)])
    project = Project(dir_path=str(tmp_path), book=book)
    project.markers = {1}
    project.generate_range_string = "1-2"
    project.realtime_line_range = (1, 2)
    project.word_substitutions = {"Ariekei": "AriaKay"}
    assert ProjectTextIOUtil.save_book(project) == ""
    assert project.save() == ""

    (tmp_path / PROJECT_TEXT_RAW_FILE_NAME).write_text("raw", encoding="utf-8")
    (tmp_path / PROJECT_TEXT_EPUB_FILE_NAME).write_bytes(b"epub")
    (tmp_path / PROJECT_IMAGES_SUBDIR).mkdir()
    (tmp_path / PROJECT_IMAGES_SUBDIR / "cover.png").write_bytes(b"png")
    attributions = AttributionsFile(tuple(
        RangeAttribution(i, i + 1, UtteranceUtil.range_text_hash(book, i, i + 1), ())
        for i in range(2)
    ))
    assert SpeakerAssignFileUtil.save_attributions_file(str(tmp_path), attributions) == ""
    for path in (SpeakerAssignFileUtil.roster_path(str(tmp_path)),
                 SpeakerAssignFileUtil.voices_path(str(tmp_path))):
        Path(path).write_text('{"sentinel": true}', encoding="utf-8")
    return project


def test_clear_text_removes_text_and_dependent_data(tmp_path, monkeypatch, request):
    # A catalog refresh after the book is removed must not hide audio from cleanup.
    project = make_project_with_text(tmp_path)
    request.addfinalizer(project.kill)
    project_json = tmp_path / PROJECT_JSON_FILE_NAME
    saved_before = json.loads(project_json.read_text(encoding="utf-8"))
    assert saved_before["markers"] and saved_before["generate_range"] and saved_before["realtime_line_range"]

    segments_dir = Path(project.sound_segments_path)
    segments_dir.mkdir(exist_ok=True)
    segment_hash = SoundSegmentUtil.calc_segment_hash(0, project.phrase_groups[0].text)
    audio_path = segments_dir / f"[00001] [{segment_hash}] one.flac"
    audio_path.write_bytes(b"generated audio")
    sidecar_path = get_segment_stt_info_path(audio_path)
    sidecar_path.write_text("{}", encoding="utf-8")
    real_clear = ProjectTextIOUtil.clear_text

    def clear_with_catalog_refresh(project: Project) -> str:
        error = real_clear(project)
        project.sound_segments.force_invalidate()
        return error

    errors: list[str] = []
    monkeypatch.setattr(text_menu.MenuUtil, "print_screen_heading", lambda *_: None)
    monkeypatch.setattr(text_menu.ask, "ask_confirm", lambda *_, **__: True)
    monkeypatch.setattr(text_menu.ask, "ask_error", errors.append)
    monkeypatch.setattr(ProjectTextIOUtil, "clear_text", clear_with_catalog_refresh)

    text_menu.TextMenu.clear_text(cast(State, SimpleNamespace(project=project)))

    assert errors == []
    assert not audio_path.exists()
    assert not sidecar_path.exists()
    assert project.phrase_groups == []
    assert ProjectLoadUtil.load_book_payload(str(tmp_path), {}) is None
    for name in (PROJECT_TEXT_RAW_FILE_NAME, PROJECT_TEXT_EPUB_FILE_NAME):
        assert not (tmp_path / name).exists()
    assert not (tmp_path / PROJECT_IMAGES_SUBDIR / "cover.png").exists()
    assert not Path(SpeakerAssignFileUtil.attributions_path(str(tmp_path))).exists()
    for path in (SpeakerAssignFileUtil.roster_path(str(tmp_path)),
                 SpeakerAssignFileUtil.voices_path(str(tmp_path))):
        assert Path(path).read_text(encoding="utf-8") == '{"sentinel": true}'

    saved = json.loads(project_json.read_text(encoding="utf-8"))
    assert not saved.get("markers")
    assert not saved.get("generate_range")
    assert not saved.get("realtime_line_range")
    assert json.loads(saved["word_substitutions_json_string"]) == {"Ariekei": "AriaKay"}


def test_clear_text_reports_multiple_errors_and_continues_cleanup(tmp_path, monkeypatch, request):
    # Once the text is gone, neither a metadata failure nor a locked source
    # should prevent cleanup of the remaining artifacts.
    project = make_project_with_text(tmp_path)
    request.addfinalizer(project.kill)
    raw_path = tmp_path / PROJECT_TEXT_RAW_FILE_NAME
    real_remove = os.remove

    def failing_remove(path):
        if Path(path) == raw_path:
            raise OSError("locked")
        real_remove(path)

    monkeypatch.setattr(Project, "save", lambda _: "disk full")
    monkeypatch.setattr(project_text_io_util.os, "remove", failing_remove)

    error = ProjectTextIOUtil.clear_text(project)

    assert "Project metadata could not be saved: disk full" in error
    assert f"Couldn't delete {PROJECT_TEXT_RAW_FILE_NAME}: locked" in error
    assert project.phrase_groups == []
    assert not Path(project.project_text_path).exists()
    assert raw_path.exists()
    assert not (tmp_path / PROJECT_TEXT_EPUB_FILE_NAME).exists()
    assert not (tmp_path / PROJECT_IMAGES_SUBDIR / "cover.png").exists()
    assert not Path(SpeakerAssignFileUtil.attributions_path(str(tmp_path))).exists()


def test_clear_text_changes_nothing_when_text_file_cannot_be_deleted(tmp_path, monkeypatch, request):
    # Deleting the text file is the commit point; failing it leaves the project intact.
    project = make_project_with_text(tmp_path)
    request.addfinalizer(project.kill)
    real_remove = os.remove

    def failing_remove(path):
        if path == project.project_text_path:
            raise OSError("locked")
        real_remove(path)

    monkeypatch.setattr(project_text_io_util.os, "remove", failing_remove)

    error = ProjectTextIOUtil.clear_text(project)

    assert error == "Couldn't delete project text: locked"
    assert len(project.phrase_groups) == 2
    assert project.markers == {1}
    assert (tmp_path / PROJECT_TEXT_RAW_FILE_NAME).exists()
    assert Path(SpeakerAssignFileUtil.attributions_path(str(tmp_path))).exists()
