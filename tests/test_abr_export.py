"""Headless zero-audio ABR export (tts_audiobook_tool.abr_export).

Fixtures are raw project.json / project_text.json files, as manga.apply
writes them: no Project/State is involved in building them. The purity
test runs in a subprocess because this test session's conftest imports
the full app stack.
"""

import json
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.no_ffmpeg_exe

from tts_audiobook_tool.abr_export import (
    AbrExportError,
    build_abr_file,
    make_zero_timed_phrases,
)
from tts_audiobook_tool.app_types.app_metadata import (
    AppMetadata,
    AppMetadataSection,
    count_app_metadata_text_segment_leaves,
)
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.concat_util import make_subdivided_timed_phrases


def write_project(
    root,
    *,
    sections,
    settings=None,
    raw_text=None,
    title="Test Book",
):
    """sections: list of (title, groups); a group is a list of phrase texts
    or {"phrases": [...], "images_before": [...]}."""
    json_sections = []
    for section_title, groups in sections:
        json_groups = []
        for group in groups:
            if isinstance(group, dict):
                json_groups.append({
                    "phrases": [{"text": text} for text in group["phrases"]],
                    "images_before": group.get("images_before", []),
                })
            else:
                json_groups.append({"phrases": [{"text": text} for text in group]})
        json_sections.append({"title": section_title, "phrase_groups": json_groups})
    project_text = {
        "format": "book.v3",
        "book": {"title": title, "sections": json_sections},
    }
    with open(root / "project_text.json", "w", encoding="utf-8") as f:
        json.dump(project_text, f)
    project_json = {"version": 5, "dir_path": str(root), **(settings or {})}
    with open(root / "project.json", "w", encoding="utf-8") as f:
        json.dump(project_json, f)
    if raw_text is not None:
        with open(root / "project_text_raw.txt", "w", encoding="utf-8") as f:
            f.write(raw_text)


def flatten_leaves(timed_phrases):
    leaves = []
    for item in timed_phrases:
        if isinstance(item, list):
            leaves.extend(item)
        else:
            leaves.append(item)
    return leaves


def test_build_abr_flac_end_to_end(tmp_path):
    # Subdivided, single section: bookmarks map onto flattened leaves and
    # the FLAC decodes to exactly one second of silence.
    write_project(
        tmp_path,
        sections=[("Chapter 1", [["One.", "Two."], ["Three."]])],
        settings={"export_type": "flac", "subdivide_phrases": True, "embed_epub_images": False, "markers": [1]},
        raw_text="One. Two. Three.",
    )

    result = build_abr_file(tmp_path)

    assert result.path.name.endswith(".abr.flac")
    assert result.path.is_file()
    assert result.warnings == []
    # No [concat] intermediate left behind
    assert not any(" [concat]" in name for name in (p.name for p in result.path.parent.iterdir()))

    import soundfile

    data, sample_rate = soundfile.read(str(result.path))
    assert sample_rate == 48000
    assert len(data) == 48000
    assert data.max() == 0.0 and data.min() == 0.0

    meta = AppMetadata.load_from_flac(str(result.path))
    assert meta is not None
    assert meta.title == "Test Book"
    assert meta.type == "generated"
    assert meta.bookmark_indices == [2]  # group 1 starts at flattened leaf 2
    assert meta.sections == [AppMetadataSection(title="Chapter 1", start_index=0, end_index=3)]
    leaves = flatten_leaves(meta.timed_phrases)
    assert [leaf.text for leaf in leaves] == ["One.", "Two.", "Three."]
    assert all(leaf.time_start == 0.0 and leaf.time_end == 0.0 for leaf in leaves)
    # Snapshot is the raw settings minus dir_path, plus the display form
    assert "dir_path" not in meta.project_snapshot
    assert meta.project_snapshot["source_dir_display"] == str(tmp_path)


def test_build_abr_m4b_end_to_end_with_images(tmp_path):
    # Multi-section books never use markers as bookmarks; embedded images
    # are recovered from the MP4 image box.
    from PIL import Image

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    Image.new("RGB", (120, 90), "red").save(images_dir / "img-0001.png")
    write_project(
        tmp_path,
        sections=[
            ("Chapter 1", [{"phrases": ["One."], "images_before": ["img-0001.png"]}]),
            ("Chapter 2", [["Two."]]),
        ],
        settings={"export_type": "m4a", "embed_epub_images": True, "epub_image_size": "original", "markers": [0]},
    )

    result = build_abr_file(tmp_path)

    assert result.path.name.endswith(".abr.m4b")
    assert result.warnings == []

    from tts_audiobook_tool.sound.audio_decoder import read_audio
    from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil

    data, sample_rate = read_audio(str(result.path))
    assert sample_rate == 48000
    assert 0.9 <= len(data) / sample_rate <= 1.2  # AAC encoder delay/priming
    assert abs(data).max() < 0.01

    meta = AppMetadata.load_from_mp4(str(result.path))
    assert meta is not None
    assert meta.bookmark_indices == []  # multi-section: markers are not bookmarks
    assert [section.title for section in meta.sections] == ["Chapter 1", "Chapter 2"]
    assert len(meta.images) == 1
    assert AudioMetaUtil.get_mp4_images(str(result.path), "tts-audiobook-tool")


def test_build_abr_without_subdivision_keeps_flat_phrases(tmp_path):
    write_project(
        tmp_path,
        sections=[("Only", [["One.", "Two."], ["Three."]])],
        settings={"export_type": "flac", "subdivide_phrases": False, "embed_epub_images": False},
    )

    result = build_abr_file(tmp_path)

    meta = AppMetadata.load_from_flac(str(result.path))
    assert meta is not None
    assert count_app_metadata_text_segment_leaves(meta.timed_phrases) == 2
    assert all(isinstance(item, TimedPhrase) for item in meta.timed_phrases)


def test_missing_image_is_a_warning_not_an_error(tmp_path):
    write_project(
        tmp_path,
        sections=[("Only", [{"phrases": ["One."], "images_before": ["img-missing.png"]}])],
        settings={"export_type": "flac", "embed_epub_images": True},
    )

    result = build_abr_file(tmp_path)

    assert result.path.is_file()
    assert len(result.warnings) == 1
    assert "img-missing.png" in result.warnings[0] or "1 referenced" in result.warnings[0]
    meta = AppMetadata.load_from_flac(str(result.path))
    assert meta is not None and meta.images == ()


def test_no_phrase_groups_raises(tmp_path):
    write_project(tmp_path, sections=[("Empty", [])], settings={"export_type": "flac"})
    with pytest.raises(AbrExportError, match="no phrase groups"):
        build_abr_file(tmp_path)


def test_unsupported_text_format_raises(tmp_path):
    write_project(tmp_path, sections=[("Only", [["One."]])])
    payload = json.loads((tmp_path / "project_text.json").read_text())
    payload["format"] = "phrase_groups.v1"
    (tmp_path / "project_text.json").write_text(json.dumps(payload))
    with pytest.raises(AbrExportError, match="Unsupported project text format"):
        build_abr_file(tmp_path)


def test_unsupported_spec_version_raises(tmp_path):
    write_project(tmp_path, sections=[("Only", [["One."]])])
    payload = json.loads((tmp_path / "project.json").read_text())
    payload["version"] = 4
    (tmp_path / "project.json").write_text(json.dumps(payload))
    with pytest.raises(AbrExportError, match="Unsupported project spec version"):
        build_abr_file(tmp_path)


def test_out_of_range_marker_raises(tmp_path):
    write_project(tmp_path, sections=[("Only", [["One."]])], settings={"markers": [5]})
    with pytest.raises(AbrExportError, match="out of range"):
        build_abr_file(tmp_path)


def test_make_zero_timed_phrases_matches_concat_util():
    # The headless helper must stay in lock-step with the zero-audio branch
    # of concat_util.make_subdivided_timed_phrases.
    groups = [
        PhraseGroup([Phrase("One.", Reason.SENTENCE), Phrase("Two.", Reason.SENTENCE)]),
        PhraseGroup([]),
        PhraseGroup([Phrase("Three.", Reason.SENTENCE)]),
    ]
    base = TimedPhrase.make_list_using([group.as_flattened_phrase() for group in groups], [0.0] * 3)

    headless = make_zero_timed_phrases(base, groups, [0, 2])
    gui = make_subdivided_timed_phrases(base, groups, ["", "", ""], [0.0] * 3, [0, 2])

    # TimedPhrase has no __eq__, so compare by value
    def shape(items):
        return [
            [(leaf.text, leaf.time_start, leaf.time_end, leaf.reason, leaf.fmt) for leaf in item]
            if isinstance(item, list)
            else (item.text, item.time_start, item.time_end, item.reason, item.fmt)
            for item in items
        ]

    assert shape(headless[0]) == shape(gui[0])
    assert headless[1] == gui[1]
    assert headless[2] == gui[2]


_PURITY_SCRIPT = textwrap.dedent(
    """
    import json, sys, tempfile
    from pathlib import Path

    heavy = ["librosa", "pyloudnorm", "httpx", "torch", "textual", "sounddevice",
             "faster_whisper", "ctranslate2", "pysbd", "num2words",
             "tts_audiobook_tool.state", "tts_audiobook_tool.ask",
             "tts_audiobook_tool.model_worker", "tts_audiobook_tool.concat_util",
             "tts_audiobook_tool.project"]

    from tts_audiobook_tool.abr_export import build_abr_file
    assert not [m for m in heavy if m in sys.modules], [m for m in heavy if m in sys.modules]
    assert "av" not in sys.modules and "soundfile" not in sys.modules

    root = Path(tempfile.mkdtemp())
    (root / "project.json").write_text(json.dumps(
        {"version": 5, "dir_path": str(root), "export_type": "flac", "embed_epub_images": False}))
    (root / "project_text.json").write_text(json.dumps({
        "format": "book.v3",
        "book": {"title": "T", "sections": [{"title": "S", "phrase_groups": [
            {"phrases": [{"text": "Hello."}]}]}]},
    }))
    result = build_abr_file(root)
    assert result.path.is_file()
    # FLAC: soundfile loads at write time, PyAV never does; no heavy stack anywhere.
    assert "soundfile" in sys.modules and "av" not in sys.modules
    assert not [m for m in heavy if m in sys.modules], [m for m in heavy if m in sys.modules]
    print("purity ok")
    """
)


def test_import_and_build_purity_in_subprocess():
    # A bare module import is not enough: the build itself must stay clear
    # of the audio-processing stack in a fresh interpreter.
    completed = subprocess.run(
        [sys.executable, "-c", _PURITY_SCRIPT],
        capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert "purity ok" in completed.stdout
