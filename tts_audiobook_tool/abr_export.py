"""
Headless ABR export for projects with no generated audio.

Builds a single full-book ``.abr.m4b`` (AAC) or ``.abr.flac`` (FLAC) file
whose only audio is one second of silence: a text-and-images container for
consumers such as the manga pipeline, where no sound segments exist and none
are wanted. The file carries the same ABR metadata as a GUI export, with
every phrase at zero duration.

Deliberately independent of the app proper: no ``Project``/``State``/``Prefs``
construction, no model worker, no prompts, and no writes to the project
files. The project is read as raw JSON (``project.json`` +
``project_text.json``), so only the current spec version (``book.v3``) is
accepted; anything else fails with an error instead of being migrated.

Dependency contract for the invoking venv: numpy, Pillow, PyAV (AAC only),
soundfile (FLAC only), and mutagen. Nothing else — in particular no
librosa, torch, httpx, textual, or STT/whisper stack. PyAV and soundfile
are only loaded by the writer for the requested format.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from tts_audiobook_tool.app_support import app_text
from tts_audiobook_tool.app_types import Book, EpubImageSize, ExportType
from tts_audiobook_tool.app_types.app_metadata import (
    AppMetadata,
    AppMetadataTextSegment,
    count_app_metadata_text_segment_leaves,
)
from tts_audiobook_tool.app_types.book_serialization import BOOK_FORMAT, book_from_json_dict
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.constants import (
    ABR_VERSION,
    AAC_BITRATE_DEFAULT,
    APP_SAMPLE_RATE,
    PROJECT_CONCAT_SUBDIR,
    PROJECT_IMAGES_SUBDIR,
    PROJECT_JSON_FILE_NAME,
    PROJECT_SPEC_VERSION,
    PROJECT_TEXT_FILE_NAME,
    PROJECT_TEXT_RAW_FILE_NAME,
)
from tts_audiobook_tool.constants_config import PROJECT_DEFAULT_BREAK_EFFECT
from tts_audiobook_tool.project_support.abr_images_util import AbrImages, make_abr_images
from tts_audiobook_tool.project_support.project_book_util import make_app_metadata_sections
from tts_audiobook_tool.sound import audio_writers
from tts_audiobook_tool.sound.audio_writers import AudioWriteError


class AbrExportError(Exception):
    """The project cannot be exported, or the output file could not be written."""


@dataclass
class AbrExportResult:
    """The written file, plus non-fatal problems (e.g. missing images)."""

    path: Path
    warnings: list[str] = field(default_factory=list)


@dataclass
class HeadlessProjectView:
    """The subset of project settings a zero-audio export needs.

    Built from raw project JSON by load_headless_view; deliberately not a
    Project, so loading it has no app side effects.
    """

    dir_path: str
    book: Book
    markers: set[int]
    subdivide_phrases: bool
    embed_epub_images: bool
    epub_image_size: EpubImageSize
    export_type: ExportType
    use_break_sound_effect: bool
    project_snapshot: dict


def load_headless_view(project_dir: str | Path) -> HeadlessProjectView:
    """Reads project.json and project_text.json from project_dir.

    Raises AbrExportError for a missing/unreadable file, an unsupported
    spec/text format, or a setting of the wrong type or value.
    """
    dir_path = os.fspath(project_dir)

    settings = _load_json_object(os.path.join(dir_path, PROJECT_JSON_FILE_NAME), "project settings")
    if settings.get("version") != PROJECT_SPEC_VERSION:
        raise AbrExportError(
            f"Unsupported project spec version {settings.get('version')!r} "
            f"(expected {PROJECT_SPEC_VERSION}); open the project in the app first to migrate it"
        )

    text_payload = _load_json_object(os.path.join(dir_path, PROJECT_TEXT_FILE_NAME), "project text")
    if text_payload.get("format") != BOOK_FORMAT:
        raise AbrExportError(
            f"Unsupported project text format {text_payload.get('format')!r} "
            f"(expected {BOOK_FORMAT!r}); open the project in the app first to migrate it"
        )
    book = book_from_json_dict(text_payload.get("book"))
    if isinstance(book, str):
        raise AbrExportError(f"Error parsing project text: {book}")

    markers = _parse_markers(settings.get("markers", []), len(book.phrase_groups))

    # Snapshot mirrors ProjectSerializationUtil.to_snapshot_dict: the raw
    # settings without the machine-local dir_path, plus its display form.
    snapshot = dict(settings)
    snapshot.pop("dir_path", None)
    snapshot["source_dir_display"] = dir_path

    return HeadlessProjectView(
        dir_path=dir_path,
        book=book,
        markers=markers,
        subdivide_phrases=_parse_bool(settings, "subdivide_phrases", False),
        embed_epub_images=_parse_bool(settings, "embed_epub_images", True),
        epub_image_size=_parse_enum(
            EpubImageSize.get_by_id, settings.get("epub_image_size"), EpubImageSize.get_default(), "epub_image_size"
        ),
        export_type=_parse_enum(
            ExportType.get_by_id, settings.get("export_type"), ExportType.AAC, "export_type"
        ),
        use_break_sound_effect=_parse_bool(
            settings,
            "use_break_sound_effect",
            _parse_bool(settings, "use_section_sound_effect", PROJECT_DEFAULT_BREAK_EFFECT),
        ),
        project_snapshot=snapshot,
    )


def build_abr_file(
    project_dir: str | Path,
    *,
    aac_bitrate: str = AAC_BITRATE_DEFAULT,
    dest_dir: str | Path | None = None,
    save_debug_files: bool = False,
) -> AbrExportResult:
    """Writes one full-book ``.abr.m4b``/``.abr.flac`` for a zero-audio project.

    Always exports the whole book in a single file. By default the output
    goes to ``<project>/combined/<timestamp>/``; pass dest_dir to choose
    another directory. The ``[concat]`` intermediate is deleted unless
    save_debug_files is set. Raises AbrExportError on any failure.
    """
    view = load_headless_view(project_dir)
    phrase_groups = view.book.phrase_groups
    if not phrase_groups:
        raise AbrExportError(f"Project has no phrase groups: {view.dir_path}")

    phrases = [group.as_flattened_phrase() for group in phrase_groups]
    durations = [0.0] * len(phrases)
    base_timed_phrases = TimedPhrase.make_list_using(phrases, durations)
    bookmark_indices = sorted(view.markers) if len(view.book.sections) <= 1 else []
    if view.subdivide_phrases:
        timed_phrases, bookmark_indices, phrase_to_text_segment_start_indices = make_zero_timed_phrases(
            base_timed_phrases, phrase_groups, bookmark_indices
        )
    else:
        timed_phrases: list[AppMetadataTextSegment] = list(base_timed_phrases)
        phrase_to_text_segment_start_indices = list(range(len(timed_phrases)))
    text_segment_count = count_app_metadata_text_segment_leaves(timed_phrases)
    sections = make_app_metadata_sections(
        view.book, view.markers, phrase_to_text_segment_start_indices, text_segment_count
    )

    abr_images = AbrImages()
    warnings: list[str] = []
    if view.embed_epub_images:
        abr_images = make_abr_images(
            phrase_groups=phrase_groups,
            images_dir=os.path.join(view.dir_path, PROJECT_IMAGES_SUBDIR),
            phrase_to_text_segment_start_indices=phrase_to_text_segment_start_indices,
            text_segment_count=text_segment_count,
            image_size=view.epub_image_size,
        )
        if abr_images.missing_file_names:
            warnings.append(
                f"{len(abr_images.missing_file_names)} referenced image file(s) missing or "
                f"unreadable in {PROJECT_IMAGES_SUBDIR}/; skipped"
            )
        if abr_images.no_webp_file_names:
            warnings.append(
                f"Skipped {len(abr_images.no_webp_file_names)} image(s): the "
                f'"{view.epub_image_size.label}" image size encodes WebP, which this '
                "Pillow installation does not support. Choose the Original image size to embed them."
            )

    stem = app_text.sanitize_for_filename(Path(view.dir_path).name[:20]) or "audiobook"
    suffix = view.export_type.suffix
    if dest_dir is None:
        dest_dir = os.path.join(
            view.dir_path, PROJECT_CONCAT_SUBDIR, datetime.now().strftime("%y%m%d_%H%M%S")
        )
    dest_dir = os.fspath(dest_dir)
    try:
        os.makedirs(dest_dir, exist_ok=True)
    except OSError as e:
        raise AbrExportError(f"Couldn't make directory {dest_dir}: {e}") from e
    stem_path = os.path.join(dest_dir, stem)
    concat_path = stem_path + " [concat]" + suffix
    final_path = stem_path + ".abr" + suffix

    def delete_intermediate_files(keep_final: bool = False) -> None:
        if save_debug_files:
            return
        paths = [concat_path]
        if not keep_final:
            paths.append(final_path)
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass

    # The writers refuse an empty file, so pad with one second of silence.
    # Everything else in the metadata flow is zero-timed.
    try:
        writer = audio_writers.open_writer(concat_path, APP_SAMPLE_RATE, 1, aac_bitrate=aac_bitrate)
        writer.write(np.zeros((APP_SAMPLE_RATE, 1), dtype=np.float32))
        writer.close()
    except AudioWriteError as e:
        delete_intermediate_files()
        raise AbrExportError(str(e)) from e
    except Exception as e:
        delete_intermediate_files()
        raise AbrExportError(f"Error writing audio file: {e}") from e

    # Mirrors ConcatUtil.make_file. AppMetadata currently drops raw_text on
    # serialization, but feeding it keeps the two paths identical if that
    # ever changes.
    raw_text = _load_raw_text(view)
    app_meta = AppMetadata(
        timed_phrases=timed_phrases,
        title=view.book.title,
        version=ABR_VERSION,
        raw_text=raw_text,
        bookmark_indices=bookmark_indices,
        has_break_audio=view.use_break_sound_effect,
        project_snapshot=view.project_snapshot,
        sections=sections,
        type="generated",
        images=abr_images.overlay,
    )
    if view.export_type == ExportType.AAC:
        err = AppMetadata.save_to_mp4(app_meta, concat_path, final_path, image_blobs=abr_images.blobs)
    else:
        err = AppMetadata.save_to_flac(app_meta, concat_path, final_path, image_blobs=abr_images.blobs)
    if err:
        delete_intermediate_files()
        raise AbrExportError(err)
    delete_intermediate_files(keep_final=True)
    return AbrExportResult(path=Path(final_path), warnings=warnings)


# --- helpers ---


def make_zero_timed_phrases(
    timed_phrases: list[TimedPhrase],
    phrase_groups: list[PhraseGroup],
    bookmark_indices: list[int],
) -> tuple[list[AppMetadataTextSegment], list[int], list[int]]:
    """Zero-audio subdivision: the empty-sound-path branch of
    concat_util.make_subdivided_timed_phrases, without the STT sidecar path.

    Groups with phrases become nested lists of zero-timed constituent
    phrases (so the browser player renders them as no-audio segment
    groups); a group with no phrases keeps its single zero-timed phrase.
    Returns the new timed phrases, the bookmark indices remapped onto
    flattened leaves, and the flattened-leaf start index per group.
    """
    if len(timed_phrases) != len(phrase_groups):
        raise AbrExportError("timed phrases and phrase groups must have the same length")

    new_timed_phrases: list[AppMetadataTextSegment] = []
    new_bookmark_indices: list[int] = []
    phrase_to_text_segment_start_indices: list[int] = []
    leaf_count = 0
    for i, original in enumerate(timed_phrases):
        phrase_to_text_segment_start_indices.append(leaf_count)
        if i in bookmark_indices:
            new_bookmark_indices.append(leaf_count)
        if not phrase_groups[i].phrases:
            new_timed_phrases.append(original)
            leaf_count += 1
            continue
        new_timed_phrases.append([TimedPhrase.make_using(phrase, 0.0, 0.0) for phrase in phrase_groups[i].phrases])
        leaf_count += len(phrase_groups[i].phrases)
    return new_timed_phrases, new_bookmark_indices, phrase_to_text_segment_start_indices


def _load_raw_text(view: HeadlessProjectView) -> str:
    """Mirrors ConcatUtil.make_file: raw text file, else phrase-group fallback."""
    try:
        with open(os.path.join(view.dir_path, PROJECT_TEXT_RAW_FILE_NAME), "r", encoding="utf-8") as file:
            raw_text = file.read()
    except OSError:
        raw_text = ""
    if raw_text:
        return raw_text
    return "\n".join(group.as_flattened_phrase().text for group in view.book.phrase_groups)


def _load_json_object(path: str, what: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except FileNotFoundError as e:
        raise AbrExportError(f"Missing {what} file: {path}") from e
    except (OSError, ValueError) as e:
        raise AbrExportError(f"Error loading {what} file {path}: {e}") from e
    if not isinstance(payload, dict):
        raise AbrExportError(f"{what} file is not a JSON object: {path}")
    return payload


def _parse_bool(settings: dict[str, Any], key: str, default: bool) -> bool:
    value = settings.get(key, default)
    if not isinstance(value, bool):
        raise AbrExportError(f"Setting {key!r} must be a boolean, got {value!r}")
    return value


def _parse_enum(
    get_by_id: Any,
    value: Any,
    default: Any,
    key: str,
) -> Any:
    if value is None:
        return default
    parsed = get_by_id(value) if isinstance(value, str) else None
    if parsed is None:
        raise AbrExportError(f"Setting {key!r} has unrecognized value {value!r}")
    return parsed


def _parse_markers(raw: Any, num_groups: int) -> set[int]:
    if not isinstance(raw, list):
        raise AbrExportError(f"Setting 'markers' must be a list, got {raw!r}")
    markers: set[int] = set()
    for marker in raw:
        if isinstance(marker, bool) or not isinstance(marker, int) or not 0 <= marker < num_groups:
            raise AbrExportError(f"Marker {marker!r} is out of range for {num_groups} phrase groups")
        markers.add(marker)
    return markers
