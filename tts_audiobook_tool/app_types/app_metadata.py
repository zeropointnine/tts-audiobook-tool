from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, NamedTuple, Sequence, TypeAlias

from tts_audiobook_tool.app_types import *
from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.text_ops import text_format
from tts_audiobook_tool.util import *


class AppMetadataSection(NamedTuple):
    title: str
    start_index: int
    end_index: int

    @staticmethod
    def to_dict(section: AppMetadataSection) -> dict:
        return {
            "title": section.title,
            "start_index": section.start_index,
            "end_index": section.end_index,
        }

    @staticmethod
    def list_to_dicts(sections: list[AppMetadataSection]) -> list[dict]:
        return [AppMetadataSection.to_dict(section) for section in sections]

    @staticmethod
    def dicts_to_list(dicts: list[dict]) -> list[AppMetadataSection] | str:
        result: list[AppMetadataSection] = []
        for d in dicts:
            # Read known keys only; unrecognized keys are ignored (ABR v5+)
            if not isinstance(d, dict):
                return f"Bad type for section item: {type(d)}"
            missing = [key for key in AppMetadataSection._fields if key not in d]
            if missing:
                return f"Error with section dict {json.dumps(d)} - missing {', '.join(missing)}"
            section = AppMetadataSection(
                title=d["title"],
                start_index=d["start_index"],
                end_index=d["end_index"],
            )
            if not isinstance(section.title, str):
                return f"Bad type for section title: {type(section.title)}"
            if not isinstance(section.start_index, int) or section.start_index < 0:
                return f"Bad type/value for section start_index: {section.start_index}"
            if not isinstance(section.end_index, int) or section.end_index < section.start_index:
                return f"Bad type/value for section end_index: {section.end_index}"
            result.append(section)
        return result

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class AppMetadataImage(NamedTuple):
    """
    One entry of the ABR `images` overlay: a display image anchored before or
    after a leaf of the flattened text_segments sequence. Its bytes are stored
    in the audio container under `id` (see AbrImageBlob).
    """
    id: str
    leaf_index: int
    position: Literal["before", "after"]
    mime: str
    width: int
    height: int
    # Image page of the entry (>= 1), or None for an image among the text.
    # Adjacent entries of one (leaf, position) with equal values are one image
    # page. The browser player shows image pages at a section edge outside
    # the text, one card per run. A grouping key, not a sequence. Written
    # only when set.
    page: int | None = None

    def to_dict(self) -> dict:
        result: dict[str, Any] = {
            "id": self.id,
            "leaf_index": self.leaf_index,
            "position": self.position,
            "mime": self.mime,
            "width": self.width,
            "height": self.height,
        }
        if self.page is not None:
            result["page"] = self.page
        return result

    @staticmethod
    def from_dict(d: Any) -> AppMetadataImage | None:
        """None when malformed; image entries are optional display data."""
        if not isinstance(d, dict):
            return None
        id = d.get("id")
        leaf_index = d.get("leaf_index")
        position = d.get("position")
        mime = d.get("mime")
        width = d.get("width")
        height = d.get("height")
        if not isinstance(id, str) or not id:
            return None
        if position not in ("before", "after") or not isinstance(mime, str):
            return None
        if not _is_int(leaf_index) or not _is_int(width) or not _is_int(height):
            return None
        assert isinstance(leaf_index, int) and isinstance(width, int) and isinstance(height, int)
        if leaf_index < 0 or width <= 0 or height <= 0:
            return None
        # A malformed page marker doesn't drop the image: it shows among the text
        raw_page = d.get("page")
        page = raw_page if isinstance(raw_page, int) and _is_int(raw_page) and raw_page > 0 else None
        return AppMetadataImage(id, leaf_index, position, mime, width, height, page)


class AbrImageBlob(NamedTuple):
    """Image bytes stored in an ABR audio container, keyed by overlay id."""
    id: str
    mime: str
    data: bytes


AppMetadataTextSegment: TypeAlias = TimedPhrase | list[TimedPhrase]
AppMetadataTextSegmentDict: TypeAlias = dict | list[dict]


def app_metadata_text_segments_to_dicts(
    items: list[AppMetadataTextSegment],
) -> list[AppMetadataTextSegmentDict]:
    result: list[AppMetadataTextSegmentDict] = []
    for item in items:
        if isinstance(item, list):
            result.append(TimedPhrase.timed_phrases_to_dicts(item))
        else:
            result.append(TimedPhrase.to_dict(item))
    return result


def _app_metadata_dict_to_timed_phrase(item: dict) -> TimedPhrase | str:
    text = item.get("text")
    if not isinstance(text, str):
        return f"Bad type for text: {type(text)}"
    for field_name in ("time_start", "time_end"):
        value = item.get(field_name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"Bad type for {field_name}: {type(value)}"
    # Optional display formatting; invalid or stale markup is ignored, not an error
    fmt = item.get("fmt")
    if not text_format.is_valid_for(fmt, text):
        fmt = None
    # Read known keys only; unrecognized keys are ignored (ABR v5+)
    return TimedPhrase(text, item["time_start"], item["time_end"], fmt=fmt)


def app_metadata_dicts_to_text_segments(
    items: list,
) -> list[AppMetadataTextSegment] | str:
    result: list[AppMetadataTextSegment] = []
    for index, item in enumerate(items):
        if isinstance(item, list):
            if not item:
                return f"Nested text_segments list at index {index} is empty"
            children: list[TimedPhrase] = []
            for child_index, child in enumerate(item):
                if not isinstance(child, dict):
                    return f"Bad item in nested text_segments list at index {index}"
                phrase = _app_metadata_dict_to_timed_phrase(child)
                if isinstance(phrase, str):
                    return f"Error in text_segments item at {index}[{child_index}]: {phrase}"
                children.append(phrase)
            result.append(children)
        elif isinstance(item, dict):
            phrase = _app_metadata_dict_to_timed_phrase(item)
            if isinstance(phrase, str):
                return f"Error in text_segments item at index {index}: {phrase}"
            result.append(phrase)
        else:
            return f"Bad text_segments item at index {index}: {type(item)}"
    return result


def count_app_metadata_text_segment_leaves(items: list[AppMetadataTextSegment]) -> int:
    return sum(len(item) if isinstance(item, list) else 1 for item in items)


class AppMetadata(NamedTuple):
    """
    Metadata of the app-generated audio file.
    Plus serialization util functions.
    """

    # The Phrases that make up the audiobook text, including timing info.
    # A nested list preserves the children of one subdivided generated phrase.
    timed_phrases: list[AppMetadataTextSegment]

    # Human-readable book title, possibly empty
    title: str

    # ABR metadata spec version; missing in old files implies version 1
    version: int

    # Bookmark indices
    bookmark_indices: list[int]

    # The unmassaged input text 
    raw_text: str

    # Is True when the audio includes page turn sound effect at space breaks + section breaks
    has_break_audio: bool | None

    # Export-time snapshot of project settings for possible future import flows
    project_snapshot: dict

    # Structural overlay over text_segments for reader/player section navigation
    sections: list[AppMetadataSection]

    # Audio provenance; absent in older ABR files, where it remains unknown
    type: Literal["generated", "conversion"] | None = None

    # Display image overlay; the image bytes are stored separately in the
    # container (see AbrImageBlob)
    images: tuple[AppMetadataImage, ...] = ()

    def to_json_string(self) -> str:
        dic = {
            "title": self.title,
            "version": self.version,
            "bookmarks": sorted(set(self.bookmark_indices)),
            "text_segments": app_metadata_text_segments_to_dicts(self.timed_phrases),
            "has_section_break_audio": bool(self.has_break_audio),
            "project_snapshot": self.project_snapshot,
            "sections": AppMetadataSection.list_to_dicts(self.sections),
        }
        if self.type is not None:
            dic["type"] = self.type
        if self.images:
            dic["images"] = [image.to_dict() for image in self.images]
        string = json.dumps(dic)
        return string

    @staticmethod
    def get_from_json_string(json_string: str) -> AppMetadata | str:
        """
        Returns tuple or error string.
        Does some validation.
        """

        try:
            o = json.loads(json_string)
        except Exception as e:
            return f"{e}"
        if not isinstance(o, dict):
            return f"Bad type: {type(o)}"
        if "text_segments" not in o:
            return f"Missing required field in {o}"

        title = o.get("title", "")
        if not isinstance(title, str):
            return f"Bad type for 'title': {type(title)}"

        version = o.get("version", 1)
        if not isinstance(version, int) or version < 1:
            return f"Bad type/value for 'version': {version}"

        metadata_type = o.get("type")
        if "type" in o and metadata_type not in ("generated", "conversion"):
            return f"Bad value for 'type': {metadata_type!r}"

        raw_text = ""

        phrase_dicts = o["text_segments"]
        if not isinstance(phrase_dicts, list):
            return f"Bad type for 'text_segments': {type(phrase_dicts)}"
        if not phrase_dicts:
            return f"text_segments list is empty"
        result = app_metadata_dicts_to_text_segments(phrase_dicts)
        if isinstance(result, str):
            return result
        timed_phrases = result

        bookmarks = o.get("bookmarks", [])
        if not isinstance(bookmarks, list):
            return f"Bad type for 'bookmarks': {type(bookmarks)}"
        try:
            bookmarks = [int(item) for item in bookmarks]
        except Exception as e:
            return "Bad item in bookmarks: " + make_error_string(e)

        has_break_audio = o.get("has_section_break_audio", False)

        project_snapshot = o.get("project_snapshot", {})
        if not isinstance(project_snapshot, dict):
            return f"Bad type for 'project_snapshot': {type(project_snapshot)}"

        sections = o.get("sections", [])
        if not isinstance(sections, list):
            return f"Bad type for 'sections': {type(sections)}"
        sections_result = AppMetadataSection.dicts_to_list(sections)
        if isinstance(sections_result, str):
            return sections_result

        # Optional display data: malformed entries are dropped, never an error
        raw_images = o.get("images", [])
        images = tuple(
            image
            for image in (AppMetadataImage.from_dict(item) for item in (raw_images if isinstance(raw_images, list) else []))
            if image is not None
        )

        return AppMetadata(
            timed_phrases=timed_phrases, 
            title=title,
            version=version,
            bookmark_indices=bookmarks,
            raw_text=raw_text, 
            has_break_audio=has_break_audio,
            project_snapshot=project_snapshot,
            sections=sections_result,
            type=metadata_type,
            images=images,
        )

    @staticmethod
    def load_from_file(path: str) -> AppMetadata | None:
        suffix = Path(path).suffix.lower()
        if suffix == ".flac":
            return AppMetadata.load_from_flac(path)
        elif suffix in AAC_SUFFIXES:
            return AppMetadata.load_from_mp4(path)
        else:
            return None

    @staticmethod
    def load_from_flac(path: str) -> AppMetadata | None:
        string = AudioMetaUtil.get_flac_metadata_field(path, APP_META_FLAC_FIELD)
        if not string:
            return None
        result = AppMetadata.get_from_json_string(string)
        if isinstance(result, str):
            return None
        else:
            return result

    @staticmethod
    def load_from_mp4(path: str) -> AppMetadata | None:
        string, error = AudioMetaUtil.get_mp4_metadata_tag(path, APP_META_MP4_MEAN, APP_META_MP4_TAG)
        if error:
            return None
        result = AppMetadata.get_from_json_string(string)
        if isinstance(result, str):
            return None
        return result

    @staticmethod
    def save_to_flac(
            app_meta: AppMetadata,
            src_path: str,
            dest_path: str="",
            image_blobs: Sequence[AbrImageBlob] | None = None,
    ) -> str:
        """
        Returns error string on fail.
        `image_blobs`, when not None, replaces the file's ABR image blocks.
        """
        string = app_meta.to_json_string()
        error = AudioMetaUtil.set_flac_custom_metadata_field(
            src_path=src_path,
            field_name=APP_META_FLAC_FIELD,
            value=string,
            dest_path=dest_path,
            images=None if image_blobs is None else [(blob.id, blob.data) for blob in image_blobs],
        )
        return error

    @staticmethod
    def save_to_mp4(
            app_meta: AppMetadata,
            src_path: str,
            dest_path: str="",
            image_blobs: Sequence[AbrImageBlob] | None = None,
    ) -> str:
        """
        Returns error string on fail.
        `image_blobs`, when not None, replaces the file's ABR image box.
        """
        string = app_meta.to_json_string()
        error = AudioMetaUtil.set_mp4_abr_metadata(
            src_path=src_path,
            value=string,
            dest_path=dest_path,
            images=None if image_blobs is None else [(blob.id, blob.data) for blob in image_blobs],
        )
        return error
