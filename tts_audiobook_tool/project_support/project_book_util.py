from __future__ import annotations

import os
from typing import TYPE_CHECKING

from tts_audiobook_tool.app_types import Book, BookSection, BookSegmentationSettings
from tts_audiobook_tool.app_types.app_metadata import AppMetadataSection
from tts_audiobook_tool.app_types.book_serialization import book_to_project_text_json_dict
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.constants import PROJECT_TEXT_EPUB_FILE_NAME
from tts_audiobook_tool.util import make_file_line_ranges

if TYPE_CHECKING:
    from tts_audiobook_tool.project import Project


class ProjectBookUtil:
    """
    Book/phrase-group compatibility helpers for `Project`.
    """

    @staticmethod
    def is_epub_project(project: Project) -> bool:
        source_kind = project.book.text_source_kind
        if source_kind == "epub":
            return True
        # Older projects may only identify the source by their saved EPUB.
        return source_kind in ("", "legacy_flat") and bool(project.dir_path) and os.path.isfile(
            os.path.join(project.dir_path, PROJECT_TEXT_EPUB_FILE_NAME)
        )

    @staticmethod
    def make_book_from_flat_compatibility_fields(
            phrase_groups: list[PhraseGroup],
            section_start_indices: list[int] | None,
            segmentation_settings: BookSegmentationSettings,
            text_source_kind: str,
            audio_source_kind: str,
            title: str="",
            section_titles: list[str] | None=None,
    ) -> Book:
        section_start_indices = sorted(section_start_indices or [])
        section_titles = section_titles or []
        valid_section_starts = [index for index in section_start_indices if 0 < index <= len(phrase_groups)]
        starts = [0, *valid_section_starts]
        sections: list[BookSection] = []
        for section_index, start in enumerate(starts):
            end = starts[section_index + 1] if section_index + 1 < len(starts) else len(phrase_groups)
            title_value = section_titles[section_index] if section_index < len(section_titles) else ""
            sections.append(BookSection(
                phrase_groups=phrase_groups[start:end],
                title=title_value,
            ))
        if not sections:
            sections = [BookSection(phrase_groups=[])]
        return Book(
            sections=sections,
            title=title,
            text_source_kind=text_source_kind,
            audio_source_kind=audio_source_kind,
            segmentation_settings=segmentation_settings,
        )

    @staticmethod
    def get_flat_phrase_groups(project: Project) -> list[PhraseGroup]:
        return project.book.phrase_groups

    @staticmethod
    def get_section_start_indices(project: Project) -> list[int]:
        """
        Single source of truth for "where sections begin", used by the
        `BreakEffectTracker` break sound effect rules in concat and realtime
        playback.

        Structurally sectioned books (eg EPUB) use their Book sections.
        Single-section books (eg plain text) fall back to user-configured
        section markers.
        """
        if project.has_multiple_book_sections():
            return project.book.section_start_indices()
        return [0, *sorted(project.markers)]

    @staticmethod
    def get_section_ranges(project: Project) -> list[tuple[int, int]]:
        if project.book.sections:
            return project.book.section_ranges()
        return make_file_line_ranges(project.markers, len(project.phrase_groups))

    @staticmethod
    def phrase_groups_to_dict(project: Project) -> dict:
        return book_to_project_text_json_dict(project.book)


def make_app_metadata_sections(
    book: Book,
    markers: set[int],
    phrase_to_text_segment_start_indices: list[int],
    text_segment_count: int,
) -> list[AppMetadataSection]:
    """Section overlay for ABR metadata, over the whole book.

    Mirrors ProjectBookUtil.get_section_ranges, without needing a Project:
    book sections when present, else marker-derived line ranges.
    """
    sections: list[AppMetadataSection] = []
    book_sections = book.sections
    section_ranges = (
        book.section_ranges()
        if book.sections
        else make_file_line_ranges(markers, len(book.phrase_groups))
    )

    if len(book_sections) != len(section_ranges):
        return sections

    for section, (section_start, section_end) in zip(book_sections, section_ranges):
        start_index = phrase_to_text_segment_start_indices[section_start]
        if section_end < len(phrase_to_text_segment_start_indices):
            end_index = phrase_to_text_segment_start_indices[section_end]
        else:
            end_index = text_segment_count

        sections.append(AppMetadataSection(
            title=section.title,
            start_index=start_index,
            end_index=end_index,
        ))

    return sections
