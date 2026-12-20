"""
Re-applies display formatting and display images from an EPUB to an existing
project's text.

Unlike re-importing, this changes only `Phrase.fmt` and the groups' EPUB image
references (`PhraseGroup.images_before` / `images_after`): text, phrase groups,
sections, generated audio, markers and dialog assignments are untouched,
because display data is not part of any audio or text identity. External image
references (file names other than `img-NNNN.*`, added by other tools) are kept.
See docs-dev/text-formatting-layer.md and docs-dev/epub-images.md
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tts_audiobook_tool.app_types import Book, BookSection
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.text_ops.epub_extractor import (
    EpubChapterTextExtractor,
    EpubExtractor,
    EpubTextChapter,
)
from tts_audiobook_tool.text_ops.epub_images import (
    EpubImageLibrary,
    assign_epub_images,
    is_epub_image_file_name,
)
from tts_audiobook_tool.text_ops.format_attach import attach_formatting_to_groups
from tts_audiobook_tool.text_ops.text_format import StyledText


@dataclass
class EpubFormatReapplyResult:
    num_sections: int = 0
    num_paired_sections: int = 0
    # Sections with no matching EPUB section; their formatting is left as-is
    unpaired_section_titles: list[str] = field(default_factory=list)
    num_formatted_phrases: int = 0
    num_words: int = 0
    # Words of paired sections that matched no EPUB word, and so are unformatted
    num_unmatched_words: int = 0
    significant_warnings: list[str] = field(default_factory=list)
    # Image references placed, and the image files they use (keyed by project
    # image file name); the caller writes the files to the project
    num_images: int = 0
    images: dict[str, bytes] = field(default_factory=dict)
    # External image references kept (see ExternalImageRefs), and their file
    # names, which the caller keeps in the project's images directory
    num_external_images: int = 0
    external_image_names: set[str] = field(default_factory=set)

    @property
    def num_image_files(self) -> int:
        return len(self.images)


def pair_sections(
        sections: list[BookSection],
        chapters: list[EpubTextChapter],
) -> list[tuple[BookSection, EpubTextChapter | None]]:
    """
    Pairs project sections with the EPUB sections import would create
    (import makes one section per kept EPUB section, with its title).
    Sections pair in order by identical title, so deleted sections or a changed
    extractor degrade to unpaired sections rather than misplaced formatting.
    """
    if len(sections) == len(chapters) and all(
        section.title == chapter.title for section, chapter in zip(sections, chapters)
    ):
        return list(zip(sections, chapters))

    result: list[tuple[BookSection, EpubTextChapter | None]] = []
    cursor = 0
    for section in sections:
        match_index = next(
            (index for index in range(cursor, len(chapters)) if chapters[index].title == section.title),
            None,
        )
        if match_index is None:
            result.append((section, None))
        else:
            result.append((section, chapters[match_index]))
            cursor = match_index + 1
    return result


@dataclass
class ExternalImageRefs:
    """A group's image references that EPUB import didn't create (name, page ordinal)."""
    before: list[tuple[str, int]]
    after: list[tuple[str, int]]

    @staticmethod
    def of(group: PhraseGroup) -> ExternalImageRefs:
        def external(images: list[str], pages: list[int]) -> list[tuple[str, int]]:
            return [(name, page) for name, page in zip(images, pages) if not is_epub_image_file_name(name)]
        return ExternalImageRefs(
            before=external(group.images_before, group.image_pages("before")),
            after=external(group.images_after, group.image_pages("after")),
        )

    def restore(self, group: PhraseGroup) -> None:
        """
        Adds the references back to a group whose EPUB images were just
        assigned, next to the text: after the EPUB images before it, and
        before the EPUB images after it. Page ordinal lists stay parallel and
        are dropped when all zero.
        """
        if self.before:
            pages = group.image_pages("before") + [page for _, page in self.before]
            group.images_before = group.images_before + [name for name, _ in self.before]
            group.images_before_pages = pages if any(pages) else []
        if self.after:
            pages = [page for _, page in self.after] + group.image_pages("after")
            group.images_after = [name for name, _ in self.after] + group.images_after
            group.images_after_pages = pages if any(pages) else []


def reapply_epub_formatting(
        book: Book,
        epub_path: str,
        extractor: EpubChapterTextExtractor | None = None,
) -> EpubFormatReapplyResult | str:
    """
    Sets `fmt` on the phrases of every section that pairs with an EPUB section,
    replacing existing values, and replaces the EPUB image references of every
    group (groups of unpaired sections end up with none); external image
    references are kept (see ExternalImageRefs). Mutates `book` in place; the
    caller persists it, writes `result.images` and keeps
    `result.external_image_names`.
    Returns an error string when the EPUB yields no readable sections.
    """
    extraction = EpubExtractor.extract_import_chapters(epub_path, extractor)
    if not extraction.chapters:
        details = "; ".join(extraction.significant_warnings)
        return "No readable EPUB sections found" + (f": {details}" if details else "")

    result = EpubFormatReapplyResult(
        num_sections=len(book.sections),
        significant_warnings=list(extraction.significant_warnings),
    )
    pairs = pair_sections(book.sections, extraction.chapters)
    for section, chapter in pairs:
        if chapter is None:
            result.unpaired_section_titles.append(section.title)
            continue
        source = chapter.styled if chapter.styled is not None else StyledText.plain(chapter.text)
        alignment = attach_formatting_to_groups(section.phrase_groups, source)
        result.num_paired_sections += 1
        result.num_words += alignment.num_words
        result.num_unmatched_words += alignment.num_unmatched_words

    groups = book.phrase_groups
    external_refs = [ExternalImageRefs.of(group) for group in groups]
    image_assignment = assign_epub_images(
        [(section.phrase_groups, chapter) for section, chapter in pairs],
        extraction.image_library or EpubImageLibrary.load(epub_path),
        extraction.image_references,
    )
    result.num_images = image_assignment.num_placed
    result.images = image_assignment.files
    for group, refs in zip(groups, external_refs, strict=True):
        refs.restore(group)
        for name, _ in (*refs.before, *refs.after):
            result.num_external_images += 1
            result.external_image_names.add(name)

    result.num_formatted_phrases = sum(
        1
        for group in book.phrase_groups
        for phrase in group.phrases
        if phrase.fmt is not None
    )
    return result
