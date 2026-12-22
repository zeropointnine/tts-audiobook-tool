from __future__ import annotations

import os
import posixpath
import re
import shutil
import importlib
import tempfile
import zipfile
from dataclasses import dataclass, field, replace
from html import unescape
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from tts_audiobook_tool.app_types import BookSection, SegmentationStrategy
from tts_audiobook_tool.app_support import app_text
from tts_audiobook_tool.constants import COL_DEFAULT, COL_DIM, PROJECT_TEXT_EPUB_FILE_NAME
from tts_audiobook_tool.text_util import strip_ansi_codes
from tts_audiobook_tool.text_ops.epub_section_skip_detector import EpubSectionSkipDecision, EpubSectionSkipDetector
from tts_audiobook_tool.l import L
from tts_audiobook_tool.app_types.phrase import PhraseGroup, Reason
from tts_audiobook_tool.text_ops.phrase_grouper import PhraseGrouper
from tts_audiobook_tool.text_ops.heading_end_detector import recompute_heading_ends
from tts_audiobook_tool.text_ops import epub_css
from tts_audiobook_tool.text_ops.epub_css import EpubCssResolver, EpubStylesheets
from tts_audiobook_tool.text_ops.format_attach import attach_formatting_to_groups, mark_title_heading
from tts_audiobook_tool.text_ops.text_format import StyledText

if TYPE_CHECKING:
    from tts_audiobook_tool.text_ops.epub_images import EpubImageLibrary, EpubImageReferences


# Name fragments of classes that mark a CSS-only scene break, matched against
# lowercased class names with `-`, `_` and whitespace removed. Chosen from a
# survey of publisher markup; see docs-dev/epub-import-flow.md.
SCENE_BREAK_CLASS_FRAGMENTS = (
    "spacebreak",
    "scenebreak",
    "sectionbreak",
    "secbreak",
    "sectbreak",
    "textbreak",
)
# Whole class names such as `SB1` or `sb3` (Macmillan/Tor "space break")
SCENE_BREAK_SB_CLASS_RE = re.compile(r"sb\d*")


def count_words(text: str) -> int:
    """Number of words (whitespace-separated runs, as in text_format.align_masks)."""
    return len(text.split())


@dataclass(frozen=True)
class EpubNavigationTarget:
    title: str
    path: str
    fragment: str
    href: str
    order: int
    depth: int = 0


@dataclass
class EpubSourceChapter:
    title: str
    href: str
    media_type: str
    html: str
    navigation_targets: list[EpubNavigationTarget] = field(default_factory=list)
    # The document's stylesheets, for display formatting; None when it has none
    css: EpubCssResolver | None = None
    # Whether an image (package path) is displayed at its position in the text
    # (epub_images.make_display_image_predicate); None when unknown, in which
    # case every image-only block is a spacer. See `append_node_text`.
    is_display_image: Callable[[str], bool] | None = None
    # Skipped as reading text by EpubSectionSkipDetector, but kept in the
    # pipeline for its images: extraction yields no text, slices or navigation,
    # so assembly treats it as a text-less image page and the dropped-section
    # carry-over moves its images to the next kept chapter. Only set for
    # image-only sections; text-bearing skips are dropped as before.
    suppress_text: bool = False


# `EpubImageAnchor.word_offset` value meaning "after all of the text"
EPUB_IMAGE_OFFSET_END = 1 << 60


@dataclass(frozen=True)
class EpubImageAnchor:
    """
    A display image found in EPUB body content (see
    docs-dev/epub-images.md).
    `path` is the image resource's package path (EbookLib `file_name` form).
    `word_offset` is the number of words of the containing text (a slice, an
    extraction result or an assembled chapter) that precede the image.
    `source_href` is the document the image is in, set once the anchor joins an
    assembled chapter (splits a dropped chapter's images into image pages).
    """
    path: str
    word_offset: int
    source_href: str = ""


@dataclass(frozen=True)
class EpubImagePage:
    """
    A text-less image page: the images of one source document that has no
    text. Shown outside the text by the browser player (in the card of its run
    of pages) when it is in a chapter's `opening_pages` / `closing_pages`.
    Also the unit
    `EpubExtractor.take_opening_pages` decides on. See docs-dev/epub-images.md
    """
    href: str
    # The page's anchors, in document order. Their word offsets are unused
    # once the page is in a chapter's opening or closing pages.
    anchors: list[EpubImageAnchor]
    is_front_matter: bool = False


@dataclass
class EpubTextChapter:
    title: str
    href: str
    text: str
    # Source styles for display formatting; None when the chapter has none.
    # Its words match `text`; whitespace may differ (see text_format.align_masks).
    styled: StyledText | None = None
    # Display images, in document order, with offsets into `text`
    images: list[EpubImageAnchor] = field(default_factory=list)
    # Image pages (text-less documents) that belong to no section with text,
    # shown in cards of their own outside the chapter's text, in reading
    # order: those before the chapter (pages before the book's first TOC
    # target, text-less TOC sections such as "Cover" or "Color Gallery",
    # dropped sections), and those after it with no text following (eg a bonus
    # gallery at the end of the book). The chapter's own image-only pages (its
    # title page, an opening spread, an illustration of its last scene) are in
    # `images`. See docs-dev/epub-images.md
    opening_pages: list[EpubImagePage] = field(default_factory=list)
    closing_pages: list[EpubImagePage] = field(default_factory=list)


@dataclass
class EpubTextSlice:
    text: str
    navigation_target: EpubNavigationTarget | None = None
    styled: StyledText | None = None
    images: list[EpubImageAnchor] = field(default_factory=list)


@dataclass
class EpubTextExtractionResult:
    text: str
    warnings: list[str] = field(default_factory=list)
    significant_warnings: list[str] = field(default_factory=list)
    slices: list[EpubTextSlice] = field(default_factory=list)
    has_unresolved_navigation_target: bool = False
    styled: StyledText | None = None
    images: list[EpubImageAnchor] = field(default_factory=list)
    # The document's first text is a CSS-only scene-break paragraph, ie the
    # scene break is with the previous document (`is_scene_break_paragraph`)
    opens_with_scene_break: bool = False


@dataclass
class EpubTextExtractionStats:
    inline_whitespace_repairs: int = 0
    opens_with_scene_break: bool = False


@dataclass
class EpubImportResult:
    phrase_groups: list[PhraseGroup]
    raw_text: str
    section_start_indices: list[int]
    chapters: list[EpubTextChapter]
    book_title: str = ""
    warnings: list[str] = field(default_factory=list)
    significant_warnings: list[str] = field(default_factory=list)
    # Image files referenced by `phrase_groups` (PhraseGroup.images_before /
    # images_after), keyed by project image file name; written to the
    # project's images subdirectory on commit
    images: dict[str, bytes] = field(default_factory=dict)


@dataclass
class EpubChapterExtraction:
    chapters: list[EpubTextChapter]
    book_title: str = ""
    warnings: list[str] = field(default_factory=list)
    significant_warnings: list[str] = field(default_factory=list)
    # The EPUB's images; None when not loaded
    image_library: EpubImageLibrary | None = None
    # What the source documents say about each image; None when the EPUB has no images
    image_references: EpubImageReferences | None = None


class EpubChapterTextExtractor(Protocol):
    def extract_text(self, chapter: EpubSourceChapter) -> EpubTextExtractionResult:
        ...


class BeautifulSoupEpubChapterTextExtractor:
    SKIP_TAGS = {
        "audio",
        "button",
        "canvas",
        "form",
        "head",
        "iframe",
        "img",
        "input",
        "nav",
        "noscript",
        "object",
        "script",
        "select",
        "style",
        "svg",
        "textarea",
        "title",
        "video",
    }
    BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "caption",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
    INLINE_WHITESPACE_REPAIR_WARNING_PREFIX = "EPUB text extraction repaired inline spacing"
    INLINE_WHITESPACE_REPAIR_WARNING_THRESHOLD = 10
    INLINE_TAGS = {
        "a",
        "abbr",
        "b",
        "bdi",
        "bdo",
        "cite",
        "code",
        "data",
        "dfn",
        "em",
        "i",
        "kbd",
        "mark",
        "q",
        "rp",
        "rt",
        "ruby",
        "s",
        "samp",
        "small",
        "span",
        "strong",
        "sub",
        "sup",
        "time",
        "u",
        "var",
        "wbr",
    }

    def extract_text(self, chapter: EpubSourceChapter) -> EpubTextExtractionResult:
        BeautifulSoup = self.import_beautiful_soup()
        soup = BeautifulSoup(chapter.html, "html.parser")
        stats = EpubTextExtractionStats()
        warnings: list[str] = []
        significant_warnings: list[str] = []
        target_fragments = {
            target.fragment
            for target in chapter.navigation_targets
            if target.fragment
        }
        anchor_piece_indices: dict[str, int] = {}

        root = soup.body or soup
        pieces: list[str] = []
        # Style mask of each styled text piece, keyed by its index in `pieces`
        piece_styles: dict[int, int] = {}
        # Display images as (piece index, raw src), in document order
        image_sources: list[tuple[int, str]] = []
        self.append_node_text(
            root,
            pieces,
            stats,
            target_fragments=target_fragments,
            anchor_piece_indices=anchor_piece_indices,
            piece_styles=piece_styles,
            css=chapter.css,
            image_sources=image_sources,
            is_display_source=self.make_display_source_predicate(chapter),
        )
        text = self.normalize_output_text("".join(pieces))
        image_piece_anchors = self.resolve_image_sources(chapter.href, image_sources)
        if chapter.suppress_text:
            # A section skipped as text but kept for its images (see
            # `EpubSourceChapter.suppress_text`). The DOM walk above still
            # decides which images are block illustrations (not inline gaiji);
            # no text, slices, styles or navigation targets are produced, so
            # assembly treats it as a text-less image page.
            return EpubTextExtractionResult(
                text="",
                images=self.make_image_anchors(pieces, image_piece_anchors, 0),
            )
        slices, navigation_warnings, has_unresolved_navigation_target = self.make_text_slices(
            chapter,
            pieces,
            anchor_piece_indices,
            piece_styles,
            image_piece_anchors,
        )
        warnings.extend(navigation_warnings)
        significant_warnings.extend(navigation_warnings)

        if stats.inline_whitespace_repairs >= self.INLINE_WHITESPACE_REPAIR_WARNING_THRESHOLD:
            warning = (
                f"{self.INLINE_WHITESPACE_REPAIR_WARNING_PREFIX} {stats.inline_whitespace_repairs} times "
                f"in {chapter.href}. Some inline spacing in this EPUB needed cleanup during import; "
                "review imported text if spacing looks unusual."
            )
            warnings.append(warning)
            significant_warnings.append(warning)

        if not text:
            warning = EpubExtractor.format_warning("No readable body text found in", chapter.href)
            warnings.append(warning)
            if not self.is_likely_non_reading_chapter(chapter):
                significant_warnings.append(warning)

        return EpubTextExtractionResult(
            text=text,
            warnings=warnings,
            significant_warnings=significant_warnings,
            slices=slices,
            has_unresolved_navigation_target=has_unresolved_navigation_target,
            styled=self.make_styled_text(pieces, piece_styles) if piece_styles else None,
            images=self.make_image_anchors(pieces, image_piece_anchors, 0),
            opens_with_scene_break=stats.opens_with_scene_break,
        )

    @classmethod
    def is_likely_non_reading_chapter(cls, chapter: EpubSourceChapter) -> bool:
        if EpubSectionSkipDetector.is_likely_empty_non_reading_section(chapter.href, chapter.title):
            return True
        return cls.is_image_only_chapter(chapter.html)

    @classmethod
    def is_image_only_chapter(cls, html: str) -> bool:
        BeautifulSoup = cls.import_beautiful_soup()
        soup = BeautifulSoup(html, "html.parser")
        root = soup.body or soup
        if not root.find("img") and not root.find("image"):
            return False

        for tag in root.find_all(list(cls.SKIP_TAGS)):
            tag.decompose()

        text = cls.normalize_output_text(root.get_text(" "))
        return not text

    @staticmethod
    def is_comment_node(node: Any) -> bool:
        """
        Whether node is an HTML comment (`<!-- ... -->`).

        BeautifulSoup parses comments as NavigableString subclasses with `name` None, so without an explicit
        check they would be emitted as readable text. Comments are never rendered by readers; in practice they
        hold things like publisher-tooling leftovers, e.g. a commented-out duplicate `<img>` for Kindle.
        """
        try:
            Comment = getattr(importlib.import_module("bs4"), "Comment")
        except Exception as e:
            raise ImportError("Missing dependency beautifulsoup4. Reinstall requirements for EPUB import support.") from e
        return isinstance(node, Comment)

    @staticmethod
    def import_beautiful_soup() -> Any:
        try:
            module = importlib.import_module("bs4")
            return getattr(module, "BeautifulSoup")
        except Exception as e:
            raise ImportError("Missing dependency beautifulsoup4. Reinstall requirements for EPUB import support.") from e

    def node_to_text(self, node: Any, stats: EpubTextExtractionStats | None = None) -> str:
        stats = stats or EpubTextExtractionStats()
        pieces: list[str] = []
        self.append_node_text(node, pieces, stats)
        return "".join(pieces)

    def append_node_text(
            self,
            node: Any,
            pieces: list[str],
            stats: EpubTextExtractionStats,
            target_fragments: set[str] | None = None,
            anchor_piece_indices: dict[str, int] | None = None,
            piece_styles: dict[int, int] | None = None,
            style: int = 0,
            css: EpubCssResolver | None = None,
            image_sources: list[tuple[int, str]] | None = None,
            is_display_source: Callable[[str], bool] | None = None,
    ) -> None:
        """
        `piece_styles`, when given, receives the display-style mask of each
        styled text piece by its index in `pieces`; `style` is the mask
        inherited from ancestor elements, and `css` resolves the document's
        stylesheet rules (see docs-dev/text-formatting-layer.md).
        `image_sources`, when given, receives (piece index, raw src) of each
        block-level display image (`<img>` or SVG `<image>`), in document order.
        `is_display_source`, when given, tells whether a raw image src is
        displayed in the text (see `has_only_display_images`).
        """
        name = getattr(node, "name", None)

        if target_fragments and anchor_piece_indices is not None and hasattr(node, "get"):
            anchor_values = [node.get("id")]
            if name == "a":
                anchor_values.append(node.get("name"))
            for anchor_value in anchor_values:
                if anchor_value in target_fragments and anchor_value not in anchor_piece_indices:
                    anchor_piece_indices[anchor_value] = len(pieces)

        if name in self.SKIP_TAGS:
            if image_sources is not None and name in ("img", "svg"):
                self.record_image_sources(node, pieces, image_sources)
            return
        if name == "br":
            pieces.append("\n")
            return
        if name == "hr":
            self.ensure_block_boundary(pieces)
            pieces.append("* * *\n\n")
            return
        is_block = name in self.BLOCK_TAGS
        if is_block:
            self.ensure_block_boundary(pieces)
            if self.is_scene_break_paragraph(node, css):
                if any(piece.strip() for piece in pieces):
                    self.ensure_block_boundary(pieces, line_breaks=3)
                else:
                    # The break is with the previous document; see
                    # EpubExtractor.document_boundary_separator
                    stats.opens_with_scene_break = True
        if name == "li":
            pieces.append("- ")
        content_start = len(pieces)
        image_start = len(image_sources) if image_sources is not None else 0
        if piece_styles is not None:
            style = self.get_node_style(node, style, css)

        if not hasattr(node, "children"):
            piece_count = len(pieces)
            self.append_text_node(str(node), pieces)
            self.record_piece_style(pieces, piece_styles, piece_count, style)
        else:
            for child in node.children:
                if self.is_comment_node(child):
                    continue
                child_name = getattr(child, "name", None)
                if child_name is None:
                    piece_count = len(pieces)
                    self.append_text_node(str(child), pieces, name, child, stats)
                    self.record_piece_style(pieces, piece_styles, piece_count, style)
                else:
                    self.append_node_text(
                        child,
                        pieces,
                        stats,
                        target_fragments=target_fragments,
                        anchor_piece_indices=anchor_piece_indices,
                        piece_styles=piece_styles,
                        style=style,
                        css=css,
                        image_sources=image_sources,
                        is_display_source=is_display_source,
                    )

        if is_block:
            # Empty blocks can be intentional spacers or image-only ornaments.
            # Keep that signal explicit, rather than inferring it from the sum
            # of paragraph boundaries contributed by nested layout wrappers.
            # A block holding only illustrations that are displayed in the text
            # is not a spacer: the image itself separates the paragraphs, which
            # are not otherwise a scene break (see docs-dev/epub-images.md).
            # Append only, so a spacer nested inside keeps its space break.
            is_spacer = (
                not any(piece.strip() for piece in pieces[content_start:])
                and not self.has_only_display_images(image_sources, image_start, is_display_source)
            )
            self.ensure_block_boundary(pieces, line_breaks=3 if is_spacer else 2)

    @classmethod
    def record_image_sources(cls, node: Any, pieces: list[str], image_sources: list[tuple[int, str]]) -> None:
        """
        Records the display image(s) of an `<img>` or `<svg>` element.
        Inline images (eg gaiji, small glyph images within a line of text) are
        not display images and are ignored.
        """
        if cls.is_inline_image(node):
            return
        if node.name == "img":
            src = node.get("src")
            if isinstance(src, str) and src.strip():
                image_sources.append((len(pieces), src.strip()))
            return
        # SVG-wrapped image, common for full-page illustrations
        for image in node.find_all("image"):
            src = image.get("xlink:href") or image.get("href")
            if isinstance(src, str) and src.strip():
                image_sources.append((len(pieces), src.strip()))

    @classmethod
    def is_inline_image(cls, node: Any) -> bool:
        """
        Whether an image element sits within a run of text: it has a gaiji
        class, or the nearest non-inline ancestor directly contains readable
        text (as opposed to text in separate blocks, such as a caption).
        """
        if any("gaiji" in class_name.lower() for class_name in cls.get_node_classes(node)):
            return True
        container = getattr(node, "parent", None)
        while container is not None and getattr(container, "name", None) in cls.INLINE_TAGS:
            container = getattr(container, "parent", None)
        if container is None:
            return False
        for child in getattr(container, "children", []):
            if child is node or cls.is_comment_node(child):
                continue
            child_name = getattr(child, "name", None)
            if child_name is None:
                if str(child).strip():
                    return True
            elif child_name in cls.INLINE_TAGS and cls.normalize_inline_text(child.get_text(" ")):
                return True
        return False

    @classmethod
    def make_display_source_predicate(cls, chapter: EpubSourceChapter) -> Callable[[str], bool] | None:
        """Whether a raw image src in `chapter` names a displayed image; None when unknown."""
        is_display_image = chapter.is_display_image
        if is_display_image is None:
            return None

        def is_display_source(src: str) -> bool:
            resolved = cls.resolve_image_sources(chapter.href, [(0, src)])
            return bool(resolved) and is_display_image(resolved[0][1])

        return is_display_source

    @staticmethod
    def has_only_display_images(
            image_sources: list[tuple[int, str]] | None,
            start: int,
            is_display_source: Callable[[str], bool] | None,
    ) -> bool:
        """
        Whether the images recorded since `start` (a block's images) are all
        displayed in the text, and there is at least one. A block mixing an
        illustration with an ornament or an unreadable image does not qualify.
        """
        if image_sources is None or is_display_source is None:
            return False
        sources = image_sources[start:]
        return bool(sources) and all(is_display_source(src) for _, src in sources)

    @staticmethod
    def resolve_image_sources(document_href: str, image_sources: list[tuple[int, str]]) -> list[tuple[int, str]]:
        """
        Resolves raw image `src` values relative to the referencing document,
        to package paths. External and data URLs are dropped.
        """
        result: list[tuple[int, str]] = []
        base_dir = posixpath.dirname(document_href)
        for piece_index, src in image_sources:
            parts = urlsplit(src)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            path = posixpath.normpath(posixpath.join(base_dir, unquote(parts.path)))
            if path.startswith("../") or path == "..":
                continue
            result.append((piece_index, path.lstrip("/")))
        return result

    @classmethod
    def make_image_anchors(
            cls,
            pieces: list[str],
            image_piece_anchors: list[tuple[int, str]],
            start: int,
            end: int | None = None,
    ) -> list[EpubImageAnchor]:
        """Image anchors for the images within pieces[start:end], with word offsets relative to `start`."""
        result: list[EpubImageAnchor] = []
        for piece_index, path in image_piece_anchors:
            if piece_index < start or (end is not None and piece_index >= end):
                continue
            preceding_text = cls.normalize_output_text("".join(pieces[start:piece_index]))
            result.append(EpubImageAnchor(path, count_words(preceding_text)))
        return result

    @classmethod
    def get_node_style(cls, node: Any, inherited_style: int, css: EpubCssResolver | None = None) -> int:
        """
        Display-style mask of an element, given the mask of its ancestors:
        tag defaults, then stylesheet rules, then its inline `style` attribute.
        """
        tag = (getattr(node, "name", None) or "").lower()
        return epub_css.resolve_style(tag, inherited_style, cls.get_node_declarations(node, css))

    @staticmethod
    def get_node_classes(node: Any) -> frozenset[str]:
        raw_classes = (node.get("class") or []) if hasattr(node, "get") else []
        return frozenset(raw_classes.split() if isinstance(raw_classes, str) else raw_classes)

    @classmethod
    def get_node_declarations(cls, node: Any, css: EpubCssResolver | None) -> dict[str, str]:
        """An element's own resolved declarations: stylesheet rules, then its inline `style` attribute."""
        tag = (getattr(node, "name", None) or "").lower()
        declarations: dict[str, str] = {}
        if hasattr(node, "get"):
            if css is not None:
                element_id = node.get("id")
                declarations.update(css.declarations_for(
                    tag, cls.get_node_classes(node), element_id if isinstance(element_id, str) else None
                ))
            inline_css = node.get("style")
            if isinstance(inline_css, str) and inline_css:
                declarations.update(epub_css.parse_declarations(inline_css))
        return declarations

    @staticmethod
    def is_scene_break_class(class_name: str) -> bool:
        """
        Whether a class name semantically denotes a scene break, eg `space-break`,
        `x04-Space-Break-FL`, `scenebreak`, `section_break` or `SB1`.
        Bare `space`, `break` or `transition` do not qualify (eg `copyright-space`,
        `pagebreak`). See docs-dev/epub-import-flow.md.
        """
        normalized = re.sub(r"[-_\s]", "", class_name.lower())
        if any(fragment in normalized for fragment in SCENE_BREAK_CLASS_FRAGMENTS):
            return True
        return SCENE_BREAK_SB_CLASS_RE.fullmatch(normalized) is not None

    @classmethod
    def starts_after_scene_break(cls, node: Any, pieces: list[str], css: EpubCssResolver | None) -> bool:
        """
        Whether a paragraph-like element is the first prose after a CSS-only scene
        break: it is a scene-break paragraph (`is_scene_break_paragraph`) and
        readable text precedes it in the document.
        """
        return cls.is_scene_break_paragraph(node, css) and any(piece.strip() for piece in pieces)

    @classmethod
    def is_scene_break_paragraph(cls, node: Any, css: EpubCssResolver | None) -> bool:
        """
        Whether a paragraph-like element opens a scene after a CSS-only scene
        break: it has a scene-break class name (`is_scene_break_class`) whose
        styling gives it space above, and it has vocalizable text. Ornament
        elements (eg `* * *`) are excluded; segmentation already treats them as
        breaks.
        """
        if getattr(node, "name", None) not in ("p", "div") or css is None:
            return False
        if not any(cls.is_scene_break_class(class_name) for class_name in cls.get_node_classes(node)):
            return False
        if not epub_css.has_space_above(cls.get_node_declarations(node, css)):
            return False
        return app_text.is_vocalizable(node.get_text(" "))

    @staticmethod
    def record_piece_style(
            pieces: list[str],
            piece_styles: dict[int, int] | None,
            previous_piece_count: int,
            style: int,
    ) -> None:
        if piece_styles is None or not style:
            return
        for index in range(previous_piece_count, len(pieces)):
            piece_styles[index] = style

    @staticmethod
    def make_styled_text(
            pieces: list[str],
            piece_styles: dict[int, int],
            start: int = 0,
            end: int | None = None,
    ) -> StyledText:
        """
        Styled source text for pieces[start:end]. Not whitespace-normalized:
        its words match `normalize_output_text` of the same pieces, which is all
        `text_format.align_masks` requires.
        """
        texts: list[str] = []
        masks: list[int] = []
        for index in range(start, len(pieces) if end is None else end):
            text = unescape(pieces[index]).replace("\xa0", " ")
            texts.append(text)
            masks.extend([piece_styles.get(index, 0)] * len(text))
        return StyledText("".join(texts), masks)

    @staticmethod
    def ensure_block_boundary(pieces: list[str], line_breaks: int = 2) -> None:
        """Request paragraph spacing without multiplying it through nesting.

        Append only: navigation anchors refer to indices in `pieces`, so existing
        entries must not be merged or rewritten. Explicit br/spacer runs survive.
        """
        trailing_breaks = 0
        for piece in reversed(pieces):
            for char in reversed(piece):
                if not char.isspace():
                    if trailing_breaks < line_breaks:
                        pieces.append("\n" * (line_breaks - trailing_breaks))
                    return
                trailing_breaks += char == "\n"
            if trailing_breaks >= line_breaks:
                return
        if trailing_breaks < line_breaks:
            pieces.append("\n" * (line_breaks - trailing_breaks))

    @classmethod
    def make_text_slices(
            cls,
            chapter: EpubSourceChapter,
            pieces: list[str],
            anchor_piece_indices: dict[str, int],
            piece_styles: dict[int, int] | None = None,
            image_piece_anchors: list[tuple[int, str]] | None = None,
    ) -> tuple[list[EpubTextSlice], list[str], bool]:
        warnings: list[str] = []
        image_piece_anchors = image_piece_anchors or []

        def make_styled(start: int, end: int | None) -> StyledText | None:
            if not piece_styles:
                return None
            return cls.make_styled_text(pieces, piece_styles, start, end)

        has_unresolved_navigation_target = False
        targets_by_piece_index: dict[int, EpubNavigationTarget] = {}

        for target in chapter.navigation_targets:
            if target.fragment:
                piece_index = anchor_piece_indices.get(target.fragment)
                if piece_index is None:
                    warnings.append(
                        EpubExtractor.format_warning(
                            "EPUB navigation target not found in",
                            f"{chapter.href}: {target.href}",
                        )
                    )
                    has_unresolved_navigation_target = True
                    continue
            else:
                piece_index = 0

            previous = targets_by_piece_index.get(piece_index)
            if (
                previous is None
                or target.depth > previous.depth
                or (target.depth == previous.depth and target.order < previous.order)
            ):
                targets_by_piece_index[piece_index] = target

        targets_in_nav_order = sorted(
            targets_by_piece_index.items(),
            key=lambda item: item[1].order,
        )
        accepted_boundaries: list[tuple[int, EpubNavigationTarget]] = []
        last_piece_index = -1
        for piece_index, target in targets_in_nav_order:
            if piece_index < last_piece_index:
                warnings.append(
                    EpubExtractor.format_warning(
                        "EPUB navigation target is out of reading order in",
                        f"{chapter.href}: {target.href}",
                    )
                )
                continue
            accepted_boundaries.append((piece_index, target))
            last_piece_index = piece_index

        accepted_boundaries.sort(key=lambda item: item[0])
        slices: list[EpubTextSlice] = []
        start_piece_index = 0
        current_target: EpubNavigationTarget | None = None
        # Images of a dropped empty leading slice move to the next slice's start
        pending_images: list[EpubImageAnchor] = []
        for piece_index, target in accepted_boundaries:
            raw_text = "".join(pieces[start_piece_index:piece_index])
            normalized_text = cls.normalize_output_text(raw_text)
            images = pending_images + cls.make_image_anchors(
                pieces, image_piece_anchors, start_piece_index, piece_index
            )
            if normalized_text or current_target is not None:
                slices.append(EpubTextSlice(
                    normalized_text, current_target, make_styled(start_piece_index, piece_index), images
                ))
                pending_images = []
            else:
                pending_images = [EpubImageAnchor(image.path, 0) for image in images]
            current_target = target
            start_piece_index = piece_index

        raw_text = "".join(pieces[start_piece_index:])
        normalized_text = cls.normalize_output_text(raw_text)
        images = pending_images + cls.make_image_anchors(pieces, image_piece_anchors, start_piece_index)
        if normalized_text or current_target is not None or not slices:
            slices.append(EpubTextSlice(
                normalized_text, current_target, make_styled(start_piece_index, None), images
            ))
        elif images:
            # Images after the last kept slice's text
            slices[-1].images.extend(EpubImageAnchor(image.path, EPUB_IMAGE_OFFSET_END) for image in images)
        return slices, warnings, has_unresolved_navigation_target

    @classmethod
    def append_text_node(
            cls,
            text: str,
            pieces: list[str],
            parent_name: str | None = None,
            text_node: Any | None = None,
            stats: EpubTextExtractionStats | None = None,
    ) -> None:
        if not text.strip() and "\n" in text:
            if cls.should_repair_inline_whitespace_separator(parent_name, pieces, text_node):
                # Some EPUB conversion pipelines produce very ugly but technically recoverable markup where
                # normal inline word/sentence separators are represented as whitespace-only inline elements,
                # for example:
                #
                #   <span>Will it happen?</span><span>\n</span><span>That is the idea.</span>
                #
                # Treating all such newline-only text as structural indentation concatenates neighboring
                # sentences (`happen?That`). Treating all HTML newlines as paragraph breaks would be worse,
                # because most EPUB XHTML is pretty-printed with irrelevant indentation between block tags.
                # This branch is intentionally narrow: only whitespace-only text inside known inline tags,
                # with readable text already emitted and readable sibling content still ahead, is collapsed to
                # one ordinary space. The counter feeds a thresholded user-facing warning so highly affected
                # EPUBs remain visible instead of being silently "fixed".
                if pieces and not pieces[-1].endswith((" ", "\n")):
                    pieces.append(" ")
                if stats is not None:
                    stats.inline_whitespace_repairs += 1
            return
        pieces.append(text)

    @classmethod
    def should_repair_inline_whitespace_separator(
            cls,
            parent_name: str | None,
            pieces: list[str],
            text_node: Any | None,
    ) -> bool:
        if parent_name not in cls.INLINE_TAGS:
            return False
        if not pieces or not "".join(pieces).strip():
            return False
        return cls.has_readable_following_sibling(text_node)

    @classmethod
    def has_readable_following_sibling(cls, text_node: Any | None) -> bool:
        sibling = cls.get_next_sibling_after_inline_whitespace_node(text_node)
        while sibling is not None:
            name = getattr(sibling, "name", None)
            if name in cls.SKIP_TAGS:
                sibling = getattr(sibling, "next_sibling", None)
                continue
            if cls.is_comment_node(sibling):
                sibling = getattr(sibling, "next_sibling", None)
                continue
            if name is None:
                if str(sibling).strip():
                    return True
            elif cls.normalize_inline_text(sibling.get_text(" ")):
                return True
            sibling = getattr(sibling, "next_sibling", None)
        return False

    @classmethod
    def get_next_sibling_after_inline_whitespace_node(cls, text_node: Any | None) -> Any | None:
        sibling = getattr(text_node, "next_sibling", None)
        if sibling is not None:
            return sibling

        parent = getattr(text_node, "parent", None)
        while parent is not None and getattr(parent, "name", None) in cls.INLINE_TAGS:
            sibling = getattr(parent, "next_sibling", None)
            if sibling is not None:
                return sibling
            parent = getattr(parent, "parent", None)
        return None

    @staticmethod
    def normalize_inline_text(text: str) -> str:
        text = unescape(text).replace("\xa0", " ")
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def normalize_output_text(text: str) -> str:
        text = unescape(text).replace("\xa0", " ")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = []
        for line in text.split("\n"):
            line = re.sub(r"[ \t]+", " ", line).strip()
            lines.append(line)
        text = "\n".join(lines)
        # Ordinary block boundaries are coalesced during traversal; three or
        # more line breaks now represent explicit spacing, not wrapper depth.
        text = re.sub(r"\n{3,}", "\n\n\n", text)
        return text.strip()


class EpubExtractor:
    DEFAULT_EXTRACTOR = BeautifulSoupEpubChapterTextExtractor()

    @staticmethod
    def get_ebook_title(epub_path: str) -> str:
        _, book_title, _, _ = EpubExtractor.load_source_chapters(epub_path)
        return book_title

    @staticmethod
    def import_epub(
            epub_path: str,
            max_words: int,
            segmentation_strategy: SegmentationStrategy,
            language_code: str,
            dialog_segmentation: bool = False,
            extractor: EpubChapterTextExtractor | None = None
    ) -> EpubImportResult:
        extraction = EpubExtractor.extract_import_chapters(epub_path, extractor)
        warnings = extraction.warnings
        significant_warnings = extraction.significant_warnings

        phrase_groups: list[PhraseGroup] = []
        markers: list[int] = []
        raw_text_parts: list[str] = []
        sections: list[BookSection] = []
        format_mismatch_titles: list[str] = []

        for chapter in extraction.chapters:
            chapter_text = chapter.text
            chapter_phrase_groups = PhraseGrouper.text_to_groups(
                chapter_text,
                max_words=max_words,
                strategy=segmentation_strategy,
                pysbd_lang=language_code,
                dialog_segmentation=dialog_segmentation,
            )
            # Display formatting is attached after segmentation, which only
            # rearranges whitespace (see docs-dev/text-formatting-layer.md)
            if chapter.styled is not None and chapter.styled.has_styles:
                alignment = attach_formatting_to_groups(chapter_phrase_groups, chapter.styled)
                if not alignment.is_exact:
                    format_mismatch_titles.append(chapter.title or chapter.href)
            if phrase_groups:
                markers.append(len(phrase_groups))
            EpubExtractor.mark_last_phrase_as_section(chapter_phrase_groups)
            sections.append(
                BookSection(title=chapter.title, phrase_groups=chapter_phrase_groups)
            )
            phrase_groups.extend(chapter_phrase_groups)
            raw_text_parts.append(chapter_text)

        if format_mismatch_titles:
            # Diagnostic only: formatting is decorative and never blocks import
            L.w(f"EPUB formatting partially unmatched in sections: {format_mismatch_titles}")

        # The same text/title-only pass runs again after confirmed editor saves.
        recompute_heading_ends(sections, language_code)
        raw_text = "\n\n".join(raw_text_parts)

        # Display images, attached after segmentation like formatting
        # (see docs-dev/epub-images.md)
        from tts_audiobook_tool.text_ops.epub_images import EpubImageLibrary, assign_epub_images
        image_assignment = assign_epub_images(
            [(section.phrase_groups, chapter) for section, chapter in zip(sections, extraction.chapters, strict=True)],
            extraction.image_library or EpubImageLibrary.load(epub_path),
            extraction.image_references,
        )

        if not phrase_groups:
            warning = "EPUB import produced no text segments."
            warnings.append(warning)
            significant_warnings.append(warning)
            L.w(warning)

        return EpubImportResult(
            phrase_groups=phrase_groups,
            raw_text=raw_text,
            section_start_indices=markers,
            chapters=extraction.chapters,
            book_title=extraction.book_title,
            warnings=warnings,
            significant_warnings=significant_warnings,
            images=image_assignment.files,
        )

    @staticmethod
    def extract_import_chapters(
            epub_path: str,
            extractor: EpubChapterTextExtractor | None = None,
    ) -> EpubChapterExtraction:
        """
        Loads, extracts and assembles the logical sections that EPUB import keeps,
        in order: one per project `BookSection` created by `import_epub`.
        Also used to re-apply formatting to an existing project.
        """
        source_chapters, book_title, warnings, significant_warnings = EpubExtractor.load_source_chapters(epub_path)
        EpubExtractor.log_warnings(warnings)
        EpubExtractor.log_warnings([warning for warning in significant_warnings if warning not in warnings])
        extractor = extractor or EpubExtractor.DEFAULT_EXTRACTOR

        # Tells the extractor which images are displayed, so that a block holding
        # only illustrations is not a spacer (see docs-dev/epub-images.md)
        from tts_audiobook_tool.text_ops.epub_images import (
            EpubImageLibrary,
            make_display_image_predicate,
            scan_image_references,
        )
        image_library = EpubImageLibrary.load(epub_path)
        image_references = None
        if image_library.zip_members:
            image_references = scan_image_references(source_chapters)
            is_display_image = make_display_image_predicate(image_library, image_references)
            for source_chapter in source_chapters:
                source_chapter.is_display_image = is_display_image

        extracted_chapters: list[tuple[EpubSourceChapter, EpubTextExtractionResult]] = []
        did_report_inline_whitespace_repair_warning = False
        for source_chapter in source_chapters:
            result = extractor.extract_text(source_chapter)
            result_warnings, result_significant_warnings, did_report_inline_whitespace_repair_warning = (
                EpubExtractor.filter_repeated_inline_whitespace_repair_warnings(
                    result.warnings,
                    result.significant_warnings,
                    did_report_inline_whitespace_repair_warning,
                )
            )
            EpubExtractor.log_warnings(result_warnings)
            warnings.extend(result_warnings)
            significant_warnings.extend(result_significant_warnings)
            extracted_chapters.append((source_chapter, result))

        text_chapters = EpubExtractor.assemble_text_chapters(
            extracted_chapters,
            warnings,
            significant_warnings,
        )

        keep_flags: list[bool] = []
        for chapter in text_chapters:
            chapter_text = chapter.text
            if not chapter_text.strip():
                keep_flags.append(False)
                continue
            if not app_text.is_vocalizable(chapter_text):
                # Ornament-only pages (a lone dinkus, divider, etc) contain no
                # speakable text. Keeping them would force a section whose
                # groups are all non-vocalizable, so skip them outright.
                warning = EpubExtractor.format_warning(
                    "Skipped:",
                    f"{chapter.title or chapter.href} (no speakable text)",
                )
                warnings.append(warning)
                significant_warnings.append(warning)
                EpubExtractor.log_warnings([warning])
                keep_flags.append(False)
                continue
            keep_flags.append(True)
        kept_chapters = EpubExtractor.keep_chapters_carrying_images(text_chapters, keep_flags)

        # Headings styled as plain paragraphs are recognized by the section title
        # (see docs-dev/text-formatting-layer.md)
        for chapter in kept_chapters:
            chapter.styled = mark_title_heading(chapter.text, chapter.styled, chapter.title)

        return EpubChapterExtraction(
            chapters=kept_chapters,
            book_title=book_title,
            warnings=warnings,
            significant_warnings=significant_warnings,
            image_library=image_library,
            image_references=image_references,
        )

    @staticmethod
    def assemble_text_chapters(
            extracted_chapters: list[tuple[EpubSourceChapter, EpubTextExtractionResult]],
            warnings: list[str],
            significant_warnings: list[str],
    ) -> list[EpubTextChapter]:
        has_navigation_targets = any(
            source_chapter.navigation_targets
            for source_chapter, _ in extracted_chapters
        )
        has_unresolved_navigation_target = any(
            result.has_unresolved_navigation_target
            for _, result in extracted_chapters
        )
        if has_navigation_targets and not has_unresolved_navigation_target:
            text_chapters, used_navigation = EpubExtractor.assemble_navigation_text_chapters(
                extracted_chapters,
                warnings,
                significant_warnings,
            )
            if used_navigation:
                return text_chapters

        if extracted_chapters:
            warning = "EPUB navigation is unavailable or unusable; section boundaries were derived from spine documents."
            warnings.append(warning)
            significant_warnings.append(warning)
            EpubExtractor.log_warnings([warning])
        return EpubExtractor.make_spine_text_chapters(extracted_chapters)

    @staticmethod
    def make_spine_text_chapters(
            extracted_chapters: list[tuple[EpubSourceChapter, EpubTextExtractionResult]],
    ) -> list[EpubTextChapter]:
        chapters = [
            EpubTextChapter(
                title=source_chapter.title,
                href=source_chapter.href,
                text=result.text,
                styled=result.styled,
                images=[replace(image, source_href=source_chapter.href) for image in result.images],
            )
            for source_chapter, result in extracted_chapters
        ]
        # Without navigation, documents after the book's last text are pages
        # trailing it, not text-less sections: they stay among its text
        return EpubExtractor.keep_chapters_carrying_images(
            chapters, [bool(chapter.text.strip()) for chapter in chapters], trailing_pages_inline=True
        )

    @staticmethod
    def keep_chapters_carrying_images(
            chapters: list[EpubTextChapter],
            keep_flags: list[bool],
            trailing_pages_inline: bool = False,
    ) -> list[EpubTextChapter]:
        """
        Returns the chapters to keep. Images of dropped chapters (eg image-only
        cover and insert pages) become image pages, one per source document,
        that open the next kept chapter, or, when no kept chapter follows, close
        the last one (or, with `trailing_pages_inline`, join the images after
        its text). A dropped chapter's own opening and closing pages move with
        them. See docs-dev/epub-images.md
        """
        kept: list[EpubTextChapter] = []
        pending: list[EpubImagePage] = []
        for chapter, keep in zip(chapters, keep_flags, strict=True):
            if not keep:
                pending.extend(chapter.opening_pages)
                pending.extend(EpubExtractor.split_image_pages(chapter.images, chapter.href))
                pending.extend(chapter.closing_pages)
                continue
            if pending:
                chapter.opening_pages = EpubExtractor.merge_image_pages(pending + chapter.opening_pages)
                pending = []
            kept.append(chapter)
        if pending and kept:
            if trailing_pages_inline:
                kept[-1].images.extend(
                    EpubImageAnchor(anchor.path, EPUB_IMAGE_OFFSET_END, anchor.source_href)
                    for page in pending
                    for anchor in page.anchors
                )
            else:
                kept[-1].closing_pages = EpubExtractor.merge_image_pages(kept[-1].closing_pages + pending)
        return kept

    @staticmethod
    def split_image_pages(anchors: list[EpubImageAnchor], fallback_href: str) -> list[EpubImagePage]:
        """
        Image pages of `anchors`, one per run of anchors from one source
        document (`source_href`, else `fallback_href`)
        """
        pages: list[EpubImagePage] = []
        for anchor in anchors:
            EpubExtractor.append_image_page(pages, EpubImagePage(anchor.source_href or fallback_href, [anchor]))
        return pages

    @staticmethod
    def append_image_page(pages: list[EpubImagePage], page: EpubImagePage) -> None:
        """Appends `page`, merged into the last page when both are of the same document."""
        if pages and pages[-1].href == page.href:
            last = pages[-1]
            pages[-1] = EpubImagePage(last.href, last.anchors + page.anchors, last.is_front_matter)
        else:
            pages.append(page)

    @staticmethod
    def merge_image_pages(pages: list[EpubImagePage]) -> list[EpubImagePage]:
        """`pages` with adjacent pages of the same document merged."""
        result: list[EpubImagePage] = []
        for page in pages:
            EpubExtractor.append_image_page(result, page)
        return result

    @staticmethod
    def assemble_navigation_text_chapters(
            extracted_chapters: list[tuple[EpubSourceChapter, EpubTextExtractionResult]],
            warnings: list[str],
            significant_warnings: list[str],
    ) -> tuple[list[EpubTextChapter], bool]:
        text_chapters: list[EpubTextChapter] = []
        text_parts: list[str] = []
        # Parallel to text_parts; None where a part has no styles
        styled_parts: list[StyledText | None] = []
        # Separator before each text part after the first (document_boundary_separator)
        separators: list[str] = []
        # What lies between the last text part and the next: images of text-less
        # slices, whether all of them are displayed, and whether a text-less
        # document without images was passed
        gap_images: list[str] = []
        gap_all_displayed = True
        gap_has_blank_document = False
        # Images among the text of the chapter being assembled, with offsets
        # into its joined text
        chapter_images: list[EpubImageAnchor] = []
        # Image pages before the first text of the chapter being assembled
        # that belong to no section with text: pages before the book's first
        # navigation target, and those of text-less TOC sections ("Cover",
        # "Color Gallery"). Kept across flushes while the chapter has no text.
        opening_pages: list[EpubImagePage] = []
        # Image pages of the current navigation section before its first text
        # (its title page, an opening spread moved to it). They are the
        # section's own, among its text images, once its text arrives; if
        # another target supersedes the still-empty section, they are pages of
        # a text-less TOC section (opening_pages).
        section_pages: list[EpubImagePage] = []
        # Text-less image pages after the chapter's last text part, and that
        # part's document: when the next navigation target arrives, some may
        # open the next chapter instead (opening_page_side). Their anchors are
        # in chapter_images, where the rest stay: a page trailing a chapter's
        # text is usually an illustration of its last scene.
        trailing_pages: list[EpubImagePage] = []
        last_text_href = ""
        chapter_word_count = 0
        current_target: EpubNavigationTarget | None = None
        fallback_title = ""
        fallback_href = ""
        used_navigation = False

        def flush_text_chapter() -> None:
            nonlocal text_parts, styled_parts, current_target, fallback_title, fallback_href, used_navigation
            nonlocal chapter_images, opening_pages, chapter_word_count, separators
            if not text_parts:
                return
            title = current_target.title if current_target is not None else fallback_title
            href = current_target.href if current_target is not None else fallback_href
            styled = None
            if any(part is not None for part in styled_parts):
                styled = StyledText.join(
                    [
                        part if part is not None else StyledText.plain(text)
                        for text, part in zip(text_parts, styled_parts)
                    ],
                    separators,
                )
            text = text_parts[0] + "".join(
                separator + part for separator, part in zip(separators, text_parts[1:], strict=True)
            )
            text_chapters.append(EpubTextChapter(
                title=title, href=href, text=text, styled=styled,
                images=chapter_images,
                opening_pages=opening_pages,
            ))
            used_navigation = used_navigation or current_target is not None
            text_parts = []
            styled_parts = []
            separators = []
            chapter_images = []
            opening_pages = []
            chapter_word_count = 0
            current_target = None
            fallback_title = ""
            fallback_href = ""

        for document_index, (source_chapter, result) in enumerate(extracted_chapters):
            if result.slices:
                slices = result.slices
            else:
                document_targets = [
                    target
                    for target in source_chapter.navigation_targets
                    if not target.fragment
                ]
                document_target = max(document_targets, key=lambda target: target.order, default=None)
                slices = [EpubTextSlice(result.text, document_target, result.styled, list(result.images))]
            is_first_text_of_document = True
            for text_slice in slices:
                if text_slice.navigation_target is not None:
                    if text_parts:
                        # Trailing pages open the next chapter, or stay among
                        # this one's text images
                        moved_pages = EpubExtractor.take_opening_pages(
                            trailing_pages,
                            last_text_href,
                            source_chapter.href,
                            target_is_title_page=not text_slice.text.strip(),
                            target_is_back_matter=EpubExtractor.is_back_matter_from(extracted_chapters, document_index),
                        )
                        moved_anchor_ids = {id(anchor) for page in moved_pages for anchor in page.anchors}
                        if moved_anchor_ids:
                            chapter_images = [anchor for anchor in chapter_images if id(anchor) not in moved_anchor_ids]
                        flush_text_chapter()
                        trailing_pages = []
                        section_pages = EpubExtractor.merge_image_pages(moved_pages)
                    else:
                        # The previous section had no text
                        opening_pages = EpubExtractor.merge_image_pages(opening_pages + section_pages)
                        section_pages = []
                        if current_target is not None:
                            # A text-less navigation section is logged but not
                            # reported: no text is lost and its images (if any)
                            # ride along with the carry-over instead of being
                            # dropped (see docs-dev/epub-images.md).
                            warning = EpubExtractor.format_warning(
                                "Omitted:",
                                f"{current_target.title} (empty section before {text_slice.navigation_target.href})",
                            )
                            warnings.append(warning)
                    current_target = text_slice.navigation_target

                slice_anchors = [
                    EpubImageAnchor(
                        image.path,
                        chapter_word_count + min(image.word_offset, count_words(text_slice.text)),
                        source_chapter.href,
                    )
                    for image in text_slice.images
                ]
                if not text_slice.text.strip() and not text_parts:
                    # Before any text of the chapter: the current section's
                    # page, or one belonging to no section
                    if slice_anchors:
                        EpubExtractor.append_image_page(
                            section_pages if current_target is not None else opening_pages,
                            EpubImagePage(source_chapter.href, slice_anchors),
                        )
                else:
                    if not text_parts and section_pages:
                        # The section's first text: its pages precede it
                        chapter_images.extend(
                            EpubImageAnchor(anchor.path, 0, anchor.source_href)
                            for page in section_pages
                            for anchor in page.anchors
                        )
                        section_pages = []
                    chapter_images.extend(slice_anchors)
                if not text_slice.text.strip():
                    if text_parts and slice_anchors and text_slice.navigation_target is None:
                        trailing_pages.append(EpubImagePage(
                            source_chapter.href,
                            slice_anchors,
                            EpubExtractor.is_front_matter_document(source_chapter.html),
                        ))
                    for image in text_slice.images:
                        gap_images.append(image.path)
                        is_display_image = source_chapter.is_display_image
                        gap_all_displayed = (
                            gap_all_displayed and is_display_image is not None and is_display_image(image.path)
                        )
                else:
                    if current_target is None and not text_parts:
                        fallback_title = source_chapter.title
                        fallback_href = source_chapter.href
                    if text_parts:
                        separators.append(EpubExtractor.document_boundary_separator(
                            is_illustration_gap=bool(gap_images) and gap_all_displayed and not gap_has_blank_document,
                            opens_with_scene_break=is_first_text_of_document and result.opens_with_scene_break,
                        ))
                    gap_images = []
                    gap_all_displayed = True
                    gap_has_blank_document = False
                    trailing_pages = []
                    last_text_href = source_chapter.href
                    is_first_text_of_document = False
                    text_parts.append(text_slice.text)
                    chapter_word_count += count_words(text_slice.text)
                    styled = text_slice.styled
                    styled_parts.append(styled if styled is not None and styled.has_styles else None)

            if not result.text.strip() and not result.images:
                gap_has_blank_document = True

            if (
                not result.text.strip()
                and current_target is not None
                and current_target.path == EpubExtractor.normalize_toc_href(source_chapter.href)
                and EpubSectionSkipDetector.is_likely_empty_non_reading_section(
                    source_chapter.href,
                    current_target.title,
                )
            ):
                current_target = None
                # Its pages belong to no section with text
                opening_pages = EpubExtractor.merge_image_pages(opening_pages + section_pages)
                section_pages = []

        if text_parts:
            # Pages after the book's last text stay among its images
            flush_text_chapter()
        elif current_target is not None:
            # Log-only, like the "empty section before" warning above: a
            # text-less last section loses no text and keeps its images.
            warning = EpubExtractor.format_warning(
                "Omitted:",
                f"{current_target.title} (empty section)",
            )
            warnings.append(warning)
        leftover_pages = opening_pages + section_pages
        if leftover_pages and text_chapters:
            # Pages with no text after them: a text-less last TOC section (eg a
            # bonus illustration gallery)
            text_chapters[-1].closing_pages = EpubExtractor.merge_image_pages(
                text_chapters[-1].closing_pages + leftover_pages
            )

        return text_chapters, used_navigation

    @staticmethod
    def take_opening_pages(
            trailing_pages: list[EpubImagePage],
            previous_text_href: str,
            target_href: str,
            target_is_title_page: bool,
            target_is_back_matter: bool = False,
    ) -> list[EpubImagePage]:
        """
        The trailing image pages of a chapter that open the next chapter instead:
        the longest run of them, ending at the next chapter's navigation target,
        for which `opening_page_side` is "next". A run keeps reading order, so
        a page can't open the next chapter while a later one closes this one.
        """
        start = len(trailing_pages)
        while start > 0 and EpubExtractor.opening_page_side(
                trailing_pages[start - 1].href,
                previous_text_href,
                target_href,
                target_is_title_page,
                target_is_back_matter,
                trailing_pages[start - 1].is_front_matter,
        ) == "next":
            start -= 1
        return trailing_pages[start:]

    @staticmethod
    def opening_page_side(
            page_href: str,
            previous_text_href: str,
            target_href: str,
            target_is_title_page: bool,
            target_is_back_matter: bool = False,
            page_is_front_matter: bool = False,
    ) -> str:
        """
        Whether a text-less image page between a chapter's last text and the
        next chapter's navigation target belongs to the end of that chapter
        ("previous") or the opening of the next ("next"). Best effort:

        1. The publisher's file names, when they group the page with exactly one
           side (`file_name_stem`: `chapter008` with `chapter008a`, but
           `chapter001_d` with `chapter001_c`).
        2. Otherwise, unless the next section is back matter
           (`is_back_matter_from`), the page opens it when:
           - the page is typed as front matter (`is_front_matter_document`),
             which precedes what it introduces (eg a volume title card after a
             cold-open prologue), or
           - it leads into a text-less title page (the target document has no
             text): the left half of the chapter's opening spread.
           Pages before back matter (an afterword, a character gallery) as often
           close the story ("to be continued", a closing character card), and
           are sometimes typed as front matter by a copied template.
        3. Otherwise, the end of the previous chapter, where reading order puts it.

        See docs-dev/epub-images.md
        """
        stem = EpubExtractor.file_name_stem(page_href)
        if stem is not None:
            matches_previous = stem == EpubExtractor.file_name_stem(previous_text_href)
            matches_next = stem == EpubExtractor.file_name_stem(target_href)
            if matches_next and not matches_previous:
                return "next"
            if matches_previous and not matches_next:
                return "previous"
        if not target_is_back_matter and (page_is_front_matter or target_is_title_page):
            return "next"
        return "previous"

    @staticmethod
    def is_back_matter_from(
            extracted_chapters: list[tuple[EpubSourceChapter, EpubTextExtractionResult]],
            start: int,
    ) -> bool:
        """
        Whether the first document with text, from `start` on, is back matter.
        The text decides rather than a title page: publishers' title pages can
        carry a copied wrong `epub:type` (Eminence in Shadow vol. 2 marks its
        chapter title pages as back matter), while the text they introduce is
        typed correctly.
        """
        for source_chapter, result in extracted_chapters[start:]:
            if result.text.strip():
                return EpubExtractor.is_back_matter_document(source_chapter.html)
        return False

    @staticmethod
    def is_back_matter_document(html: str) -> bool:
        """Whether a document's body or a section in it is EPUB 3 `epub:type` back matter."""
        return re.search(r"<(?:body|section)\b[^>]*\bepub:type=\"[^\"]*\bbackmatter\b", html) is not None

    @staticmethod
    def is_front_matter_document(html: str) -> bool:
        """Whether a document's body or a section in it is EPUB 3 `epub:type` front matter."""
        return re.search(r"<(?:body|section)\b[^>]*\bepub:type=\"[^\"]*\bfrontmatter\b", html) is not None

    @staticmethod
    def file_name_stem(href: str) -> str | None:
        """
        The leading letters-and-number of a document's file name, lowercased
        (`Text/chapter008a.xhtml` → `chapter008`, `chapter001_c1.xhtml` →
        `chapter001`), or None when the name doesn't start that way (eg
        `index_split_003.html`).
        """
        name = posixpath.splitext(posixpath.basename(href))[0].lower()
        match = re.match(r"[a-z]+\d+", name)
        return match.group(0) if match else None

    @staticmethod
    def document_boundary_separator(is_illustration_gap: bool, opens_with_scene_break: bool) -> str:
        """
        The separator between two text parts of one assembled section (usually
        consecutive spine documents).

        A boundary is section-like (three line breaks, a space break) by default:
        a file split inside a section often marks a scene change. When only
        illustration pages (text-less documents whose images are all displayed)
        lie between the parts, the split is an artifact of the illustration's
        own page, and the boundary is an ordinary paragraph break, unless the
        next document opens with a CSS-only scene-break paragraph.
        See docs-dev/epub-images.md
        """
        if is_illustration_gap and not opens_with_scene_break:
            return "\n\n"
        return "\n\n\n"

    @staticmethod
    def filter_repeated_inline_whitespace_repair_warnings(
            warnings: list[str],
            significant_warnings: list[str],
            did_report_warning: bool,
    ) -> tuple[list[str], list[str], bool]:
        filtered_warnings: list[str] = []
        filtered_significant_warnings: list[str] = []

        for warning in warnings:
            if EpubExtractor.is_inline_whitespace_repair_warning(warning):
                if did_report_warning:
                    continue
                did_report_warning = True
            filtered_warnings.append(warning)

        for warning in significant_warnings:
            if EpubExtractor.is_inline_whitespace_repair_warning(warning) and warning not in filtered_warnings:
                if did_report_warning:
                    continue
                did_report_warning = True
            filtered_significant_warnings.append(warning)

        return filtered_warnings, filtered_significant_warnings, did_report_warning

    @staticmethod
    def is_inline_whitespace_repair_warning(warning: str) -> bool:
        return warning.startswith(BeautifulSoupEpubChapterTextExtractor.INLINE_WHITESPACE_REPAIR_WARNING_PREFIX)

    @staticmethod
    def mark_last_phrase_as_section(phrase_groups: list[PhraseGroup]) -> None:
        if not phrase_groups:
            return
        last_group = phrase_groups[-1]
        if not last_group.phrases:
            return
        last_phrase = last_group.phrases[-1]
        last_phrase.reason = Reason.SECTION_BREAK

    @staticmethod
    def _epub_local_name(tag: object) -> str:
        """An XML tag without its namespace."""
        return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""

    @staticmethod
    def _write_epub_without_dangling_manifest_items(
            epub_path: str,
    ) -> tuple[str | None, list[str]]:
        """
        A temp copy of `epub_path` with manifest `<item>` entries dropped
        when the file they name is not in the archive, and the dropped hrefs.

        EbookLib reads every manifest item's bytes unconditionally, so one
        dangling entry (eg the `../js/kobo.js` left by a Kobo/Calibre pass
        over a Kodansha EPUB) raises `KeyError` and aborts the whole import,
        even though the reading content is intact. Dropping only such
        entries — never a spine document that is present — keeps that
        content readable; a dropped spine entry degrades to the existing
        "spine item not found" warning instead.

        Returns `(None, [])` when nothing is dangling or the package
        cannot be inspected, so the caller falls back to reading the
        original file and its existing error handling. The caller owns
        deleting the temp path.
        """
        try:
            with zipfile.ZipFile(epub_path) as archive:
                member_names = set(archive.namelist())
                container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
                opf_path = next(
                    (
                        element.get("full-path") or ""
                        for element in container.iter()
                        if EpubExtractor._epub_local_name(element.tag) == "rootfile"
                        and element.get("full-path")
                    ),
                    "",
                )
                if not opf_path:
                    return None, []
                opf_path = posixpath.normpath(opf_path)
                opf_bytes = archive.read(opf_path)
                opf_root = ElementTree.fromstring(opf_bytes)
                opf_dir = posixpath.dirname(opf_path)
                manifest = next(
                    (
                        element
                        for element in opf_root
                        if EpubExtractor._epub_local_name(element.tag) == "manifest"
                    ),
                    None,
                )
                if manifest is None:
                    return None, []
                dropped_hrefs: list[str] = []
                for item in list(manifest):
                    if EpubExtractor._epub_local_name(item.tag) != "item":
                        continue
                    href = item.get("href") or ""
                    target = unquote(urlsplit(href).path)
                    if not target or urlsplit(href).scheme:
                        continue
                    if posixpath.normpath(posixpath.join(opf_dir, target)) in member_names:
                        continue
                    dropped_hrefs.append(href)
                    manifest.remove(item)
                if not dropped_hrefs:
                    return None, []
                # Keep the prefixes the source used (dc, epub, ...) instead
                # of ElementTree's generated ns0: names.
                for match in re.finditer(
                        rb'xmlns(?::([A-Za-z_][\w.-]*))?\s*=\s*"([^"]+)"', opf_bytes
                ):
                    ElementTree.register_namespace(
                        match.group(1).decode("ascii") if match.group(1) else "",
                        match.group(2).decode("utf-8"),
                    )
                sanitized_opf = ElementTree.tostring(opf_root, encoding="UTF-8", xml_declaration=True)
                with tempfile.NamedTemporaryFile(
                        suffix=".epub", prefix="epub-sanitized-", delete=False
                ) as temp_file:
                    temp_path = temp_file.name
                with zipfile.ZipFile(temp_path, "w", zipfile.ZIP_DEFLATED) as sanitized:
                    for info in archive.infolist():
                        data = sanitized_opf if info.filename == opf_path else archive.read(info.filename)
                        sanitized.writestr(info, data)
            return temp_path, dropped_hrefs
        except Exception:
            # Uninspectable package: leave the original file to EbookLib,
            # whose failure the caller already reports as a warning.
            return None, []

    @staticmethod
    def load_source_chapters(epub_path: str) -> tuple[list[EpubSourceChapter], str, list[str], list[str]]:
        if not os.path.exists(epub_path):
            return [], "", [], [f"EPUB file does not exist: {epub_path}"]
        if os.path.splitext(epub_path)[1].lower() != ".epub":
            return [], "", [], [f"File does not have .epub suffix: {epub_path}"]

        try:
            epub = importlib.import_module("ebooklib.epub")
        except Exception as e:
            raise ImportError("Missing dependency EbookLib. Reinstall requirements for EPUB import support.") from e

        sanitized_path, dropped_hrefs = EpubExtractor._write_epub_without_dangling_manifest_items(epub_path)
        try:
            book = epub.read_epub(sanitized_path or epub_path, options={"ignore_ncx": True})
        except Exception as e:
            message = f"Error reading EPUB: {e}"
            L.e(message)
            return [], "", [], [message]
        finally:
            if sanitized_path:
                try:
                    os.unlink(sanitized_path)
                except OSError:
                    pass

        book_title = EpubExtractor.extract_book_title(book)
        navigation_targets = EpubExtractor.extract_navigation_targets(book)
        navigation_targets_by_path: dict[str, list[EpubNavigationTarget]] = {}
        for navigation_target in navigation_targets:
            navigation_targets_by_path.setdefault(navigation_target.path, []).append(navigation_target)
        warnings: list[str] = [
            f"Skipped missing EPUB manifest item: {href}" for href in dropped_hrefs
        ]
        significant_warnings: list[str] = []
        source_chapter_candidates: list[EpubSourceChapter] = []
        source_chapters: list[EpubSourceChapter] = []
        stylesheets = EpubExtractor.load_stylesheets(book)
        # Scan-window position that only counts text-bearing documents, so image-only cover and
        # insert pages do not consume front/back matter scan budget.
        reading_spine_position = 0

        for spine_item in book.spine:
            item_id = spine_item[0] if isinstance(spine_item, tuple) else spine_item
            item = book.get_item_with_id(item_id)
            if item is None:
                warning = EpubExtractor.format_warning("EPUB spine item not found:", str(item_id))
                warnings.append(warning)
                significant_warnings.append(warning)
                continue

            href = getattr(item, "file_name", "") or str(item_id)
            media_type = getattr(item, "media_type", "")
            html = EpubExtractor.decode_item_content(item)
            if not html:
                warning = EpubExtractor.format_warning("EPUB spine item has no decodable content:", str(item_id))
                warnings.append(warning)
                continue

            item_navigation_targets = navigation_targets_by_path.get(EpubExtractor.normalize_toc_href(href), [])
            title = (
                item_navigation_targets[0].title
                if item_navigation_targets
                else EpubExtractor.extract_title(html, href)
            )
            if EpubSectionSkipDetector.is_navigation_document(str(item_id), href, item):
                toc_skip_decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
                    readable_spine_index=reading_spine_position,
                    readable_spine_count=max(1, reading_spine_position + 1),
                    href=href,
                    title=title,
                    html=html,
                )
                if toc_skip_decision.should_skip:
                    EpubExtractor.append_skipped_section_warning(
                        warnings,
                        significant_warnings,
                        EpubSourceChapter(
                            title=title,
                            href=href,
                            media_type=media_type,
                            html=html,
                        ),
                        toc_skip_decision.reason,
                    )
                else:
                    warning = EpubExtractor.format_warning("Skipped EPUB navigation document:", href)
                    warnings.append(warning)
                continue

            source_chapter_candidates.append(EpubSourceChapter(
                title=title,
                href=href,
                media_type=media_type,
                html=html,
                navigation_targets=list(item_navigation_targets),
                css=EpubExtractor.get_document_css(item, href, html, stylesheets),
            ))
            if EpubSectionSkipDetector.is_text_bearing_spine_document(html):
                reading_spine_position += 1

        candidate_paths = {
            EpubExtractor.normalize_toc_href(source_chapter.href)
            for source_chapter in source_chapter_candidates
        }
        for navigation_target in navigation_targets:
            if navigation_target.path in candidate_paths:
                continue
            warning = EpubExtractor.format_warning(
                "EPUB navigation target does not map to a spine document:",
                navigation_target.href,
            )
            warnings.append(warning)
            significant_warnings.append(warning)

        EpubExtractor.remove_backward_document_navigation_targets(
            source_chapter_candidates,
            warnings,
            significant_warnings,
        )
        # Scan-window positions that image-only documents do not consume, so front/back matter is
        # still recognized when many illustration pages precede or follow it.
        text_bearing_flags = [
            EpubSectionSkipDetector.is_text_bearing_spine_document(source_chapter.html)
            for source_chapter in source_chapter_candidates
        ]
        reading_spine_count = sum(text_bearing_flags)
        reading_spine_position = 0
        for source_chapter, is_text_bearing in zip(source_chapter_candidates, text_bearing_flags):
            publication_metadata_skip_decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
                reading_spine_position,
                reading_spine_count,
                source_chapter.href,
                source_chapter.title,
                source_chapter.html,
            )
            if publication_metadata_skip_decision.should_skip:
                EpubExtractor.record_section_skip(
                    source_chapters,
                    source_chapter,
                    publication_metadata_skip_decision,
                    warnings,
                    significant_warnings,
                )
                continue

            toc_skip_decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
                reading_spine_position,
                reading_spine_count,
                source_chapter.href,
                source_chapter.title,
                source_chapter.html,
            )
            if toc_skip_decision.should_skip:
                EpubExtractor.record_section_skip(
                    source_chapters,
                    source_chapter,
                    toc_skip_decision,
                    warnings,
                    significant_warnings,
                )
                continue

            promotional_skip_decision = EpubSectionSkipDetector.detect_promotional_section_skip(
                reading_spine_position,
                reading_spine_count,
                source_chapter.html,
            )
            if promotional_skip_decision.should_skip:
                EpubExtractor.record_section_skip(
                    source_chapters,
                    source_chapter,
                    promotional_skip_decision,
                    warnings,
                    significant_warnings,
                )
                continue

            praise_skip_decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
                reading_spine_position,
                reading_spine_count,
                source_chapter.html,
            )
            if praise_skip_decision.should_skip:
                EpubExtractor.record_section_skip(
                    source_chapters,
                    source_chapter,
                    praise_skip_decision,
                    warnings,
                    significant_warnings,
                )
                continue

            source_chapters.append(source_chapter)
            if is_text_bearing:
                reading_spine_position += 1

        if not source_chapters:
            warning = "No readable EPUB spine documents found."
            significant_warnings.append(warning)

        return source_chapters, book_title, warnings, significant_warnings

    @staticmethod
    def load_stylesheets(book: Any) -> EpubStylesheets:
        """The book's CSS resources by package path, for display formatting."""
        css_by_path: dict[str, str] = {}
        try:
            items = list(getattr(book, "items", []) or [])
        except Exception:
            items = []
        for item in items:
            if getattr(item, "media_type", "") != "text/css":
                continue
            path = EpubExtractor.normalize_toc_href(getattr(item, "file_name", "") or "")
            content = getattr(item, "content", None)
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            if path and isinstance(content, str):
                css_by_path[path] = content
        return EpubStylesheets(css_by_path)

    @staticmethod
    def get_document_css(item: Any, href: str, html: str, stylesheets: EpubStylesheets) -> EpubCssResolver | None:
        """
        Stylesheet resolver for a spine document. Stylesheet links are read from the
        item's original bytes, because EbookLib's `get_content()` rebuilds `<head>`
        without them. Any failure only means no stylesheet formatting.
        """
        raw = getattr(item, "content", None)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        if not isinstance(raw, str):
            raw = html
        try:
            refs = epub_css.extract_stylesheet_refs(raw, EpubExtractor.normalize_toc_href(href))
            return stylesheets.resolver_for(refs)
        except Exception as e:
            L.w(f"Could not read stylesheets of {href}: {e}")
            return None

    @staticmethod
    def get_navigation_resource_base_path(book: Any) -> str:
        try:
            items = getattr(book, "items", [])
        except Exception:
            return ""

        for item in items:
            properties = getattr(item, "properties", [])
            if "nav" in properties or type(item).__name__ == "EpubNav":
                # EbookLib has already resolved EPUB 3 nav links relative to this resource.
                return ""

        for item in items:
            if getattr(item, "media_type", "") != "application/x-dtbncx+xml":
                continue
            file_name = EpubExtractor.normalize_toc_href(getattr(item, "file_name", ""))
            if file_name:
                directory = posixpath.dirname(file_name)
                return "" if directory == "." else directory
        return ""

    @staticmethod
    def extract_navigation_document_targets(book: Any) -> list[EpubNavigationTarget]:
        # EbookLib reads only a label element's direct .text, losing inline markup such as
        # <a><strong>Part One</strong></a>. Read EPUB 3 labels from the document instead.
        for item in getattr(book, "items", []):
            properties = getattr(item, "properties", []) or []
            if "nav" not in properties and type(item).__name__ != "EpubNav":
                continue
            # EbookLib's get_content() pretty-prints XHTML, adding whitespace between adjacent spans.
            # Read the original navigation bytes when available so labels retain source adjacency.
            raw_content = getattr(item, "content", None)
            if isinstance(raw_content, bytes):
                html = raw_content.decode("utf-8", errors="replace")
            elif isinstance(raw_content, str):
                html = raw_content
            else:
                html = EpubExtractor.decode_item_content(item)
            if not html:
                continue
            BeautifulSoup = BeautifulSoupEpubChapterTextExtractor.import_beautiful_soup()
            soup = BeautifulSoup(html, "html.parser")
            navigation_base_path = posixpath.dirname(getattr(item, "file_name", "") or "")
            for nav in soup.find_all("nav"):
                if "toc" not in str(nav.get("epub:type", "")).split():
                    continue
                nav_list = nav.find("ol")
                if nav_list is None:
                    continue
                navigation_targets: list[EpubNavigationTarget] = []
                for link in nav_list.find_all("a", href=True):
                    # Inline markup is not a word boundary; preserve adjacency and source whitespace.
                    title = BeautifulSoupEpubChapterTextExtractor.normalize_inline_text(link.get_text())
                    depth = 0
                    parent_list = link.find_parent("ol")
                    while parent_list is not None and parent_list is not nav_list:
                        depth += 1
                        parent_list = parent_list.find_parent("ol")
                    target = EpubExtractor.make_navigation_target(
                        link.get("href", ""),
                        title,
                        len(navigation_targets),
                        navigation_base_path,
                        depth,
                    )
                    if target is not None:
                        navigation_targets.append(target)
                if navigation_targets:
                    return navigation_targets
        return []

    @staticmethod
    def extract_navigation_targets(book: Any) -> list[EpubNavigationTarget]:
        document_targets = EpubExtractor.extract_navigation_document_targets(book)
        if document_targets:
            return document_targets

        try:
            toc = getattr(book, "toc", [])
        except Exception:
            return []

        navigation_targets: list[EpubNavigationTarget] = []
        navigation_base_path = EpubExtractor.get_navigation_resource_base_path(book)
        EpubExtractor.collect_navigation_targets(
            toc,
            navigation_targets,
            navigation_base_path,
        )
        return navigation_targets

    @staticmethod
    def collect_navigation_targets(
            toc_items: Any,
            navigation_targets: list[EpubNavigationTarget],
            navigation_base_path: str = "",
            depth: int = 0,
    ) -> None:
        if toc_items is None:
            return

        if isinstance(toc_items, tuple):
            for tuple_index, toc_item in enumerate(toc_items):
                EpubExtractor.collect_navigation_targets(
                    toc_item,
                    navigation_targets,
                    navigation_base_path,
                    depth + (1 if tuple_index > 0 else 0),
                )
            return

        if isinstance(toc_items, list):
            for toc_item in toc_items:
                EpubExtractor.collect_navigation_targets(
                    toc_item,
                    navigation_targets,
                    navigation_base_path,
                    depth,
                )
            return

        href = getattr(toc_items, "href", "")
        raw_title = getattr(toc_items, "title", "")
        title = BeautifulSoupEpubChapterTextExtractor.normalize_inline_text(raw_title) if isinstance(raw_title, str) else ""
        navigation_target = EpubExtractor.make_navigation_target(
            href,
            title,
            len(navigation_targets),
            navigation_base_path,
            depth,
        )
        if navigation_target is not None:
            navigation_targets.append(navigation_target)

        subitems = getattr(toc_items, "subitems", None)
        if subitems:
            EpubExtractor.collect_navigation_targets(
                subitems,
                navigation_targets,
                navigation_base_path,
                depth + 1,
            )

    @staticmethod
    def make_navigation_target(
            href: str,
            title: str,
            order: int,
            navigation_base_path: str = "",
            depth: int = 0,
    ) -> EpubNavigationTarget | None:
        if not isinstance(href, str) or not title:
            return None
        parts = urlsplit(href)
        if parts.scheme or parts.netloc:
            return None
        path_href = parts.path
        if navigation_base_path and not path_href.startswith("/"):
            path_href = posixpath.join(navigation_base_path, path_href)
        path = EpubExtractor.normalize_toc_href(path_href)
        if not path:
            return None
        fragment = unquote(parts.fragment).strip()
        canonical_href = path + (f"#{fragment}" if fragment else "")
        return EpubNavigationTarget(
            title=title,
            path=path,
            fragment=fragment,
            href=canonical_href,
            order=order,
            depth=depth,
        )

    @staticmethod
    def extract_toc_title_by_href(book: Any) -> dict[str, str]:
        title_by_href: dict[str, str] = {}
        for target in EpubExtractor.extract_navigation_targets(book):
            title_by_href.setdefault(target.path, target.title)
        return title_by_href

    @staticmethod
    def collect_toc_titles(toc_items: Any, title_by_href: dict[str, str]) -> None:
        navigation_targets: list[EpubNavigationTarget] = []
        EpubExtractor.collect_navigation_targets(toc_items, navigation_targets)
        for target in navigation_targets:
            title_by_href.setdefault(target.path, target.title)

    @staticmethod
    def normalize_toc_href(href: str) -> str:
        if not isinstance(href, str):
            return ""
        parts = urlsplit(href)
        if parts.scheme or parts.netloc:
            return ""
        path = unquote(parts.path).replace("\\", "/").strip()
        if not path:
            return ""
        path = posixpath.normpath(path)
        while path.startswith("./"):
            path = path[2:]
        return path.lstrip("/")

    @staticmethod
    def remove_backward_document_navigation_targets(
            source_chapters: list[EpubSourceChapter],
            warnings: list[str],
            significant_warnings: list[str],
    ) -> None:
        spine_index_by_path = {
            EpubExtractor.normalize_toc_href(source_chapter.href): index
            for index, source_chapter in enumerate(source_chapters)
        }
        all_targets = sorted(
            (
                target
                for source_chapter in source_chapters
                for target in source_chapter.navigation_targets
            ),
            key=lambda target: target.order,
        )
        rejected_orders: set[int] = set()
        last_spine_index = -1
        for target in all_targets:
            spine_index = spine_index_by_path.get(target.path)
            if spine_index is None:
                continue
            if spine_index < last_spine_index:
                warning = EpubExtractor.format_warning("EPUB navigation target is out of spine order:", target.href)
                warnings.append(warning)
                significant_warnings.append(warning)
                rejected_orders.add(target.order)
                continue
            last_spine_index = spine_index

        if not rejected_orders:
            return
        for source_chapter in source_chapters:
            source_chapter.navigation_targets = [
                target
                for target in source_chapter.navigation_targets
                if target.order not in rejected_orders
            ]

    @staticmethod
    def extract_book_title(book: Any) -> str:
        try:
            metadata_values = book.get_metadata("DC", "title")
        except Exception:
            return ""

        for metadata_value in metadata_values:
            value = metadata_value[0] if isinstance(metadata_value, tuple) and metadata_value else metadata_value
            if not isinstance(value, str):
                continue
            title = BeautifulSoupEpubChapterTextExtractor.normalize_inline_text(value)
            if title:
                return title
        return ""

    @staticmethod
    def append_skipped_section_warning(
            warnings: list[str],
            significant_warnings: list[str],
            source_chapter: EpubSourceChapter,
            reason: str,
    ) -> None:
        warning = EpubExtractor.format_skipped_section_warning(source_chapter, reason)
        warnings.append(warning)
        significant_warnings.append(warning)

    @staticmethod
    def record_section_skip(
            source_chapters: list[EpubSourceChapter],
            source_chapter: EpubSourceChapter,
            decision: EpubSectionSkipDecision,
            warnings: list[str],
            significant_warnings: list[str],
    ) -> None:
        """
        Records a skipped section. An image-only skipped section (a
        color insert or title-page scan whose whole document is one image) is
        appended back with `suppress_text` set: its text stays out of the book,
        but its images survive through the dropped-section carry-over instead
        of being lost with the section. Since nothing is taken away — there is
        no text and its images are kept — it is only logged, not reported.
        Text-bearing skipped sections (copyright boilerplate, TOC, promo,
        praise) are dropped as before, so their logos and thumbnails do not
        resurface at a chapter's edge; they are both logged and reported.
        See docs-dev/epub-images.md.
        """
        warning = EpubExtractor.format_skipped_section_warning(source_chapter, decision.reason)
        warnings.append(warning)
        if EpubSectionSkipDetector.is_text_bearing_spine_document(source_chapter.html):
            significant_warnings.append(warning)
            return
        source_chapter.suppress_text = True
        source_chapter.navigation_targets = []
        source_chapters.append(source_chapter)

    @staticmethod
    def format_skipped_section_warning(source_chapter: EpubSourceChapter, reason: str) -> str:
        # Uniform report line: Skipped: <href> (<category>): "<preview>"
        # Image-only skipped sections have no preview.
        detail = f"{source_chapter.href} ({reason})"
        preview = EpubExtractor.ellipsize_text(
            EpubSectionSkipDetector.html_to_text_preview(source_chapter.html),
            40,
        )
        if preview:
            detail += f': "{preview}"'
        return EpubExtractor.format_warning("Skipped:", detail)

    @staticmethod
    def format_warning(label: str, detail: str) -> str:
        """Warning text with the variable detail dimmed; label stays in the default color."""
        return f"{label} {COL_DIM}{detail}{COL_DEFAULT}"

    @staticmethod
    def ellipsize_text(text: str, max_chars: int) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) <= max_chars:
            return text
        if max_chars <= 1:
            return "…"[:max_chars]
        return text[:max_chars - 1] + "…"

    @staticmethod
    def decode_item_content(item: Any) -> str:
        try:
            content = item.get_content()
        except Exception as e:
            EpubExtractor.log_warnings([EpubExtractor.format_warning("Unable to read EPUB item content:", str(e))])
            return ""
        if isinstance(content, bytes):
            return content.decode("utf-8", errors="replace")
        if isinstance(content, str):
            return content
        return ""

    @staticmethod
    def extract_title(html: str, fallback_href: str) -> str:
        BeautifulSoup = BeautifulSoupEpubChapterTextExtractor.import_beautiful_soup()
        soup = BeautifulSoup(html, "html.parser")
        for selector in ["h1", "h2", "title"]:
            tag = soup.find(selector)
            if tag:
                text = BeautifulSoupEpubChapterTextExtractor.normalize_inline_text(tag.get_text(" "))
                if text:
                    return text
        stem = os.path.splitext(os.path.basename(fallback_href))[0]
        return stem or fallback_href

    @staticmethod
    def copy_epub_to_project(epub_path: str, project_dir: str) -> str:
        dest_path = os.path.join(project_dir, PROJECT_TEXT_EPUB_FILE_NAME)
        if EpubExtractor.paths_reference_same_file(epub_path, dest_path):
            # Re-importing the saved project EPUB copy; it is already in place
            return ""
        try:
            shutil.copy(epub_path, dest_path)
            return ""
        except Exception as e:
            message = f"Error saving EPUB copy: {e}"
            L.e(message)
            return message

    @staticmethod
    def paths_reference_same_file(path_a: str, path_b: str) -> bool:
        if os.path.abspath(path_a) == os.path.abspath(path_b):
            return True
        try:
            return os.path.samefile(path_a, path_b)
        except OSError:
            return False

    @staticmethod
    def log_warnings(warnings: list[str]) -> None:
        for warning in warnings:
            try:
                L.w(strip_ansi_codes(warning))
            except Exception:
                pass