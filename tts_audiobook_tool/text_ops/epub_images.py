"""
Display images from EPUB body content (cover, color inserts, illustrations),
attached to phrase groups as `PhraseGroup.images_before` / `images_after`.

Images are display-only: like display formatting, they never affect TTS text,
phrase-group indices or audio identity. The extractor records each image as an
`EpubImageAnchor` (a word offset into its section's text); this module maps
those offsets onto the section's phrase groups after segmentation, filters out
decorative images, and assigns project image file names.
See docs-dev/epub-images.md
"""

from __future__ import annotations

import importlib
import io
import os
import posixpath
import re
import zipfile
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.constants import PROJECT_IMAGES_SUBDIR
from tts_audiobook_tool.l import L
from tts_audiobook_tool.text_ops.epub_extractor import (
    BeautifulSoupEpubChapterTextExtractor,
    EpubImageAnchor,
    EpubImagePage,
    EpubSourceChapter,
    EpubTextChapter,
    count_words,
)

# An image whose smaller native dimension is below this is treated as
# decorative (scene-break ornaments, dividers, title flourishes)
DECORATIVE_MAX_MIN_DIMENSION = 200
# An image resource referenced at least this many times is treated as
# decorative (eg a scene-break ornament reused throughout the book)
DECORATIVE_MIN_REFERENCE_COUNT = 3
# A small image is still content (eg a diagram, or a figure of mirrored text)
# when it sits mid-text: at least SMALL_CONTENT_MIN_WORDS words of its document
# on each side. Ornaments, chapter-heading art, logos and icons sit at the edges
# of a document instead. Images smaller than SMALL_CONTENT_MIN_DIMENSION
# (scene-break rules, word glyphs, icons) never qualify.
SMALL_CONTENT_MIN_DIMENSION = 100
SMALL_CONTENT_MIN_WORDS = 50
# Alt text naming a heading ("part seven"): heading art, which can sit mid-text
# when a book's parts share one document
_HEADING_ALT_RE = re.compile(r"^\s*(part|chapter|book|act|prologue|epilogue|interlude)\b", re.IGNORECASE)

# Raster formats that browsers display and Pillow can measure
SUPPORTED_MEDIA_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
}
_PILLOW_FORMAT_MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "PNG": "image/png",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}


@dataclass(frozen=True)
class ImageInfo:
    media_type: str
    width: int
    height: int


# EXIF orientations that rotate the image by 90° (or 270°), swapping its
# displayed width and height
_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_TRANSPOSING_ORIENTATIONS = {5, 6, 7, 8}


def read_image_info(data: bytes) -> ImageInfo | None:
    """
    Media type and native pixel dimensions of image bytes, or None when
    unsupported. Dimensions are as displayed: browsers apply an EXIF
    orientation, so one that rotates by 90° swaps width and height.
    """
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as image:
            media_type = _PILLOW_FORMAT_MEDIA_TYPES.get(image.format or "")
            width, height = image.size
            try:
                orientation = image.getexif().get(_EXIF_ORIENTATION_TAG)
            except Exception:
                # Malformed EXIF doesn't make the image unreadable
                orientation = None
            if orientation in _EXIF_TRANSPOSING_ORIENTATIONS:
                width, height = height, width
    except Exception:
        return None
    if media_type is None or width <= 0 or height <= 0:
        return None
    return ImageInfo(media_type, width, height)


def read_image_file_info(path: str) -> ImageInfo | None:
    try:
        with open(path, "rb") as file:
            return read_image_info(file.read())
    except OSError:
        return None


@dataclass
class EpubImageLibrary:
    """
    The image resources of an EPUB, keyed by package path, plus its cover
    image path.

    `load` reads only the package manifest. Image bytes are read from the EPUB
    on demand, so the book's other images (ornaments, unused resources) are
    never held in memory. `resources` holds in-memory images instead (eg in
    tests); they take precedence over the EPUB.
    """
    resources: dict[str, bytes] = field(default_factory=dict)
    cover_path: str = ""
    epub_path: str = ""
    # Zip member name of each image resource of `epub_path`
    zip_members: dict[str, str] = field(default_factory=dict)
    _info_memo: dict[str, ImageInfo | None] = field(default_factory=dict, repr=False)

    def read(self, path: str) -> bytes | None:
        """The image's bytes, or None when it isn't in the library or can't be read."""
        if path in self.resources:
            return self.resources[path]
        member = self.zip_members.get(path)
        if member is None or not self.epub_path:
            return None
        try:
            with zipfile.ZipFile(self.epub_path) as archive:
                return archive.read(member)
        except Exception as e:
            L.w(f"Couldn't read EPUB image {member}: {e}")
            return None

    def usable_cover_path(self) -> str:
        """The cover image path when the cover can be displayed, else ""."""
        return self.cover_path if self.info(self.cover_path) is not None else ""

    def info(self, path: str) -> ImageInfo | None:
        # Only the measurement is kept; the bytes are read again if the image is used
        if path not in self._info_memo:
            data = self.read(path)
            self._info_memo[path] = read_image_info(data) if data is not None else None
        return self._info_memo[path]

    @staticmethod
    def load(epub_path: str) -> EpubImageLibrary:
        """Returns an empty library when the EPUB can't be read."""
        if not epub_path or not os.path.exists(epub_path):
            return EpubImageLibrary()
        try:
            with zipfile.ZipFile(epub_path) as archive:
                opf_path = _find_opf_path(archive)
                opf_root = ElementTree.fromstring(archive.read(opf_path))
                library = EpubImageLibrary(epub_path=epub_path)
                library._add_manifest_images(archive, opf_root, posixpath.dirname(opf_path))
        except Exception as e:
            L.w(f"Couldn't read EPUB images: {e}")
            return EpubImageLibrary()
        return library

    def _add_manifest_images(
            self,
            archive: zipfile.ZipFile,
            opf_root: ElementTree.Element,
            opf_dir: str,
    ) -> None:
        """
        Records the manifest's image items, keyed like EbookLib's `file_name`
        (the unquoted href, relative to the package document), and finds the
        cover image, which is often absent from the reading order. In order:

        1. EPUB 3: the image item with `properties="cover-image"`
        2. EPUB 2: `<meta name="cover" content="…">`
        3. EPUB 2: `<guide><reference type="cover" href="…"/>`

        For 2 and 3, see `_resolve_cover_reference`.
        """
        # Manifest item id → package path, and package path → media type, of every item
        ids_to_paths: dict[str, str] = {}
        media_types: dict[str, str] = {}
        manifest = next((element for element in opf_root if _local_name(element.tag) == "manifest"), None)
        for item in manifest if manifest is not None else []:
            if _local_name(item.tag) != "item":
                continue
            href = item.get("href") or ""
            if not href:
                continue
            file_name = unquote(href)
            path = posixpath.normpath(file_name)
            media_type = (item.get("media-type") or "").strip().lower()
            media_types[path] = media_type
            item_id = item.get("id")
            if item_id:
                ids_to_paths[item_id] = path
            if not media_type.startswith("image/"):
                continue
            self.zip_members[path] = posixpath.normpath(posixpath.join(opf_dir, file_name))
            if not self.cover_path and "cover-image" in (item.get("properties") or "").split():
                self.cover_path = path
        if self.cover_path:
            return

        references: list[str] = []
        for element in opf_root.iter():
            if _local_name(element.tag) == "meta" and element.get("name") == "cover":
                references.append(element.get("content") or "")
        for element in opf_root.iter():
            if _local_name(element.tag) == "reference" and (element.get("type") or "").strip().lower() == "cover":
                references.append(element.get("href") or "")
        for reference in references:
            path = self._resolve_cover_reference(archive, opf_dir, reference, ids_to_paths, media_types)
            if path:
                self.cover_path = path
                return
        if references:
            L.w(f"EPUB cover reference(s) {references!r} name no image")

    def _resolve_cover_reference(
            self,
            archive: zipfile.ZipFile,
            opf_dir: str,
            reference: str,
            ids_to_paths: dict[str, str],
            media_types: dict[str, str],
    ) -> str:
        """
        The package path of the image named by an EPUB 2 cover reference, or "".

        The reference is a manifest item id or a path relative to the package
        document (EPUBs use both in `<meta name="cover">`). It may name the
        image itself or the cover page, whose first block image is the cover.
        """
        reference = reference.strip()
        if not reference:
            return ""
        path = ids_to_paths.get(reference)
        if path is None:
            path = posixpath.normpath(unquote(urlsplit(reference).path)).lstrip("/")
            if path not in media_types:
                return ""
        if path in self.zip_members:
            return path
        if media_types.get(path) in _PAGE_MEDIA_TYPES:
            image_path = _first_image_of_page(archive, opf_dir, path)
            if image_path in self.zip_members:
                return image_path
        return ""


def _local_name(tag: object) -> str:
    """An XML tag without its namespace."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


_PAGE_MEDIA_TYPES = {"application/xhtml+xml", "text/html"}


def _first_image_of_page(archive: zipfile.ZipFile, opf_dir: str, page_path: str) -> str:
    """
    The package path of the first `<img>` or SVG `<image>` on an XHTML page
    (eg an EPUB 2 cover page), or "".
    """
    try:
        member = posixpath.normpath(posixpath.join(opf_dir, page_path))
        html = archive.read(member).decode("utf-8", "replace")
        BeautifulSoup = BeautifulSoupEpubChapterTextExtractor.import_beautiful_soup()
        soup = BeautifulSoup(html, "html.parser")
    except Exception as e:
        L.w(f"Couldn't read EPUB cover page {page_path}: {e}")
        return ""
    for element in soup.find_all(["img", "image"]):
        src = element.get("src") if element.name == "img" else element.get("xlink:href") or element.get("href")
        if not isinstance(src, str) or not src.strip():
            continue
        resolved = BeautifulSoupEpubChapterTextExtractor.resolve_image_sources(page_path, [(0, src.strip())])
        if resolved:
            return resolved[0][1]
    return ""


def _find_opf_path(archive: zipfile.ZipFile) -> str:
    """The package document's zip member name, from META-INF/container.xml."""
    container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
    for element in container.iter():
        if _local_name(element.tag) == "rootfile" and element.get("full-path"):
            return posixpath.normpath(element.get("full-path") or "")
    raise ValueError("container.xml names no package document")


@dataclass
class EpubImageAssignment:
    # Image bytes keyed by project image file name
    files: dict[str, bytes] = field(default_factory=dict)
    num_placed: int = 0
    num_decorative: int = 0
    num_unavailable: int = 0


def word_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) character offsets of each whitespace-separated word."""
    spans: list[tuple[int, int]] = []
    start = -1
    for index, char in enumerate(text):
        if char.isspace():
            if start >= 0:
                spans.append((start, index))
                start = -1
        elif start < 0:
            start = index
    if start >= 0:
        spans.append((start, len(text)))
    return spans


def place_anchors(
        groups: list[PhraseGroup],
        source_text: str,
        anchors: list[EpubImageAnchor],
) -> list[tuple[int, str, EpubImageAnchor]]:
    """
    Maps image anchors onto `groups` (one contiguous section). Returns
    (group index, "before" | "after", anchor) in anchor order.

    Default placement is after the group holding the last word preceding the
    image. An image preceding all of the section's text goes before the first
    group. When the groups' words differ from `source_text` (edited text),
    words are aligned with difflib, falling back to the nearest preceding
    matched word.
    """
    if not groups or not anchors:
        return []
    target = "".join(phrase.text for phrase in PhraseGroup.flatten_groups(groups))
    target_spans = word_spans(target)
    source_words = source_text.split()
    target_words = [target[start:end] for start, end in target_spans]

    # Group index of each target word, by the group holding its first character
    group_ends: list[int] = []
    offset = 0
    for group in groups:
        offset += len(group.text)
        group_ends.append(offset)
    word_groups: list[int] = []
    group_index = 0
    for start, _ in target_spans:
        while group_index < len(group_ends) - 1 and start >= group_ends[group_index]:
            group_index += 1
        word_groups.append(group_index)

    # Target word index for each source word, or -1
    if source_words == target_words:
        source_to_target = list(range(len(source_words)))
    else:
        import difflib
        source_to_target = [-1] * len(source_words)
        matcher = difflib.SequenceMatcher(None, source_words, target_words, autojunk=False)
        for block in matcher.get_matching_blocks():
            for i in range(block.size):
                source_to_target[block.a + i] = block.b + i

    result: list[tuple[int, str, EpubImageAnchor]] = []
    for anchor in anchors:
        preceding = min(anchor.word_offset, len(source_words))
        target_index = -1
        for source_index in range(preceding - 1, -1, -1):
            if source_to_target[source_index] >= 0:
                target_index = source_to_target[source_index]
                break
        if target_index < 0 or not word_groups:
            result.append((0, "before", anchor))
        else:
            result.append((word_groups[target_index], "after", anchor))
    return result


def is_decorative_image(info: ImageInfo, reference_count: int, is_mid_text: bool = False) -> bool:
    """
    Whether an image is decorative (an ornament, divider or flourish) rather
    than an illustration: it is small (unless it is small content, see
    `is_small_content_image`), or one resource is reused throughout the book
    (eg a scene-break ornament). Decorative images are not displayed.
    """
    if reference_count >= DECORATIVE_MIN_REFERENCE_COUNT:
        return True
    return is_small_image(info) and not is_small_content_image(info, is_mid_text)


def is_small_image(info: ImageInfo) -> bool:
    return min(info.width, info.height) < DECORATIVE_MAX_MIN_DIMENSION


def is_small_content_image(info: ImageInfo, is_mid_text: bool) -> bool:
    """
    Whether a small image is content despite its size: it sits mid-text (see
    `EpubImageReferences.mid_text`) and isn't tiny.
    """
    return is_mid_text and is_small_image(info) and min(info.width, info.height) >= SMALL_CONTENT_MIN_DIMENSION


@dataclass
class EpubImageReferences:
    """What the documents of a book say about each image (package path)."""
    # Number of `<img>` / SVG `<image>` references
    counts: dict[str, int] = field(default_factory=dict)
    # Images with a reference that has at least SMALL_CONTENT_MIN_WORDS words of
    # its document on each side and alt text that doesn't name a heading
    mid_text: set[str] = field(default_factory=set)


def scan_image_references(chapters: list[EpubSourceChapter]) -> EpubImageReferences:
    """
    Counts the `<img>` / SVG `<image>` references to each image in the
    documents of `chapters`, and finds the images referenced mid-text.

    Every reference counts, including inline images and those in sections
    import drops, so a count is never below the one `assign_epub_images` uses:
    an image decorative by reuse there is decorative by these counts too.
    """
    bs4 = importlib.import_module("bs4")
    references = EpubImageReferences()
    for chapter in chapters:
        # Cheap pre-check: most documents have no images
        if "<im" not in chapter.html.lower():
            continue
        soup = bs4.BeautifulSoup(chapter.html, "html.parser")
        root = soup.body or soup
        # (src, words before it, alt names a heading), in document order
        found: list[tuple[str, int, bool]] = []
        num_words = 0
        for node in root.descendants:
            if type(node) is bs4.NavigableString:
                # (Exact type: comments, CDATA, script and style text are subclasses)
                if node.parent is None or node.parent.name not in ("script", "style", "title"):
                    num_words += count_words(node)
            elif isinstance(node, bs4.Tag) and node.name in ("img", "image"):
                src = node.get("src") if node.name == "img" else node.get("xlink:href") or node.get("href")
                if isinstance(src, str) and src.strip():
                    alt = node.get("alt")
                    is_heading_alt = isinstance(alt, str) and _HEADING_ALT_RE.match(alt) is not None
                    found.append((src.strip(), num_words, is_heading_alt))
        resolved = BeautifulSoupEpubChapterTextExtractor.resolve_image_sources(
            chapter.href, [(index, src) for index, (src, _, _) in enumerate(found)]
        )
        for index, path in resolved:
            references.counts[path] = references.counts.get(path, 0) + 1
            _, words_before, is_heading_alt = found[index]
            words_after = num_words - words_before
            if (
                not is_heading_alt
                and words_before >= SMALL_CONTENT_MIN_WORDS
                and words_after >= SMALL_CONTENT_MIN_WORDS
            ):
                references.mid_text.add(path)
    return references


def make_display_image_predicate(
        library: EpubImageLibrary,
        references: EpubImageReferences,
) -> Callable[[str], bool]:
    """
    Whether an image (package path) is displayed at its position in the text:
    readable, not decorative, and not the cover (which is placed at the start
    of the book instead). Decides like `assign_epub_images`, given the
    references from `scan_image_references`.
    """
    cover_path = library.usable_cover_path()

    def is_display_image(path: str) -> bool:
        if path == cover_path:
            return False
        info = library.info(path)
        return info is not None and not is_decorative_image(
            info, references.counts.get(path, 0), path in references.mid_text
        )

    return is_display_image


def make_image_file_name(index: int, media_type: str) -> str:
    return f"img-{index:04d}{SUPPORTED_MEDIA_TYPES.get(media_type, '')}"


# File names make_image_file_name produces. Project images with any other name
# are external (added by another tool, eg manga panels named "manga-*.png"):
# re-applying from the EPUB keeps their references and files.
# See docs-dev/epub-images.md ("External images")
EPUB_IMAGE_FILE_NAME_PATTERN = re.compile(r"img-\d{4,}(\.[A-Za-z0-9]+)?")


def is_epub_image_file_name(name: str) -> bool:
    return bool(EPUB_IMAGE_FILE_NAME_PATTERN.fullmatch(name))


def assign_epub_images(
        sections: list[tuple[list[PhraseGroup], EpubTextChapter | None]],
        library: EpubImageLibrary,
        references: EpubImageReferences | None = None,
) -> EpubImageAssignment:
    """
    Replaces the image references of every group in `sections` (in book order;
    a section paired with no EPUB chapter only has its references cleared) and
    returns the referenced image files. The cover image is placed first, before
    the first group of the book, as an image page.

    Image pages (`EpubTextChapter.opening_pages` / `closing_pages`) lead the
    section's first group's `images_before` and trail its last group's
    `images_after`, with their page ordinals in `images_before_pages` /
    `images_after_pages` (see docs-dev/epub-images.md).

    `references` (from `scan_image_references`) tells which small images are
    content; without it, every small image is decorative.
    """
    mid_text = references.mid_text if references is not None else set()
    logged_small_content: set[str] = set()
    all_groups = [group for groups, _ in sections for group in groups]
    for group in all_groups:
        group.images_before = []
        group.images_after = []
        group.images_before_pages = []
        group.images_after_pages = []
    assignment = EpubImageAssignment()
    if not all_groups:
        return assignment

    reference_counts: dict[str, int] = {}
    for _, chapter in sections:
        if chapter is not None:
            page_anchors = [
                anchor
                for page in (*chapter.opening_pages, *chapter.closing_pages)
                for anchor in page.anchors
            ]
            for anchor in (*chapter.images, *page_anchors):
                reference_counts[anchor.path] = reference_counts.get(anchor.path, 0) + 1

    cover_path = library.usable_cover_path()

    def is_displayable(path: str) -> bool:
        if path == cover_path:
            # Placed separately, once
            return False
        info = library.info(path)
        if info is None:
            assignment.num_unavailable += 1
            return False
        is_mid_text = path in mid_text
        if is_decorative_image(info, reference_counts.get(path, 0), is_mid_text):
            assignment.num_decorative += 1
            return False
        if is_small_content_image(info, is_mid_text) and path not in logged_small_content:
            logged_small_content.add(path)
            L.d(f"Small EPUB image {path} ({info.width}x{info.height}) is mid-text; displayed as content")
        return True

    file_names: dict[str, str | None] = {}

    def file_name_for(path: str) -> str | None:
        """The project file name of a displayable image; None if its bytes can no longer be read."""
        if path not in file_names:
            info = library.info(path)
            data = library.read(path)
            if info is None or data is None:
                file_names[path] = None
            else:
                file_name = make_image_file_name(len(assignment.files) + 1, info.media_type)
                file_names[path] = file_name
                assignment.files[file_name] = data
        return file_names[path]

    def append_page(group: PhraseGroup, position: str, file_names: list[str]) -> None:
        """Appends one image page's files to the group's `position` list, with the next page ordinal."""
        images, pages = (
            (group.images_before, group.images_before_pages)
            if position == "before"
            else (group.images_after, group.images_after_pages)
        )
        # Ordinals lists are kept parallel while placing
        pages.extend([0] * (len(images) - len(pages)))
        ordinal = max(pages, default=0) + 1
        images.extend(file_names)
        pages.extend([ordinal] * len(file_names))
        assignment.num_placed += len(file_names)

    def page_file_names(page: EpubImagePage) -> list[str]:
        result: list[str] = []
        for anchor in page.anchors:
            if not is_displayable(anchor.path):
                continue
            file_name = file_name_for(anchor.path)
            if file_name is None:
                assignment.num_unavailable += 1
                continue
            result.append(file_name)
        return result

    if cover_path:
        cover_file_name = file_name_for(cover_path)
        if cover_file_name is not None:
            append_page(all_groups[0], "before", [cover_file_name])

    for groups, chapter in sections:
        if chapter is None or not groups:
            continue
        # Opening pages, then images among the text, then closing pages, so
        # file numbering follows display order
        for page in chapter.opening_pages:
            page_files = page_file_names(page)
            if page_files:
                append_page(groups[0], "before", page_files)
        anchors = [anchor for anchor in chapter.images if is_displayable(anchor.path)]
        for group_index, position, anchor in place_anchors(groups, chapter.text, anchors):
            file_name = file_name_for(anchor.path)
            if file_name is None:
                assignment.num_unavailable += 1
                continue
            group = groups[group_index]
            (group.images_before if position == "before" else group.images_after).append(file_name)
            assignment.num_placed += 1
        for page in chapter.closing_pages:
            page_files = page_file_names(page)
            if page_files:
                append_page(groups[-1], "after", page_files)

    for group in all_groups:
        # Pad to parallel lists; all-zero lists are dropped
        for images, pages in (
            (group.images_before, group.images_before_pages),
            (group.images_after, group.images_after_pages),
        ):
            if any(pages):
                pages.extend([0] * (len(images) - len(pages)))
            else:
                pages.clear()

    return assignment


def get_project_images_dir(project_dir: str) -> str:
    return os.path.join(project_dir, PROJECT_IMAGES_SUBDIR)


def replace_project_images(
        project_dir: str,
        files: dict[str, bytes],
        keep: Collection[str] = (),
) -> str:
    """
    Replaces the contents of the project's images subdirectory with `files`,
    except that existing files named in `keep` stay (re-apply passes the
    external images that are still referenced). Returns an error string on
    failure.
    """
    if not project_dir:
        return "" if not files else "Project directory is not set"
    images_dir = get_project_images_dir(project_dir)
    try:
        if os.path.isdir(images_dir):
            for name in os.listdir(images_dir):
                path = os.path.join(images_dir, name)
                if os.path.isfile(path) and name not in files and name not in keep:
                    os.remove(path)
        if files:
            os.makedirs(images_dir, exist_ok=True)
            for name, data in files.items():
                with open(os.path.join(images_dir, name), "wb") as file:
                    file.write(data)
    except OSError as e:
        return f"Couldn't save project images: {e}"
    return ""
