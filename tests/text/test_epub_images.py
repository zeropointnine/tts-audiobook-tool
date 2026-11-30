"""EPUB display images: extraction anchors, placement on phrase groups, filtering, import and re-apply."""

from __future__ import annotations

import io
import os
from pathlib import Path

from PIL import Image

from tts_audiobook_tool.app_types import Book, BookSection, SegmentationStrategy
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.text_ops.epub_extractor import (
    EPUB_IMAGE_OFFSET_END,
    BeautifulSoupEpubChapterTextExtractor,
    EpubExtractor,
    EpubImageAnchor,
    EpubSourceChapter,
    EpubTextChapter,
)
from tts_audiobook_tool.text_ops.epub_format_reapply import reapply_epub_formatting
from tts_audiobook_tool.text_ops.epub_images import (
    EpubImageLibrary,
    assign_epub_images,
    place_anchors,
    replace_project_images,
)


def jpeg(width: int = 600, height: int = 800) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 100, 50)).save(buffer, format="JPEG")
    return buffer.getvalue()


def extract(html: str, href: str = "Text/c.xhtml"):
    chapter = EpubSourceChapter(title="T", href=href, media_type="application/xhtml+xml", html=html)
    return BeautifulSoupEpubChapterTextExtractor().extract_text(chapter)


def group(text: str) -> PhraseGroup:
    return PhraseGroup([Phrase(text, Reason.PARAGRAPH)])


def test_extractor_records_block_images_with_word_offsets_and_resolved_paths() -> None:
    # Block-level <img> and SVG-wrapped <image> are anchored by the number of
    # preceding words; paths resolve relative to the document.
    result = extract(
        '<p>One two.</p><div><img src="../Images/a%20b.jpg"/></div>'
        '<p>Three.</p><svg><image xlink:href="../Images/s.jpg"/></svg>'
    )
    # (an image-only block is a spacer, as before)
    assert result.text == "One two.\n\n\nThree."
    assert result.images == [
        EpubImageAnchor("Images/a b.jpg", 2),
        EpubImageAnchor("Images/s.jpg", 3),
    ]


def test_extractor_ignores_inline_gaiji_and_external_images() -> None:
    # Images inside a run of text (gaiji glyphs) and non-package URLs are not display images
    result = extract(
        '<p>Text <img src="g1.png"/> more.</p>'
        '<p><img class="gaiji" src="g2.png"/></p>'
        '<p><img src="https://example.com/x.jpg"/></p>'
        '<p><img src="data:image/png;base64,AAAA"/></p>'
    )
    assert result.images == []


def test_extractor_keeps_image_with_separate_caption_block() -> None:
    # A caption in its own block does not make the image inline
    result = extract('<div><img src="i.jpg"/><p class="caption">A caption.</p></div>')
    assert result.images == [EpubImageAnchor("Text/i.jpg", 0)]


def test_image_only_document_counts_as_image_only_chapter_for_svg() -> None:
    html = '<html><body><svg><image href="x.jpg"/></svg></body></html>'
    assert BeautifulSoupEpubChapterTextExtractor.is_image_only_chapter(html)


def test_spine_assembly_carries_images_of_image_only_documents_forward() -> None:
    # Without navigation, image-only spine documents are dropped as sections;
    # their images move to the start of the next kept chapter, or to the end
    # of the book when nothing follows.
    source = [
        EpubSourceChapter("Cover", "Text/cover.xhtml", "application/xhtml+xml", '<img src="cover.jpg"/>'),
        EpubSourceChapter("C1", "Text/c1.xhtml", "application/xhtml+xml", "<p>Alpha beta.</p>"),
        EpubSourceChapter("End", "Text/end.xhtml", "application/xhtml+xml", '<img src="end.jpg"/>'),
    ]
    extractor = BeautifulSoupEpubChapterTextExtractor()
    chapters = EpubExtractor.make_spine_text_chapters([(chapter, extractor.extract_text(chapter)) for chapter in source])
    assert len(chapters) == 1
    assert chapters[0].images == [
        EpubImageAnchor("Text/cover.jpg", 0),
        EpubImageAnchor("Text/end.jpg", EPUB_IMAGE_OFFSET_END),
    ]


def test_place_anchors_defaults_to_after_preceding_group() -> None:
    # Offset 0 goes before the first group; otherwise after the group holding
    # the last preceding word; the end sentinel goes after the last group.
    groups = [group("One two.\n\n"), group("Three four.\n\n"), group("Five.")]
    anchors = [
        EpubImageAnchor("a", 0),
        EpubImageAnchor("b", 2),
        EpubImageAnchor("c", 3),
        EpubImageAnchor("d", EPUB_IMAGE_OFFSET_END),
    ]
    placements = [(index, position, anchor.path) for index, position, anchor in place_anchors(groups, "One two.\n\nThree four.\n\nFive.", anchors)]
    assert placements == [(0, "before", "a"), (0, "after", "b"), (1, "after", "c"), (2, "after", "d")]


def test_place_anchors_aligns_edited_text() -> None:
    # After an edit removed the preceding word, the nearest preceding matched word is used
    groups = [group("One two.\n\n"), group("Four.")]
    placements = place_anchors(groups, "One two.\n\nThree four.", [EpubImageAnchor("x", 3)])
    assert [(index, position) for index, position, _ in placements] == [(0, "after")]


def make_library(**resources: bytes) -> EpubImageLibrary:
    return EpubImageLibrary(resources=dict(resources))


def test_assign_filters_decorative_images_and_places_cover_once() -> None:
    # Small (ornament) and frequently reused images are dropped; the cover is
    # placed first before the first group, even when it also appears in the text.
    groups = [group("One.\n\n"), group("Two.\n\n"), group("Three.")]
    chapter = EpubTextChapter("T", "t", "One.\n\nTwo.\n\nThree.", images=[
        EpubImageAnchor("cover.jpg", 0),
        EpubImageAnchor("ill.jpg", 1),
        EpubImageAnchor("orn.jpg", 1),
        EpubImageAnchor("reused.jpg", 1),
        EpubImageAnchor("reused.jpg", 2),
        EpubImageAnchor("reused.jpg", 3),
        EpubImageAnchor("missing.jpg", 2),
    ])
    library = make_library(**{
        "cover.jpg": jpeg(), "ill.jpg": jpeg(), "orn.jpg": jpeg(66, 146), "reused.jpg": jpeg(),
    })
    library.cover_path = "cover.jpg"
    groups[2].images_after = ["stale.jpg"]

    assignment = assign_epub_images([(groups, chapter)], library)

    assert groups[0].images_before == ["img-0001.jpg"]
    assert groups[0].images_after == ["img-0002.jpg"]
    assert groups[1].images_after == [] and groups[2].images_after == []
    assert sorted(assignment.files) == ["img-0001.jpg", "img-0002.jpg"]
    assert assignment.files["img-0001.jpg"] == library.resources["cover.jpg"]
    assert (assignment.num_placed, assignment.num_decorative, assignment.num_unavailable) == (2, 4, 1)


def test_phrase_group_image_references_round_trip_through_json() -> None:
    # Written only when set; malformed values are dropped on load
    plain = group("A.")
    with_images = PhraseGroup([Phrase("B.", Reason.PARAGRAPH)], images_before=["img-0001.jpg"], images_after=["img-0002.png"])
    dicts = PhraseGroup.phrase_groups_to_json_list([plain, with_images])
    assert "images_before" not in dicts[0] and "images_after" not in dicts[0]
    dicts[0]["images_after"] = ["ok.jpg", 5, ""]
    loaded = PhraseGroup.phrase_groups_from_json_list(dicts)
    assert not isinstance(loaded, str)
    assert loaded[0].images_after == ["ok.jpg"]
    assert (loaded[1].images_before, loaded[1].images_after) == (["img-0001.jpg"], ["img-0002.png"])


def write_image_epub(path: str) -> None:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("images-test")
    book.set_title("Images Test")
    book.set_language("en")
    book.set_cover("Images/cover.jpg", jpeg())
    for name in ("title.jpg", "mid.jpg", "end.jpg"):
        book.add_item(epub.EpubImage(uid=name, file_name=f"Images/{name}", media_type="image/jpeg", content=jpeg()))
    bodies = [
        ("c0", '<div><img src="../Images/title.jpg"/></div>'),
        ("c1", "<h1>Chapter One</h1><p>First paragraph here.</p>"),
        ("c2", '<svg><image xlink:href="../Images/mid.jpg"/></svg>'),
        ("c3", "<p>Second paragraph.</p>"),
        ("c4", "<h1>Chapter Two</h1><p>Last words.</p>"),
        ("c5", '<p><img src="../Images/end.jpg"/></p>'),
    ]
    chapters = []
    for uid, body in bodies:
        chapter = epub.EpubHtml(uid=uid, file_name=f"Text/{uid}.xhtml", title=uid)
        chapter.content = f"<html><body>{body}</body></html>"
        book.add_item(chapter)
        chapters.append(chapter)
    nav = epub.EpubItem(uid="nav", file_name="Navigation/nav.xhtml", media_type="application/xhtml+xml")
    nav.properties = ["nav"]
    nav.content = (
        '<html><body><nav epub:type="toc"><ol>'
        '<li><a href="../Text/c0.xhtml">Chapter One</a></li>'
        '<li><a href="../Text/c4.xhtml">Chapter Two</a></li>'
        "</ol></nav></body></html>"
    )
    book.add_item(nav)
    book.spine = chapters
    epub.write_epub(path, book)


def test_import_epub_places_title_mid_chapter_end_and_cover_images(tmp_path: Path) -> None:
    # Typical light-novel layout: the chapter-title illustration page precedes
    # the chapter's text (before its first group), a mid-chapter illustration
    # page follows text (after the preceding group), a trailing image page ends
    # the book (after the last group), and the metadata-only cover comes first.
    path = str(tmp_path / "book.epub")
    write_image_epub(path)

    result = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")

    texts = [group.text.strip() for group in result.phrase_groups]
    assert texts == ["Chapter One", "First paragraph here.", "Second paragraph.", "Chapter Two", "Last words."]
    placed = [(group.images_before, group.images_after) for group in result.phrase_groups]
    assert placed == [
        (["img-0001.jpg", "img-0002.jpg"], []),
        ([], ["img-0003.jpg"]),
        ([], []),
        ([], []),
        ([], ["img-0004.jpg"]),
    ]
    assert sorted(result.images) == ["img-0001.jpg", "img-0002.jpg", "img-0003.jpg", "img-0004.jpg"]


def test_reapply_replaces_image_references_without_touching_text(tmp_path: Path) -> None:
    # The re-apply action restores images for an existing project's groups
    path = str(tmp_path / "book.epub")
    write_image_epub(path)
    imported = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")
    sections_groups = [list(imported.phrase_groups[:3]), list(imported.phrase_groups[3:])]
    for groups in sections_groups:
        for group_ in groups:
            group_.images_before = []
            group_.images_after = []
    book = Book(sections=[
        BookSection(groups, title=title) for groups, title in zip(sections_groups, ["Chapter One", "Chapter Two"])
    ])
    texts_before = [group_.text for group_ in book.phrase_groups]

    result = reapply_epub_formatting(book, path)

    assert not isinstance(result, str)
    assert [group_.text for group_ in book.phrase_groups] == texts_before
    assert book.phrase_groups[0].images_before == ["img-0001.jpg", "img-0002.jpg"]
    assert book.phrase_groups[4].images_after == ["img-0004.jpg"]
    assert result.num_images == 4 and result.num_image_files == 4


def test_library_load_reads_only_the_manifest(tmp_path: Path) -> None:
    # Loading records where each image is; bytes are read only when asked for,
    # so unused and decorative images never sit in memory
    path = str(tmp_path / "book.epub")
    write_image_epub(path)

    library = EpubImageLibrary.load(path)

    assert library.resources == {}
    assert sorted(library.zip_members) == ["Images/cover.jpg", "Images/end.jpg", "Images/mid.jpg", "Images/title.jpg"]
    assert library.cover_path == "Images/cover.jpg"
    assert library.read("Images/mid.jpg") == jpeg()
    assert library.read("Images/absent.jpg") is None


def write_epub2_package(
        path: Path,
        metadata: str,
        guide: str = "",
        files: dict[str, bytes | str] | None = None,
) -> None:
    """A minimal EPUB 2 with its package document in OEBPS/, a cover image and a cover page."""
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", (
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>"
        ))
        archive.writestr("OEBPS/content.opf", (
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0">'
            f"<metadata>{metadata}</metadata>"
            '<manifest>'
            '<item id="cover-id" href="Images/my%20cover.jpg" media-type="image/jpeg"/>'
            '<item id="cover-page" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="text" href="Text/c.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest>"
            f"{guide}</package>"
        ))
        archive.writestr("OEBPS/Images/my cover.jpg", jpeg())
        for name, data in (files or {}).items():
            archive.writestr(name, data)


SVG_COVER_PAGE = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><body><div>'
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
    '<image xlink:href="../Images/my%20cover.jpg"/></svg></div></body></html>'
)


def test_library_load_resolves_package_dir_quoted_hrefs_and_epub2_cover(tmp_path: Path) -> None:
    # Keys match the extractor's resolved paths (the unquoted href relative to
    # the package document); the EPUB 2 cover is found through <meta name="cover">
    path = tmp_path / "book.epub"
    write_epub2_package(path, '<meta name="cover" content="cover-id"/>')

    library = EpubImageLibrary.load(str(path))

    assert library.zip_members == {"Images/my cover.jpg": "OEBPS/Images/my cover.jpg"}
    assert library.cover_path == "Images/my cover.jpg"
    assert library.read(library.cover_path) == jpeg()


def test_library_load_epub2_cover_meta_naming_the_cover_page(tmp_path: Path) -> None:
    # <meta name="cover"> may name the cover page instead of the image: its first
    # image (here SVG-wrapped, src relative to the page) is the cover
    path = tmp_path / "book.epub"
    write_epub2_package(
        path,
        '<meta name="cover" content="cover-page"/>',
        files={"OEBPS/Text/cover.xhtml": SVG_COVER_PAGE},
    )

    assert EpubImageLibrary.load(str(path)).cover_path == "Images/my cover.jpg"


def test_library_load_epub2_cover_meta_giving_a_path(tmp_path: Path) -> None:
    # <meta name="cover"> may give the image's path (relative to the package
    # document) instead of its manifest id
    path = tmp_path / "book.epub"
    write_epub2_package(path, '<meta name="cover" content="Images/my cover.jpg"/>')

    assert EpubImageLibrary.load(str(path)).cover_path == "Images/my cover.jpg"


def test_library_load_epub2_guide_cover_page(tmp_path: Path) -> None:
    # Without a usable <meta name="cover">, the guide's cover page is used
    path = tmp_path / "book.epub"
    write_epub2_package(
        path,
        '<meta name="cover" content="no-such-id"/>',
        guide='<guide><reference type="cover" title="Cover" href="Text/cover.xhtml"/></guide>',
        files={"OEBPS/Text/cover.xhtml": '<html><body><img src="../Images/my%20cover.jpg"/></body></html>'},
    )

    assert EpubImageLibrary.load(str(path)).cover_path == "Images/my cover.jpg"


def test_library_load_unresolvable_cover_reference_warns(tmp_path: Path, monkeypatch) -> None:
    # A cover reference that leads to no manifest image leaves no cover and is
    # reported rather than ignored silently
    from tts_audiobook_tool.text_ops import epub_images

    warnings: list[str] = []
    monkeypatch.setattr(epub_images.L, "w", lambda message, *args, **kwargs: warnings.append(message))
    path = tmp_path / "book.epub"
    write_epub2_package(path, '<meta name="cover" content="missing.jpg"/>')

    library = EpubImageLibrary.load(str(path))

    assert library.cover_path == ""
    assert "Images/my cover.jpg" in library.zip_members
    assert len(warnings) == 1 and "missing.jpg" in warnings[0]


def test_replace_project_images_removes_stale_files(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "img-0009.jpg").write_bytes(b"old")
    assert replace_project_images(str(tmp_path), {"img-0001.jpg": b"new"}) == ""
    assert sorted(os.listdir(images_dir)) == ["img-0001.jpg"]
    assert replace_project_images(str(tmp_path), {}) == ""
    assert os.listdir(images_dir) == []
