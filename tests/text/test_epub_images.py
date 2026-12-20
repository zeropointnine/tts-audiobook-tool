"""EPUB display images: extraction anchors, placement on phrase groups, filtering, import and re-apply."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
from PIL import Image

from tts_audiobook_tool.app_types import Book, BookSection, SegmentationStrategy
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.text_ops.epub_extractor import (
    EPUB_IMAGE_OFFSET_END,
    BeautifulSoupEpubChapterTextExtractor,
    EpubExtractor,
    EpubImageAnchor,
    EpubImagePage,
    EpubSourceChapter,
    EpubTextChapter,
)
from tts_audiobook_tool.text_ops.epub_format_reapply import reapply_epub_formatting
from tts_audiobook_tool.text_ops.epub_images import (
    SMALL_CONTENT_MIN_WORDS,
    EpubImageLibrary,
    EpubImageReferences,
    assign_epub_images,
    is_epub_image_file_name,
    place_anchors,
    replace_project_images,
    scan_image_references,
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


def page_paths(pages: list[EpubImagePage]) -> list[tuple[str, list[str]]]:
    return [(page.href, [anchor.path for anchor in page.anchors]) for page in pages]


def test_spine_assembly_carries_images_of_image_only_documents_forward() -> None:
    # Without navigation, image-only spine documents are dropped as sections;
    # each becomes an image page opening the next kept chapter. With nothing
    # following, they trail the last chapter's text, among its images.
    source = [
        EpubSourceChapter("Cover", "Text/cover.xhtml", "application/xhtml+xml", '<img src="cover.jpg"/>'),
        EpubSourceChapter("Insert", "Text/insert.xhtml", "application/xhtml+xml", '<img src="i1.jpg"/><img src="i2.jpg"/>'),
        EpubSourceChapter("C1", "Text/c1.xhtml", "application/xhtml+xml", '<p>Alpha beta.</p><img src="in.jpg"/>'),
        EpubSourceChapter("End", "Text/end.xhtml", "application/xhtml+xml", '<img src="end.jpg"/>'),
    ]
    extractor = BeautifulSoupEpubChapterTextExtractor()
    chapters = EpubExtractor.make_spine_text_chapters([(chapter, extractor.extract_text(chapter)) for chapter in source])
    assert len(chapters) == 1
    assert chapters[0].images[-1] == EpubImageAnchor("Text/end.jpg", EPUB_IMAGE_OFFSET_END, "Text/end.xhtml")
    assert [anchor.path for anchor in chapters[0].images] == ["Text/in.jpg", "Text/end.jpg"]
    assert page_paths(chapters[0].opening_pages) == [
        ("Text/cover.xhtml", ["Text/cover.jpg"]),
        ("Text/insert.xhtml", ["Text/i1.jpg", "Text/i2.jpg"]),
    ]
    assert chapters[0].closing_pages == []


def test_dropped_chapter_spanning_documents_gives_one_page_per_document() -> None:
    # A chapter dropped as non-vocalizable can hold images of several
    # documents; each document is its own page. Its own opening and closing
    # pages move along in order.
    dropped = EpubTextChapter(
        "Illustrations", "Text/a.xhtml", "* * *",
        images=[
            EpubImageAnchor("a1.jpg", 0, "Text/a.xhtml"),
            EpubImageAnchor("a2.jpg", 0, "Text/a.xhtml"),
            EpubImageAnchor("b1.jpg", 3, "Text/b.xhtml"),
        ],
        opening_pages=[EpubImagePage("Text/o.xhtml", [EpubImageAnchor("o.jpg", 0)])],
        closing_pages=[EpubImagePage("Text/c.xhtml", [EpubImageAnchor("c.jpg", 0)])],
    )
    kept = EpubTextChapter(
        "One", "Text/one.xhtml", "Text.",
        opening_pages=[EpubImagePage("Text/t.xhtml", [EpubImageAnchor("t.jpg", 0)])],
    )
    chapters = EpubExtractor.keep_chapters_carrying_images([dropped, kept], [False, True])
    assert chapters == [kept]
    assert page_paths(kept.opening_pages) == [
        ("Text/o.xhtml", ["o.jpg"]),
        ("Text/a.xhtml", ["a1.jpg", "a2.jpg"]),
        ("Text/b.xhtml", ["b1.jpg"]),
        ("Text/c.xhtml", ["c.jpg"]),
        ("Text/t.xhtml", ["t.jpg"]),
    ]


def test_dropped_chapters_after_the_last_kept_one_close_it() -> None:
    # With no kept chapter after them, dropped (eg non-vocalizable) sections'
    # pages close the last kept one, in cards of their own
    kept = EpubTextChapter(
        "One", "Text/one.xhtml", "Text.",
        closing_pages=[EpubImagePage("Text/c.xhtml", [EpubImageAnchor("c.jpg", 0)])],
    )
    dropped = EpubTextChapter("Gallery", "Text/g.xhtml", "", images=[EpubImageAnchor("g.jpg", 0)])
    chapters = EpubExtractor.keep_chapters_carrying_images([kept, dropped], [True, False])
    assert chapters == [kept]
    assert page_paths(kept.closing_pages) == [("Text/c.xhtml", ["c.jpg"]), ("Text/g.xhtml", ["g.jpg"])]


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
    # The cover is an image page
    assert groups[0].images_before_pages == [1]
    assert groups[0].images_after == ["img-0002.jpg"]
    assert groups[0].images_after_pages == []
    assert groups[1].images_after == [] and groups[2].images_after == []
    assert sorted(assignment.files) == ["img-0001.jpg", "img-0002.jpg"]
    assert assignment.files["img-0001.jpg"] == library.resources["cover.jpg"]
    assert (assignment.num_placed, assignment.num_decorative, assignment.num_unavailable) == (2, 4, 1)


def test_assign_places_image_pages_at_section_edges_with_page_ordinals() -> None:
    # Opening pages lead the first group's images_before, ahead of images among
    # the text; closing pages trail the last group's images_after. Each page
    # gets an ordinal (its images share it); images among the text get 0.
    # Pages whose images are all filtered out are dropped. Files are numbered
    # in display order: cover, opening pages, text images, closing pages.
    groups = [group("One.\n\n"), group("Two.")]
    chapter = EpubTextChapter(
        "T", "t", "One.\n\nTwo.",
        images=[EpubImageAnchor("top.jpg", 0), EpubImageAnchor("mid.jpg", 1), EpubImageAnchor("end.jpg", 2)],
        opening_pages=[
            EpubImagePage("p1", [EpubImageAnchor("cover.jpg", 0)]),
            EpubImagePage("p2", [EpubImageAnchor("a.jpg", 0), EpubImageAnchor("b.jpg", 0)]),
            EpubImagePage("p3", [EpubImageAnchor("orn.jpg", 0)]),
            EpubImagePage("p4", [EpubImageAnchor("c.jpg", 0)]),
        ],
        closing_pages=[EpubImagePage("p5", [EpubImageAnchor("d.jpg", 0)])],
    )
    names = ("cover.jpg", "a.jpg", "b.jpg", "c.jpg", "d.jpg", "top.jpg", "mid.jpg", "end.jpg")
    library = make_library(**{name: jpeg() for name in names}, **{"orn.jpg": jpeg(66, 146)})
    library.cover_path = "cover.jpg"

    assignment = assign_epub_images([(groups, chapter)], library)

    assert groups[0].images_before == ["img-0001.jpg", "img-0002.jpg", "img-0003.jpg", "img-0004.jpg", "img-0005.jpg"]
    assert groups[0].images_before_pages == [1, 2, 2, 3, 0]
    assert groups[0].images_after == ["img-0006.jpg"]
    assert groups[0].images_after_pages == []
    assert groups[1].images_after == ["img-0007.jpg", "img-0008.jpg"]
    assert groups[1].images_after_pages == [0, 1]
    assert assignment.files["img-0005.jpg"] == library.resources["top.jpg"]
    assert assignment.files["img-0008.jpg"] == library.resources["d.jpg"]
    assert assignment.num_placed == 8


def test_assign_counts_page_images_towards_reuse() -> None:
    # Reuse across pages and text makes an image decorative, as before pages existed
    groups = [group("One.")]
    chapter = EpubTextChapter(
        "T", "t", "One.",
        images=[EpubImageAnchor("r.jpg", 1)],
        opening_pages=[EpubImagePage("p1", [EpubImageAnchor("r.jpg", 0)])],
        closing_pages=[EpubImagePage("p2", [EpubImageAnchor("r.jpg", 0)])],
    )
    assignment = assign_epub_images([(groups, chapter)], make_library(**{"r.jpg": jpeg()}))
    assert (groups[0].images_before, groups[0].images_after) == ([], [])
    assert assignment.num_decorative == 3


def words(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


def test_scan_finds_images_referenced_mid_text() -> None:
    # An image with enough words of its document on both sides is mid-text;
    # one at a document's edge (chapter-heading art) or whose alt text names a
    # heading (a "Part Two" banner in a one-document book) is not. Every
    # reference counts towards reuse, mid-text or not.
    enough = words(SMALL_CONTENT_MIN_WORDS)
    documents = [
        f'<p>{enough}</p><figure><img src="../Images/mid.jpg"/></figure><p>{enough}</p>',
        f'<figure><img src="../Images/edge.jpg"/></figure><p>{enough} {enough}</p>',
        f'<p>{enough}</p><p><img alt="Part Two" src="../Images/part.jpg"/></p><p>{enough}</p>',
        f'<p>{enough}</p><img src="../Images/edge.jpg"/><p>{words(SMALL_CONTENT_MIN_WORDS - 1)}</p>',
    ]
    chapters = [
        EpubSourceChapter("T", f"Text/c{index}.xhtml", "application/xhtml+xml", f"<html><body>{body}</body></html>")
        for index, body in enumerate(documents)
    ]

    references = scan_image_references(chapters)

    assert references.counts == {"Images/mid.jpg": 1, "Images/edge.jpg": 2, "Images/part.jpg": 1}
    assert references.mid_text == {"Images/mid.jpg"}


def test_assign_displays_small_mid_text_images_as_content(monkeypatch) -> None:
    # Below the decorative size, a mid-text image (eg a diagram) is still
    # displayed, and logged, unless it is tiny (a rule or word glyph). Without
    # mid-text information every small image stays decorative.
    from tts_audiobook_tool.text_ops import epub_images

    debug: list[str] = []
    monkeypatch.setattr(epub_images.L, "d", lambda message="": debug.append(message))
    library = make_library(**{"diagram.jpg": jpeg(400, 162), "tiny.jpg": jpeg(250, 14), "edge.jpg": jpeg(220, 155)})
    references = EpubImageReferences(mid_text={"diagram.jpg", "tiny.jpg"})

    def assign(references: EpubImageReferences | None) -> list[str]:
        groups = [group("One.\n\n"), group("Two.")]
        chapter = EpubTextChapter("T", "t", "One.\n\nTwo.", images=[
            EpubImageAnchor("diagram.jpg", 1), EpubImageAnchor("tiny.jpg", 1), EpubImageAnchor("edge.jpg", 0),
        ])
        assign_epub_images([(groups, chapter)], library, references)
        return [groups[0].images_before, groups[0].images_after]

    assert assign(references) == [[], ["img-0001.jpg"]]
    assert len(debug) == 1 and "diagram.jpg" in debug[0]
    assert assign(None) == [[], []]


def test_import_displays_small_mid_text_figure(tmp_path: Path) -> None:
    # End to end: a small figure in the middle of a chapter is an illustration
    # (displayed, and its block is a paragraph break, not a space break)
    enough = words(SMALL_CONTENT_MIN_WORDS)
    path = str(tmp_path / "book.epub")
    write_chapter_epub(
        path,
        f"<p>{enough} before.</p>{figure('diagram.jpg')}<p>After {enough}</p>",
        {"diagram.jpg": jpeg(400, 162)},
    )

    result = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")

    before = next(group for group in result.phrase_groups if "before." in group.text)
    assert (before.last_reason, before.images_after) == (Reason.PARAGRAPH, ["img-0001.jpg"])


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


def test_phrase_group_image_page_ordinals_round_trip_through_json() -> None:
    # Ordinals are written only when an image page is present, and load only
    # while they line up with their image list: otherwise every image is
    # "among the text" (rendered as before), never a load error
    with_pages = PhraseGroup(
        [Phrase("A.", Reason.PARAGRAPH)],
        images_before=["p.jpg", "q.jpg", "t.jpg"], images_before_pages=[1, 1, 0],
        images_after=["u.jpg"], images_after_pages=[0],
    )
    (written,) = PhraseGroup.phrase_groups_to_json_list([with_pages])
    assert written["images_before_pages"] == [1, 1, 0]
    assert "images_after_pages" not in written

    loaded = PhraseGroup.phrase_groups_from_json_list([written])
    assert not isinstance(loaded, str)
    assert loaded[0].image_pages("before") == [1, 1, 0]
    assert loaded[0].image_pages("after") == [0]

    for bad_images, bad_pages in (
        (["p.jpg", 5, "t.jpg"], [1, 1, 0]),  # an image entry dropped on load
        (["p.jpg", "q.jpg"], [1, 1, 0]),  # length mismatch
        (["p.jpg", "q.jpg", "t.jpg"], [1, -1, 0]),  # not an ordinal
        (["p.jpg", "q.jpg", "t.jpg"], [1, True, 0]),
        (["p.jpg", "q.jpg", "t.jpg"], "1,1,0"),
    ):
        loaded = PhraseGroup.phrase_groups_from_json_list(
            [dict(written, images_before=bad_images, images_before_pages=bad_pages)]
        )
        assert not isinstance(loaded, str)
        assert not any(loaded[0].image_pages("before"))


def test_phrase_group_image_pages_ignores_mismatched_ordinals() -> None:
    # A marker list that no longer matches its image list reads as all-inline
    stale = PhraseGroup([Phrase("A.", Reason.PARAGRAPH)], images_before=["a.jpg"], images_before_pages=[1, 2])
    assert stale.image_pages("before") == [0]
    assert "images_before_pages" not in stale.to_json_dict()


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
    # the chapter's text (inline, before its first group), a mid-chapter
    # illustration page follows text (inline, after the preceding group), a
    # trailing image page ends the book (inline, after the last group, as an
    # illustration of the last scene), and the metadata-only cover comes first
    # (an image page).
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
    pages = [(group.image_pages("before"), group.image_pages("after")) for group in result.phrase_groups]
    # The cover is a card; the title page is Chapter One's own (its TOC target)
    assert pages == [
        ([1, 0], []),
        ([], [0]),
        ([], []),
        ([], []),
        ([], [0]),
    ]
    assert sorted(result.images) == ["img-0001.jpg", "img-0002.jpg", "img-0003.jpg", "img-0004.jpg"]


def test_skipped_image_only_section_keeps_its_images(tmp_path: Path) -> None:
    # A J-Novel-Club-style `frontmatterN.xhtml` color insert: the label-only
    # publication-metadata skip drops the section as text, but because the
    # document is image-only its image survives through the dropped-section
    # carry-over instead of being lost with the section.
    path = str(tmp_path / "book.epub")
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("skip-image-test")
    book.set_title("Skip Image Test")
    book.set_language("en")
    book.add_item(epub.EpubImage(uid="fm", file_name="Images/fm.jpg", media_type="image/jpeg", content=jpeg()))
    front_matter = epub.EpubHtml(uid="fm1", file_name="Text/frontmatter1.xhtml", title="Front Matter")
    front_matter.content = (
        '<html><body><section epub:type="frontmatter titlepage">'
        '<img src="../Images/fm.jpg"/></section></body></html>'
    )
    book.add_item(front_matter)
    chapter_one = epub.EpubHtml(uid="c1", file_name="Text/c1.xhtml", title="Chapter One")
    chapter_one.content = "<html><body><h1>Chapter One</h1><p>First paragraph here.</p></body></html>"
    book.add_item(chapter_one)
    nav = epub.EpubItem(uid="nav", file_name="Navigation/nav.xhtml", media_type="application/xhtml+xml")
    nav.properties = ["nav"]
    nav.content = (
        '<html><body><nav epub:type="toc"><ol>'
        '<li><a href="../Text/c1.xhtml">Chapter One</a></li>'
        "</ol></nav></body></html>"
    )
    book.add_item(nav)
    book.spine = [front_matter, chapter_one]
    epub.write_epub(path, book)

    result = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")

    assert [chapter.title for chapter in result.chapters] == ["Chapter One"]
    assert any("Skipped:" in warning for warning in result.warnings)
    # Image-only skips are log-only: no text is lost and the images are kept,
    # so they stay out of the import report.
    assert not any("Skipped:" in warning for warning in result.significant_warnings)
    # The insert's image rides to the start of the one kept chapter
    assert result.phrase_groups[0].images_before == ["img-0001.jpg"]
    assert sorted(result.images) == ["img-0001.jpg"]


def write_chapter_epub(path: str, body: str | list[str], images: dict[str, bytes]) -> None:
    """
    A one-chapter EPUB (with a navigation document) whose images are in Images/.
    A list of bodies splits the chapter into that many spine documents, all in
    the one navigation section.
    """
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("chapter-test")
    book.set_title("Chapter Test")
    book.set_language("en")
    for name, data in images.items():
        book.add_item(epub.EpubImage(uid=name, file_name=f"Images/{name}", media_type="image/jpeg", content=data))
    bodies = [body] if isinstance(body, str) else body
    chapters = []
    for index, document_body in enumerate(bodies, start=1):
        chapter = epub.EpubHtml(uid=f"c{index}", file_name=f"Text/c{index}.xhtml", title="Chapter")
        heading = "<h1>Chapter</h1>" if index == 1 else ""
        chapter.content = f"<html><body>{heading}{document_body}</body></html>"
        book.add_item(chapter)
        chapters.append(chapter)
    nav = epub.EpubItem(uid="nav", file_name="Navigation/nav.xhtml", media_type="application/xhtml+xml")
    nav.properties = ["nav"]
    nav.content = (
        '<html><body><nav epub:type="toc"><ol>'
        '<li><a href="../Text/c1.xhtml">Chapter</a></li>'
        "</ol></nav></body></html>"
    )
    book.add_item(nav)
    book.spine = chapters
    epub.write_epub(path, book)


def figure(name: str) -> str:
    return f'<figure><img src="../Images/{name}"/></figure>'


def test_illustration_block_is_a_paragraph_break_but_other_space_breaks_remain(tmp_path: Path) -> None:
    # An image-only block whose image is displayed (an illustration) separates
    # paragraphs with an ordinary paragraph break. Image-only blocks holding a
    # small or reused ornament keep their space break, as does an empty spacer
    # paragraph next to an illustration.
    path = str(tmp_path / "book.epub")
    write_chapter_epub(
        path,
        "".join([
            f"<p>Illustration before.</p>{figure('illus1.jpg')}<p>Illustration after.</p>",
            f"<p>Ornament before.</p>{figure('orn.jpg')}<p>Ornament after.</p>",
            f"<p>Reused one.</p>{figure('reused.jpg')}<p>Reused two.</p>{figure('reused.jpg')}",
            f"<p>Reused three.</p>{figure('reused.jpg')}<p>Reused four.</p>",
            f"<p>Spacer before.</p>{figure('illus2.jpg')}<p>&#160;</p><p>Spacer after.</p>",
        ]),
        {"illus1.jpg": jpeg(), "illus2.jpg": jpeg(), "orn.jpg": jpeg(300, 40), "reused.jpg": jpeg()},
    )

    text = EpubExtractor.extract_import_chapters(path).chapters[0].text

    assert "Illustration before.\n\nIllustration after." in text
    assert "Ornament before.\n\n\nOrnament after." in text
    assert "Reused one.\n\n\nReused two.\n\n\nReused three.\n\n\nReused four." in text
    assert "Spacer before.\n\n\nSpacer after." in text


def test_illustration_block_followed_by_hr_keeps_the_scene_break(tmp_path: Path) -> None:
    # An explicit <hr> scene break after an illustration is independent of the
    # image block, so the break survives
    path = str(tmp_path / "book.epub")
    write_chapter_epub(
        path,
        f"<p>Before the break.</p>{figure('illus.jpg')}<hr/><p>After the break.</p>",
        {"illus.jpg": jpeg()},
    )

    result = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")

    before = next(group for group in result.phrase_groups if "Before the break." in group.text)
    assert before.last_reason == Reason.SPACE_BREAK
    assert before.images_after == ["img-0001.jpg"]


def test_illustration_page_between_documents_is_a_paragraph_break(tmp_path: Path) -> None:
    # A chapter split into several files joins them with a space break, except
    # where the split only exists for a full-page illustration: there it is an
    # ordinary paragraph break, and the image still follows the text before it.
    path = str(tmp_path / "book.epub")
    write_chapter_epub(
        path,
        [
            "<p>Before the page.</p>",
            figure("illus.jpg"),
            "<p>After the page.</p>",
            "<p>After a plain split.</p>",
            figure("orn.jpg"),
            "<p>After an ornament page.</p>",
        ],
        {"illus.jpg": jpeg(), "orn.jpg": jpeg(300, 40)},
    )

    result = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")

    text = "".join(group.text for group in result.phrase_groups)
    assert "Before the page.\n\nAfter the page." in text
    assert "After the page.\n\n\nAfter a plain split." in text
    assert "After a plain split.\n\n\nAfter an ornament page." in text
    before = next(group for group in result.phrase_groups if "Before the page." in group.text)
    assert (before.last_reason, before.images_after) == (Reason.PARAGRAPH, ["img-0001.jpg"])
    # Text on both sides: not an image page of its own
    assert before.image_pages("after") == [0]


@pytest.mark.parametrize(("is_illustration_gap", "opens_with_scene_break", "expected"), [
    (True, False, "\n\n"),
    # A CSS-only scene break opening the next document keeps the space break
    (True, True, "\n\n\n"),
    (False, False, "\n\n\n"),
    (False, True, "\n\n\n"),
])
def test_document_boundary_separator(is_illustration_gap, opens_with_scene_break, expected) -> None:
    assert EpubExtractor.document_boundary_separator(is_illustration_gap, opens_with_scene_break) == expected


def write_toc_epub(path: str, documents: list[tuple[str, str, str | None]], images: dict[str, bytes]) -> None:
    """
    An EPUB whose spine is `documents`: (file stem in Text/, body, TOC title or
    None for no TOC entry). Images are in Images/.
    """
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("toc-test")
    book.set_title("Toc Test")
    book.set_language("en")
    for name, data in images.items():
        book.add_item(epub.EpubImage(uid=name, file_name=f"Images/{name}", media_type="image/jpeg", content=data))
    chapters = []
    toc_items = []
    for stem, body, toc_title in documents:
        chapter = epub.EpubHtml(uid=stem, file_name=f"Text/{stem}.xhtml", title=toc_title or stem)
        chapter.content = f"<html><body>{body}</body></html>"
        book.add_item(chapter)
        chapters.append(chapter)
        if toc_title:
            toc_items.append(f'<li><a href="../Text/{stem}.xhtml">{toc_title}</a></li>')
    nav = epub.EpubItem(uid="nav", file_name="Navigation/nav.xhtml", media_type="application/xhtml+xml")
    nav.properties = ["nav"]
    nav.content = '<html><body><nav epub:type="toc"><ol>' + "".join(toc_items) + "</ol></nav></body></html>"
    book.add_item(nav)
    book.spine = chapters
    epub.write_epub(path, book)


def placements(path: str) -> list[str]:
    """
    Each group's text, with its images: `[before] text [after]`. An image of an
    image page is suffixed with its page ordinal (`img-0001.jpg#1`).
    """
    result = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")
    out = []
    for group in result.phrase_groups:
        def names(position: str) -> str:
            images = group.images_before if position == "before" else group.images_after
            pages = group.image_pages(position)
            return ",".join(f"{name}#{page}" if page else name for name, page in zip(images, pages))
        text = group.text.strip()
        if group.images_before:
            text = f"[{names('before')}] {text}"
        if group.images_after:
            text = f"{text} [{names('after')}]"
        out.append(text)
    return out


OPENING_IMAGES = {"art.jpg": jpeg(), "title.jpg": jpeg()}


def test_opening_spread_page_before_a_title_page_opens_the_next_chapter(tmp_path: Path) -> None:
    # Yen Press chapter openings: an untargeted art page, then the TOC-targeted
    # title page, then the text. The art page belongs before the next chapter,
    # with its title page, not after the previous chapter's text.
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("chapter007", "<p>End of one.</p>", "One"),
        ("chapter008", figure("art.jpg"), None),
        ("chapter008a", figure("title.jpg"), "Two"),
        ("chapter009", "<p>Start of two.</p>", None),
    ], OPENING_IMAGES)

    # Both pages are the chapter's own: inline before its text, not cards
    assert placements(path) == ["End of one.", "[img-0001.jpg,img-0002.jpg] Start of two."]


def test_opening_spread_without_file_name_hints_follows_the_title_page(tmp_path: Path) -> None:
    # File names that say nothing (no leading letters+number) fall back to the
    # structure: a page leading into a text-less title page opens that chapter
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("text_a", "<p>End of one.</p>", "One"),
        ("art_page", figure("art.jpg"), None),
        ("heading_page", figure("title.jpg"), "Two"),
        ("text_b", "<p>Start of two.</p>", None),
    ], OPENING_IMAGES)

    assert placements(path) == ["End of one.", "[img-0001.jpg,img-0002.jpg] Start of two."]


def test_page_named_with_the_previous_chapter_stays_at_its_end(tmp_path: Path) -> None:
    # Torture Princess: an end-of-chapter illustration filed with the previous
    # chapter (chapter001_d after chapter001_c) stays there, though a title page
    # follows it
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("chapter001_c", "<p>End of one.</p>", "One"),
        ("chapter001_d", figure("art.jpg"), None),
        ("chapter002", figure("title.jpg"), "Two"),
        ("chapter002_a", "<p>Start of two.</p>", None),
    ], OPENING_IMAGES)

    assert placements(path) == ["End of one. [img-0001.jpg]", "[img-0002.jpg] Start of two."]


def test_page_before_a_chapter_starting_with_text_stays_at_the_previous_end(tmp_path: Path) -> None:
    # Without a title page or a file-name hint, reading order decides: an
    # illustration page before a chapter whose TOC entry is its text (eg a
    # J-Novel insert) closes the previous chapter
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("chapter20", "<p>End of one.</p>", "One"),
        ("insert8", figure("art.jpg"), None),
        ("chapter21", "<p>Start of two.</p>", "Two"),
    ], {"art.jpg": jpeg()})

    assert placements(path) == ["End of one. [img-0001.jpg]", "Start of two."]


def test_page_before_a_back_matter_title_page_stays_at_the_previous_end(tmp_path: Path) -> None:
    # Silent Witch: closing pages ("to be continued", a character card) before a
    # back-matter title page (a character gallery, an afterword) close the story,
    # so the opening-spread rule doesn't apply to back matter
    path = str(tmp_path / "book.epub")
    back_matter = '<section epub:type="backmatter appendix">{}</section>'
    write_toc_epub(path, [
        ("story_end", "<p>End of the story.</p>", "Last Chapter"),
        ("closing_page", back_matter.format(figure("art.jpg")), None),
        ("gallery_heading", back_matter.format(figure("title.jpg")), "Characters So Far"),
        ("gallery_text", back_matter.format("<p>Monica Everett.</p>"), None),
    ], OPENING_IMAGES)

    assert placements(path) == ["End of the story. [img-0001.jpg]", "[img-0002.jpg] Monica Everett."]


def test_front_matter_page_between_chapters_opens_the_next(tmp_path: Path) -> None:
    # Silent Witch: a volume title card (typed front matter) after a cold-open
    # prologue, before Chapter 1 whose TOC entry is its text. Front matter
    # precedes what it introduces, so it opens Chapter 1.
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("chapter001", '<section epub:type="bodymatter chapter"><p>End of the prologue.</p></section>', "Prologue"),
        ("preface001", '<section epub:type="frontmatter preface">' + figure("art.jpg") + "</section>", None),
        ("chapter002", '<section epub:type="bodymatter chapter"><p>Start of one.</p></section>', "Chapter 1"),
    ], {"art.jpg": jpeg()})

    assert placements(path) == ["End of the prologue.", "[img-0001.jpg] Start of one."]


def test_front_matter_page_before_back_matter_stays_at_the_previous_end(tmp_path: Path) -> None:
    # Tanya the Evil vol. 14: bonus inserts after the afterword carry a copied
    # "frontmatter titlepage" type; before back matter, reading order decides
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("appendix001", '<section epub:type="backmatter appendix"><p>Until next time!</p></section>', "Afterword"),
        ("insert003", '<section epub:type="frontmatter titlepage">' + figure("art.jpg") + "</section>", None),
        ("newsletter", '<section epub:type="backmatter appendix"><p>Sign up.</p></section>', "Newsletter"),
    ], {"art.jpg": jpeg()})

    assert placements(path) == ["Until next time! [img-0001.jpg]", "Sign up."]


def test_title_page_mislabelled_as_back_matter_still_opens_a_chapter(tmp_path: Path) -> None:
    # Eminence in Shadow vol. 2 marks its chapter title pages as back matter (a
    # copied template); the chapter text after them is body matter, and that is
    # what decides
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("chapter005", '<section epub:type="bodymatter chapter"><p>End of one.</p></section>', "One"),
        ("art_page", '<section epub:type="bodymatter chapter">' + figure("art.jpg") + "</section>", None),
        ("ch1", '<section epub:type="backmatter appendix">' + figure("title.jpg") + "</section>", "Two"),
        ("chapter007", '<section epub:type="bodymatter chapter"><p>Start of two.</p></section>', None),
    ], OPENING_IMAGES)

    assert placements(path) == ["End of one.", "[img-0001.jpg,img-0002.jpg] Start of two."]


def test_image_only_sections_without_text_are_separate_pages(tmp_path: Path) -> None:
    # Image-only documents that belong to no section with text are one card
    # each, in reading order: a page before the first TOC target, a text-less
    # TOC section's documents (a two-image document is one card), and a
    # non-reading TOC section ("Title Page"). The chapter's own title page
    # (its TOC target) stays inline before its text.
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("cover", figure("c.jpg"), None),
        ("insert1", figure("i1.jpg"), "Color Inserts"),
        ("insert2", figure("i2.jpg") + figure("i3.jpg"), None),
        ("titlepage", figure("tp.jpg"), "Title Page"),
        ("opener1", figure("t.jpg"), "One"),
        ("text1", "<p>Start of one.</p>", None),
    ], {name: jpeg() for name in ("c.jpg", "i1.jpg", "i2.jpg", "i3.jpg", "tp.jpg", "t.jpg")})

    assert placements(path) == [
        "[img-0001.jpg#1,img-0002.jpg#2,img-0003.jpg#3,img-0004.jpg#3,img-0005.jpg#4,img-0006.jpg] Start of one.",
    ]


def test_pages_trailing_the_last_text_stay_among_it(tmp_path: Path) -> None:
    # Pages after the book's last text, with no TOC entry, are illustrations
    # of its last scene: they stay among the text like an illustration page
    # between two text parts (Witch and Mercenary vol. 3 ends Chapter 1 this
    # way, before Chapter 2's TOC target)
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("text1", "<p>Start of one.</p>", "One"),
        ("illus", figure("mid.jpg"), None),
        ("text2", "<p>End of one.</p>", None),
        ("after", figure("a.jpg"), None),
    ], {name: jpeg() for name in ("mid.jpg", "a.jpg")})

    assert placements(path) == ["Start of one. [img-0001.jpg]", "End of one. [img-0002.jpg]"]


def test_text_less_toc_section_at_the_end_closes_the_book(tmp_path: Path) -> None:
    # A text-less TOC section after the last text (eg Grimgar's "Premium Bonus
    # Illustrations") gets cards of its own, after any images among the text
    path = str(tmp_path / "book.epub")
    write_toc_epub(path, [
        ("text1", "<p>End of one.</p>" + figure("in.jpg"), "One"),
        ("gallery1", figure("g1.jpg"), "Bonus Illustrations"),
        ("gallery2", figure("g2.jpg"), None),
    ], {name: jpeg() for name in ("in.jpg", "g1.jpg", "g2.jpg")})

    assert placements(path) == ["End of one. [img-0001.jpg,img-0002.jpg#1,img-0003.jpg#2]"]


def test_merge_image_pages_joins_adjacent_pages_of_one_document() -> None:
    # Text-less slices of one document (split by TOC fragments) are one page
    pages = EpubExtractor.merge_image_pages([
        EpubImagePage("a", [EpubImageAnchor("1", 0)]),
        EpubImagePage("a", [EpubImageAnchor("2", 0)]),
        EpubImagePage("b", [EpubImageAnchor("3", 0)]),
        EpubImagePage("a", [EpubImageAnchor("4", 0)]),
    ])
    assert page_paths(pages) == [("a", ["1", "2"]), ("b", ["3"]), ("a", ["4"])]


@pytest.mark.parametrize(("html", "expected"), [
    ('<body><section epub:type="backmatter appendix" id="a">x</section></body>', True),
    ('<body epub:type="backmatter">x</body>', True),
    ('<body><section epub:type="bodymatter chapter">x</section></body>', False),
    ('<body><p>No types at all.</p></body>', False),
])
def test_is_back_matter_document(html, expected) -> None:
    assert EpubExtractor.is_back_matter_document(html) is expected


@pytest.mark.parametrize(("href", "expected"), [
    ("Text/chapter008a.xhtml", "chapter008"),
    ("chapter001_c1.xhtml", "chapter001"),
    ("OEBPS/Text/Section0001_0005.xhtml", "section0001"),
    ("text/part0018_split_001.html", "part0018"),
    ("index_split_003.html", None),
    ("xhtml/006_map.xhtml", None),
    ("Text/insert.xhtml", None),
])
def test_file_name_stem(href, expected) -> None:
    assert EpubExtractor.file_name_stem(href) == expected


@pytest.mark.parametrize(("page", "previous", "target", "title_page", "back_matter", "front_matter", "expected"), [
    # File names decide when they match exactly one side
    ("chapter008.xhtml", "chapter007.xhtml", "chapter008a.xhtml", False, False, False, "next"),
    ("chapter001_d.xhtml", "chapter001_c.xhtml", "chapter002.xhtml", True, False, False, "previous"),
    # Otherwise the structure: a title page next means an opening spread...
    ("art.xhtml", "a.xhtml", "b.xhtml", True, False, False, "next"),
    ("art.xhtml", "a.xhtml", "b.xhtml", False, False, False, "previous"),
    # ...as does a front-matter page...
    ("preface001.xhtml", "chapter001.xhtml", "chapter002.xhtml", False, False, True, "next"),
    # ...unless the next section is back matter
    ("appendix001.xhtml", "chapter030.xhtml", "appendix003.xhtml", True, True, False, "previous"),
    ("insert003.xhtml", "appendix001.xhtml", "newsletter.xhtml", False, True, True, "previous"),
    # A name matching both sides says nothing either
    ("part0018_split_001.html", "part0018_split_000.html", "part0018_split_002.html", False, False, False, "previous"),
])
def test_opening_page_side(page, previous, target, title_page, back_matter, front_matter, expected) -> None:
    assert EpubExtractor.opening_page_side(page, previous, target, title_page, back_matter, front_matter) == expected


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


def test_reapply_keeps_external_image_references(tmp_path: Path) -> None:
    # References another tool added (eg manga panels) survive re-apply next to
    # the text; stale EPUB references are replaced as before
    path = str(tmp_path / "book.epub")
    write_image_epub(path)
    imported = EpubExtractor.import_epub(path, 40, SegmentationStrategy.SENTENCE_PLUS, "en")
    sections_groups = [list(imported.phrase_groups[:3]), list(imported.phrase_groups[3:])]
    book = Book(sections=[
        BookSection(groups, title=title) for groups, title in zip(sections_groups, ["Chapter One", "Chapter Two"])
    ])
    groups = book.phrase_groups
    expected_epub_before = list(groups[0].images_before)
    expected_epub_pages = groups[0].image_pages("before")
    expected_after = list(groups[4].images_after)
    expected_after_pages = groups[4].image_pages("after")
    for group_ in groups:
        group_.images_before, group_.images_before_pages = [], []
        group_.images_after, group_.images_after_pages = [], []
    groups[0].images_before = ["img-0009.jpg", "manga-c001-p003-01.png"]
    groups[0].images_before_pages = [1, 0]
    groups[1].images_before = ["manga-c001-p003-02.png", "manga-c001-p004-01.png"]
    groups[4].images_after = ["manga-c002-p001-full.png", "img-0004.jpg"]

    result = reapply_epub_formatting(book, path)

    assert not isinstance(result, str)
    assert groups[0].images_before == [*expected_epub_before, "manga-c001-p003-01.png"]
    assert groups[0].image_pages("before") == [*expected_epub_pages, 0]
    assert groups[1].images_before == ["manga-c001-p003-02.png", "manga-c001-p004-01.png"]
    assert groups[1].images_before_pages == []
    assert expected_after == ["img-0004.jpg"]
    assert groups[4].images_after == ["manga-c002-p001-full.png", *expected_after]
    assert groups[4].image_pages("after") == [0, *expected_after_pages]
    assert result.num_images == 4
    assert result.num_external_images == 4
    assert result.external_image_names == {
        "manga-c001-p003-01.png", "manga-c001-p003-02.png", "manga-c001-p004-01.png", "manga-c002-p001-full.png",
    }


@pytest.mark.parametrize("name, expected", [
    ("img-0001.jpg", True),
    ("img-0042.webp", True),
    ("img-12345.png", True),
    ("img-0001", True),
    ("img-001.jpg", False),
    ("manga-c001-p003-01.png", False),
    ("cover.jpg", False),
    ("my-img-0001.jpg", False),
])
def test_is_epub_image_file_name(name: str, expected: bool) -> None:
    assert is_epub_image_file_name(name) == expected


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


def test_replace_project_images_keeps_listed_files(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "img-0009.jpg").write_bytes(b"old")
    (images_dir / "manga-a.png").write_bytes(b"kept")
    (images_dir / "manga-b.png").write_bytes(b"unreferenced")
    assert replace_project_images(str(tmp_path), {"img-0001.jpg": b"new"}, keep={"manga-a.png"}) == ""
    assert sorted(os.listdir(images_dir)) == ["img-0001.jpg", "manga-a.png"]
    assert (images_dir / "manga-a.png").read_bytes() == b"kept"


def test_replace_project_images_removes_stale_files(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "img-0009.jpg").write_bytes(b"old")
    assert replace_project_images(str(tmp_path), {"img-0001.jpg": b"new"}) == ""
    assert sorted(os.listdir(images_dir)) == ["img-0001.jpg"]
    assert replace_project_images(str(tmp_path), {}) == ""
    assert os.listdir(images_dir) == []
