# EPUB Display Images

## Purpose

Many EPUBs put full-size images in the body text: the cover, color insert pages, and
illustrations between paragraphs (Japanese light novels are the typical case). The app
extracts these images at EPUB import, keeps them with the project's book data, embeds
them in exported ABR files, and the browser player shows them at their position in the
text.

Images are **display-only**, with the same contract as the
[display formatting layer](text-formatting-layer.md), which was the implementation
template:

- they never affect TTS text, phrase-group indices, generated audio identity,
  validation, bookmarks or player position identity
  ([browser-player-identity.md](browser-player-identity.md));
- the Python app carries image references along but never uses them to make decisions;
- the browser player is their only consumer, via ABR metadata.

One exception at import: whether an image is an illustration decides whether the
paragraphs around it are separated by a scene break or an ordinary paragraph break
([Illustrations and space breaks](#illustrations-and-space-breaks)). This is a
segmentation decision made once from the EPUB, not a dependency on the stored image
references; changing or removing references later never changes text or audio.

## Data model

Two optional properties on `PhraseGroup`
([phrase.py](../tts_audiobook_tool/app_types/phrase.py)), following the `is_dialog` /
`Phrase.fmt` pattern:

- `images_before: list[str]`: images shown before the group's text
- `images_after: list[str]`: images shown after the group's text

Values are file names in the project's `images/` subdirectory (`PROJECT_IMAGES_SUBDIR`
in `constants.py`). Lists keep document order. They are written to `project.json` only
when non-empty, and malformed values are dropped on load.

Two parallel lists mark which of those images are [image pages](#image-pages):

- `images_before_pages: list[int]` / `images_after_pages: list[int]`: the image page
  ordinal of each entry of `images_before` / `images_after`. 0 is an image among the
  text, n ≥ 1 an image of image page n; adjacent entries with one ordinal are one page.

They are written only when an entry is a page, and read through
`PhraseGroup.image_pages(position)`. A list that doesn't line up with its image list
(wrong length, non-ordinal values, or image entries dropped on load) reads as all 0, so
those images render among the text as before. Older builds ignore the keys and drop
them on re-save, with the same result; re-apply restores them.

### Why "before" and "after"

Between groups G-1 and G in one section, "after G-1" and "before G" render in the same
place. The choice matters only at boundaries:

- **section boundaries:** each section is a separate text block in the browser, and
  section navigation jumps to the section's first leaf;
- **book start and end:** one side has no group to attach to;
- **the section-break divider (`<hr>`):** which side of it the image is on.

A typical light-novel layout (as in
`test_import_epub_uses_navigation_sections_across_text_and_image_spine_documents`):

```
[nav: Chapter 1] → title-illustration page → text → mid-chapter illustration page → text
[nav: Chapter 2] → title-illustration page → text …
```

A chapter-title illustration has no preceding group in its section, so it needs
"before". An illustration at the end of a chapter has no following group in its
section, so it needs "after". With a single property, one of them would end up in the
wrong chapter.

### Rejected alternative: image-only pseudo groups

Group indices are tied to generated audio (see the empty-group note in
`phrase_groups_from_json_list`). Inserting image-only groups would shift segment
identity, and generation, validation, word counts, voice assignment and the editor
would all have to skip them.

## Project storage

- Files are named `img-NNNN.<ext>` in book order. One EPUB resource used several times
  is one file referenced several times.
- Bytes are extracted into `images/` at import. Export therefore doesn't depend on
  `project_text.epub`, and users can swap files by hand.
- Native dimensions are not stored. Export reads them from the files with Pillow.
- The text menu writes the files with `replace_project_images` after the project has
  been saved. Plain-text imports clear the directory.
- New projects made from the current project or from an ABR file copy the referenced
  image files along with the text (`ProjectTransferUtil.transfer_project_images`). The
  references come from the copied `project_text.json`, so files are copied after the
  new project has loaded it. Missing files are reported, not fatal; re-applying from
  the EPUB restores them. The image bytes embedded in an ABR file are not used.

## Text editor edits

`TextEditSession` ([text_edit_session.py](../tts_audiobook_tool/text_ops/text_edit_session.py))
handles references as follows:

| Operation | References |
|---|---|
| Edit a line's text | kept on the re-created group (both lists, with their page ordinals) |
| Split a line | `images_before` go to the left part, `images_after` to the right part, so images stay at their text position; page ordinals go with their lists |
| Delete lines or a section | deleted with the groups, silently; not moved to neighboring groups |

The editor has no merge operation. Re-applying from the EPUB restores deleted
references. A later option is a confirmation dialog when a deletion includes
illustrations, or moving the references to the nearest surviving group.

## Extraction

Images are recorded during the DOM walk as anchors in the extractor's append-only piece
list, like navigation anchors and style masks, then attached to groups after
segmentation, outside the segmenter, grouper and dialog segmenter.

`BeautifulSoupEpubChapterTextExtractor.append_node_text`
([epub_extractor.py](../tts_audiobook_tool/text_ops/epub_extractor.py)) records each
block-level image:

- `<img src>`
- SVG-wrapped images, `<svg><image xlink:href|href=…/></svg>`, common for full-page
  illustrations in Japanese EPUBs. `img` and `svg` stay in `SKIP_TAGS`, so they still
  contribute no text.

`resolve_image_sources` resolves the source relative to the referencing document.
External and data URLs are dropped.

Each image becomes an `EpubImageAnchor(path, word_offset)`, where `word_offset` is the
number of words of the containing text before the image. Offsets are carried through
slicing (`make_text_slices`) and section assembly (`assemble_navigation_text_chapters`,
spine fallback).

### Exclusions

- **Gaiji** (small glyph images inside a text run) are ignored (`is_inline_image`): an
  image with a `gaiji` class, or whose nearest non-inline ancestor directly contains
  readable text. A caption in a separate block does not count.
- Images in sections dropped by `EpubSectionSkipDetector` (copyright, ads, TOC) are
  never extracted, which drops publisher logos and ad thumbnails. One exception: an
  image-only skipped section — a document whose whole body is images, eg a J-Novel
  Club `frontmatterN` color insert — is kept with its text suppressed
  (`EpubSourceChapter.suppress_text`), so its images survive through the carry-over
  below instead of being lost with the section. Text-bearing skipped sections are
  dropped as before. The cover is handled separately (see below).

### Illustrations and space breaks

Two EPUB structures normally produce `Reason.SPACE_BREAK` (three line breaks in the
text): a scene break, with its longer pause, optional break sound effect and player
section divider ([epub-import-flow.md](epub-import-flow.md)). Both also occur around
illustrations, which are not scene breaks. The rule for both: **an illustration
separates paragraphs with an ordinary paragraph break**. The image itself separates
them on screen. Anything that is not a displayed illustration keeps the space break.

"Displayed" means the image will be shown at that spot: readable, not decorative (an
ornament: smaller dimension under 200 px unless it sits mid-text, or one resource
reused 3+ times), and not the cover (which is placed at the start of the book instead).
See [Placement and filtering](#placement-and-filtering).

#### Image-only blocks (within a document)

A block element with no text (`<p>&nbsp;</p>`, an empty `<div>`, a `<figure>` holding
only an image) ends with three line breaks: a spacer. That rule exists for spacers and
ornament images, which do mark scene breaks. An image-only block whose images are all
displayed gets two line breaks instead
(`BeautifulSoupEpubChapterTextExtractor.has_only_display_images`).

| Image-only block | Break |
|---|---|
| Every image is displayed (an illustration) | paragraph |
| A decorative image (ornament) | space break |
| An image that won't be shown (unreadable, SVG file, external, the cover) | space break |
| A mix of an illustration and any of the above | space break |
| No image (empty spacer) | space break |

#### Illustration pages (between documents)

When one navigation section spans several spine documents, their texts are joined with
three line breaks (`EpubExtractor.document_boundary_separator`): a file split inside a
chapter often marks a scene change. Print-derived EPUBs, light novels especially, also
give each full-page illustration its own document, splitting the chapter's text around
it, often mid-conversation:

```
chapter1.xhtml    …“Sorry, I got some in my eye,” I said weakly.
chapter1-1.xhtml  <figure><img src="pg49.jpg"/></figure>        ← illustration page
chapter1-2.xhtml  “It’s fine. Do my back next.” …
```

That split is an artifact of the illustration's page, so the boundary is a paragraph
break when only illustration pages lie between the two texts.

| Between two text documents of one section | Break |
|---|---|
| Only text-less documents (or text-less slices) whose images are all displayed | paragraph |
| Nothing (a plain file split) | space break |
| A page with an ornament or an image that won't be shown | space break |
| A text-less document without images | space break |
| Illustration pages, but the next document opens with a CSS scene-break paragraph | space break |

Only text-less documents count. An illustration inside a text document, at its end or
start, leaves the file boundary next to it a space break.

#### What stays a space break

Other scene-break signals don't depend on the image and are unaffected:

- `<hr>` (`* * *`) and ornament text, anywhere, including at the start of the document
  after an illustration page;
- an empty spacer paragraph next to a figure (block boundaries are append-only, so a
  nested or adjacent spacer keeps its three line breaks);
- CSS scene-break classes (`starts_after_scene_break`). One of these on the first
  paragraph of a document has no earlier text in its document to break from, so the
  extractor reports it (`EpubTextExtractionResult.opens_with_scene_break`), and the
  boundary before that document stays a space break even after an illustration page.
  Before this rule the file boundary's own space break covered that case.

What changes meaning is a scene change marked by nothing but an illustration, or by
nothing but the file split around an illustration page. The markup can't tell these
apart from mid-scene illustrations, which are far more common, so they become paragraph
breaks. In two sample books, every affected break was mid-scene: 47 inline figures in
*Through the Looking-Glass* (Standard Ebooks) and 7 illustration pages in *The Kept
Man of the Princess Knight* vol. 1.

#### Implementation

The extractor learns which images are displayed through
`EpubSourceChapter.is_display_image`, set by `EpubExtractor.extract_import_chapters`
from `make_display_image_predicate`. It decides the same way as `assign_epub_images`
(shared `is_decorative_image`, same cover rule). The reuse count and the mid-text
images (see [small content images](#small-content-images)) come from
`scan_image_references`, a first pass over every spine document that has an
`<img>` / `<image>`. It counts at least as many references as `assign_epub_images` does
(which counts kept sections only), so any disagreement keeps the space break: an
image can be shown while its break stays a scene break (the earlier behavior), never
lose both. Both use the same mid-text set. When the EPUB's images can't be read (eg
tests that stub `load_source_chapters`), `is_display_image` is unset and both rules fall
back to the space break. The same library instance and scan are then reused for
placement (`EpubChapterExtraction.image_library`, `.image_references`).

`assemble_navigation_text_chapters` tracks what lies between consecutive text parts
(images of text-less slices, and text-less documents without images) and picks each
boundary's separator; the display-formatting text is joined with the same separators.
The spine fallback (no usable navigation) makes one section per document, so it has
no such boundaries.

#### Effect on projects

These rules change text (whitespace and the group's last reason), so they apply only to
new imports. Re-apply aligns words and never changes text. Projects imported earlier
keep their space breaks until re-imported, and generated audio of the affected groups
needs regenerating after a re-import. The browser player spaces a divider next to an
image the same as one between paragraphs ([Rendering](#rendering)), so the remaining
space breaks look right either way.

### Images of dropped sections

Image-only spine documents (cover pages, color inserts, illustration pages), empty
navigation sections and non-vocalizable sections produce no text, but their images are
kept. They become [image pages](#image-pages), one per source document, that open the
next kept section, or close the last section when none follows
(`EpubExtractor.keep_chapters_carrying_images`). Without navigation (spine fallback),
image-only documents after the book's last text instead stay among its images, like
any page that trails a chapter's text. A dropped section that spans several
documents is split by `EpubImageAnchor.source_href`, and its own opening and closing
pages move with it. Image-only sections skipped by
`EpubSectionSkipDetector` join them: `EpubExtractor.record_section_skip` keeps them
with `suppress_text` set instead of dropping them whole, so a skipped color insert
survives where a skipped copyright page's logo does not. Dropping text-less sections
means "Color Illustrations"-style TOC entries don't appear in section navigation,
while their images still display.

### Image pages at section edges

A text-less image page (a spine document with images and no text) next to a section
boundary must go to one side: the end of the previous section (`images_after` of its
last group) or the start of the next (`images_before` of its first), among that
section's text images either way. Only pages of TOC sections with no text get
[image page](#image-pages) cards. The table of contents decides most cases.
`assemble_navigation_text_chapters` resolves the rest:

| Image page | Placed |
|---|---|
| Is the TOC target of the next section, or between that target and its first text | start of that section |
| Belongs to a TOC section with no text ("Insert", "Color Illustrations") | card before the next kept section ([above](#images-of-dropped-sections)); with no text after it, card after the last section |
| Has no TOC entry, after the previous section's text and before the next section's TOC target | `EpubExtractor.opening_page_side`, below |
| Has no TOC entry, after the book's last text | end of the last section |
| Has no TOC entry, inside one section | among the text, after the text before it ([paragraph break](#illustration-pages-between-documents)) |

For a page with no TOC entry at a boundary, `opening_page_side` decides, best effort:

1. **File names**, when they group the page with exactly one side
   (`file_name_stem`, a name's leading letters and number). `chapter008.xhtml` before
   the target `chapter008a.xhtml` opens the next chapter; `chapter001_d.xhtml` after
   `chapter001_c.xhtml` closes the previous one, even though a title page follows.
   Names that don't start that way (`index_split_003.html`) or match both sides
   (`part0018_split_001.html`) say nothing.
2. **Opens the next section** when, and only when, that section is not EPUB 3 back
   matter (`is_back_matter_from`: the first document with text from the target on
   has `epub:type="backmatter"` on its body or a section), and either:
   - **Front matter:** the page itself is typed as front matter
     (`is_front_matter_document`), which precedes what it introduces, eg a volume
     title card after a cold-open prologue; or
   - **Opening spread:** the page leads into a text-less title page (the TOC target
     has no text, like a "Chapter 2" title image).

   For the back-matter check, the text decides, not the title page: Eminence in Shadow
   vol. 2 marks its chapter title pages as back matter (a copied template), while its
   chapter text is body matter.
3. **Otherwise** the end of the previous section, where reading order puts it.

Several consecutive pages are decided as a run that keeps reading order
(`take_opening_pages`): the pages moved to the next section are the longest run ending
at its target, so a page can't open the next chapter while a later one closes the
previous one. Moved images keep their order, ahead of the title page's own images.

Why these rules, from a survey of 97 EPUBs (388 images from image pages at section
edges):

- **Opening spreads** are the case they fix. Yen Press light novels open each chapter
  with two pages, a series-title art page and then the TOC-targeted "Chapter N" title
  page, before the text. With the TOC pointing at the second page, the first one used
  to land at the end of the previous chapter, splitting the spread across the
  section boundary. 51 placements moved (Eminence in Shadow, Secrets of the Silent
  Witch, Tanya the Evil, The Narrator's title pages); nothing else changed.
- **File names come first** because the same publisher also has the opposite case:
  Torture Princess files an end-of-chapter illustration and a character profile card
  (`chapter001_c1`, `chapter001_d`) with chapter 1, before chapter 2's title page.
  On structure alone they look like an opening spread.
- **Back matter is excluded** because pages before a back-matter title page are as
  often story closers: Silent Witch vol. 6 ends with a closing character card and a
  "To be continued" page, then the "Characters So Far" gallery's title page. The
  exclusion also keeps one real opening spread (Eminence vol. 4's Epilogue, marked as
  back matter) at the end of the previous chapter; at back matter the evidence is
  mixed, so reading order decides.
- **Front-matter pages** open what follows. Secrets of the Silent Witch vols. 5 and 6
  put a volume title card (series logo, volume number and an epigraph quoting a later
  chapter) after a cold-open Prologue, typed `frontmatter preface`. Both now open
  Chapter 1 rather than trailing the Prologue; an A/B import of 97 books changed only
  these 2 placements. The back-matter guard matters here too: Tanya the Evil vol. 14's
  bonus inserts after the afterword carry a copied `frontmatter titlepage` type, and
  would otherwise have opened the publisher's newsletter page. (The Blacktongue
  Thief's front-matter figure page, after a text-less "Map" TOC section, was already
  carried to the start of Chapter 1 by the dropped-section rule.)
- **No other rule for a page before a chapter that starts with its text.** J-Novel
  inserts and similar pages there were end-of-chapter scenes, and checked character
  pages showed characters from the previous chapter, so reading order is right.

A wrong guess costs little: the image is in the same spot on screen, only in the
other section's text block (and section navigation reveals images only at a section's
start). Placement is display data, so re-apply recomputes it for existing projects
without changing text or audio.

## Image pages

Images of pages that have no text are shown by the browser player in **cards of their
own**, `<section class="textHolder textHolderStandalone">` blocks styled like a
section's text block, even though in project and ABR terms they form no section. A run
of consecutive image pages shares one card. This
is a display-only workaround for the `Book` model having no place for content that
isn't spoken ([why](#why-not-image-only-sections)).

**An image page** is an EPUB source document that, after the importer's text filtering,
has no text and at least one image that passes the display filters (not decorative,
readable). "Text filtering" is what import drops anyway: a document without extracted
text, a section without vocalizable text (checked per assembled section, so an
ornament-only document inside a chapter still counts as text), or an image-only section
the skip detector drops (`suppress_text`). One document is one page, however many
images it holds; a page whose images are all filtered out is dropped. Text-less slices
of one document (a TOC target inside a file) merge into one page. The data keeps page
boundaries (page ordinals); the player puts each run of pages at a section edge into
one card, since on a vertical scroll consecutive pages (one image each in the light
novels surveyed: 163 image-only documents in 8 volumes from Yen Press, J-Novel Club and
Seven Seas, none with two images) read as one run.

**Rule:** an image page goes into a card only when it belongs to no section that has
text: a page before the book's first TOC target, or a page of a TOC section with no
text ("Cover", "Color Gallery", "Characters", the book's title page, a bonus gallery).
A section's own image-only pages stay among its text, as before: its title page (the
TOC target, eg Agents of the Four Seasons' "CHAPTER 1" image page), the other half of
an opening spread, and pages trailing its text, which are usually illustrations of its
last scene (Witch and Mercenary vol. 3 ends Chapter 1 with one, filed as
"Chapter 1 … image").

| Image source | Result |
|---|---|
| Illustration page between two text parts of one section | among the text, as before |
| Image-only block inside a document that has text, or an image at its top or bottom | among the text (not an image page) |
| A section's title page: its TOC target, or text-less documents between it and the section's first text; an opening spread page `opening_page_side` moves to it | among the text, at the section's start, as before |
| Page trailing a section's text with no TOC entry: pages `opening_page_side` keeps with the previous section, pages after the book's last text | among the text, at the section's end, as before |
| Pages before the book's first TOC target (eg an untargeted cover page); pages of text-less TOC sections, including those the skip detector judges non-reading ("Cover", "Title Page") | one card before the next section's block |
| Text-less TOC sections with no text after them (eg a bonus illustration gallery at the end of the book), and non-vocalizable sections dropped there | one card after the last section's block |

Without usable navigation (spine fallback), each document is its own section, so every
image-only document before a section's text goes into a card. A text-less TOC target
whose file name or title contains a non-reading term (eg `title`, `cover`) counts as a
non-reading section, so a chapter title page named like `chapter2_title.xhtml` goes
into a card (and its TOC title is lost, as before).

The detected **cover** is always the book's first image page (page 1 of the first
group's `images_before`), and the player gives the book's first image page a card of
its own, so the cover is never merged with the inserts after it. Without a detected
cover, the first image page is normally the cover page in the reading order.

### Extraction

`EpubTextChapter.opening_pages` / `closing_pages` (`list[EpubImagePage]`) carry a
chapter's image pages, separate from `images` (the images among its text), so
`place_anchors` never sees them. They are filled:

- in `assemble_navigation_text_chapters`: text-less slices before a chapter's first
  text are held as the current navigation section's pages (`section_pages`); its first
  text puts them in its `images` at offset 0, while a next target superseding the
  still-empty section (or the non-reading-section reset) makes them `opening_pages`,
  as are text-less slices before any target. `take_opening_pages` moves trailing pages
  to the next section's pages; the rest stay in the flushed chapter's `images`, as do
  pages after the book's last text. Opening pages with no text after them close the
  last chapter;
- in `keep_chapters_carrying_images`: a dropped chapter's opening pages, its `images`
  split into one page per `source_href`, and its closing pages, open the next kept
  chapter or close the last one (in the spine fallback, `trailing_pages_inline` puts
  those at the book's end among the last chapter's images instead).

Text, styled text and separators are unchanged by this routing: the gap state that
decides [illustration paragraph breaks](#illustration-pages-between-documents) reads the
slices' images directly.

### Placement

`assign_epub_images` appends each page's displayable images to the section's first
group's `images_before` (opening pages, ahead of any images among the text) or its last
group's `images_after` (closing pages, after them), with consecutive ordinals per list
in `images_before_pages` / `images_after_pages`. Page images count towards
decorative-by-reuse like any other reference. Files are numbered in display order:
cover, then per section its opening pages, images among the text, closing pages.

### ABR and player

Overlay entries of page images carry an optional `page` (see
[ABR export](#abr-export)). `BookText._populateText` takes the leading run of `page`
entries of a section's first entry's "before" images, and the trailing run of its last
entry's "after" images, and renders each run as one card before or after the
section's block (`_takeEdgeImagePageRun`). Page boundaries within a run (the `page`
values) are not rendered, except that the book's first page (the cover) is split off
into a card of its own (`_splitFirstImagePage`). Cards carry `data-opens-section` /
`data-closes-section`, hold no spans and have no `data-section-index`, so clicks,
highlighting and seeking ignore them. `page` entries anywhere else (third-party data,
or a file whose `sections` fall back to a single block) render among the text, as do
all entries of files without `page`. Older players ignore `page` and show the images
inside the section's block.

### Why not image-only sections

A model that holds content that isn't spoken is the proper fix, and was deferred:

- **Image-only phrase groups** shift group indices, which name generated audio files
  and are user-visible line numbers, generate ranges, validation and bookmark keys (see
  [Rejected alternative](#rejected-alternative-image-only-pseudo-groups)).
- **Image-only sections without groups** keep indices but break the rule that a section
  is a non-empty group range (section start indices, break sounds, M4B chapters, editor
  pruning, the import commit path, ABR `sections`). Older players treat an empty
  section range as malformed and collapse the book into one block, so it needs an ABR
  version bump.
- **The extraction rules are needed either way**; only the presentation layer would be
  replaced. Placement is recomputed by re-apply, so a later structural model needs one
  re-apply per project, not a migration.

Revisit when a second "shown but not spoken" need appears, such as navigable image
sections or displayed-but-unread text.

## Placement and filtering

[epub_images.py](../tts_audiobook_tool/text_ops/epub_images.py) places anchors on groups
(`place_anchors`):

1. **default:** after the group holding the last preceding word → `images_after`
2. **no preceding word in the section** (eg a chapter-title illustration page) →
   `images_before` of the section's first group
3. **end sentinel** → `images_after` of the section's last group

Images at the same anchor keep document order. When the words differ from the EPUB
(re-apply after edits), they are aligned with difflib, as for formatting, and the
nearest preceding matched word is used.

`assign_epub_images` then:

- drops **decorative** images: smaller native dimension below
  `DECORATIVE_MAX_MIN_DIMENSION` (200 px; ornaments such as 66×146 or 1276×48) unless
  it is a [small content image](#small-content-images), or a resource referenced at
  least `DECORATIVE_MIN_REFERENCE_COUNT` (3) times (a reused scene-break ornament);
- drops images Pillow can't read or that aren't JPEG/PNG/GIF/WebP (eg SVG files);
- places the **cover** first in `images_before` of the book's first group, once, as
  image page 1 (a card of its own), removing other references to it. The cover is exempt
  from the decorative filter;
- places [image pages](#placement) at the section edges.

### Small content images

Some real content is smaller than 200 px: a diagram, or a figure of mirrored text (eg the
*Jabberwocky* verse in *Through the Looking-Glass*, 400×162). Pixel statistics (entropy,
colour count, edge density) don't tell these from ornaments, but position does. Content
sits in running prose. Chapter-heading art, part banners and ornaments sit at the start
or end of a document, and logos, social icons and author photos sit in short front or
back matter.

So a small image is displayed anyway (`is_small_content_image`) when all of these hold:

- its smaller dimension is at least `SMALL_CONTENT_MIN_DIMENSION` (100 px). Tinier
  mid-text images are scene-break rules, word glyphs (eg an alien script) and icons;
- it is referenced fewer than 3 times (the reuse rule still applies);
- one of its references is **mid-text**: at least `SMALL_CONTENT_MIN_WORDS` (50) words
  of its document's text on each side;
- that reference's `alt` text doesn't name a heading (`part`, `chapter`, `book`, `act`,
  `prologue`, `epilogue`, `interlude`). A book whose parts share one document has its
  part banners mid-text.

`scan_image_references` finds the mid-text images (`EpubImageReferences.mid_text`).
Words are counted per document (XHTML file), not per section, so the extractor and
`assign_epub_images` decide alike. Each image displayed this way is logged once at
debug level.

On a 98-book library, this rule displays 4 more images: 3 content images (the
*Jabberwocky* figure, a diagram, a keypad illustration) and 1 author photo in an
"About the Author" page. Without the rule, these 4 images would be dropped.

### Cover detection

The cover is often absent from the reading order, so `EpubImageLibrary` detects it from
the package document, in order:

1. EPUB 3: the manifest image item with `properties="cover-image"`;
2. EPUB 2: `<meta name="cover" content="…">`;
3. EPUB 2: `<guide><reference type="cover" href="…"/>`.

For 2 and 3 (`_resolve_cover_reference`), the value may be a manifest item id or a path
relative to the package document, since EPUBs in the wild use both in
`<meta name="cover">`. It may name the image itself or the cover page, in which case
the page's first `<img>` or SVG `<image>` is the cover. A reference that leads to no
manifest image logs a warning, and the book gets no detected cover. A cover page in the
reading order is then still placed as a regular image (see
[Images of dropped sections](#images-of-dropped-sections)).

`EpubImageLibrary.load(epub_path)` reads only the EPUB's `container.xml` and package
manifest, using `zipfile` rather than EbookLib, which reads every resource into memory.
Images are keyed like EbookLib's `file_name` (unquoted href, relative to the package
document). Their bytes are read from the zip on demand: once to measure each referenced
image, and again for those that are kept. Unreferenced and decorative images are never
held. The library is empty when the EPUB can't be opened (eg in tests that stub
`load_source_chapters`). `EpubImportResult.images` carries the bytes.

## Re-apply

Text menu → **Re-apply formatting and images from EPUB**
([epub_format_reapply.py](../tts_audiobook_tool/text_ops/epub_format_reapply.py))
re-extracts `project_text.epub`, pairs sections as for formatting, reassigns all EPUB
image references, and replaces the EPUB images in the images directory. Groups of
unpaired sections end up with no EPUB images. [External images](#external-images) are
kept. Only display data changes, so generated audio is untouched. This is also the
backfill path for projects imported before images were supported.

### External images

Other tools may add their own images to a project, eg the manga pipeline
(`/d/p/manga`, `experiments/manga_apply.py`) places manga panels as `manga-*.png`. The
contract is the file name: `img-NNNN.*` (`is_epub_image_file_name`, the names
`make_image_file_name` produces) belongs to EPUB import; any other name is external.

- Re-apply keeps every group's external references (`ExternalImageRefs` in
  `epub_format_reapply.py`) next to the text: after the EPUB images in
  `images_before`, before them in `images_after`. Their page ordinals go with them;
  all-zero ordinal lists are dropped as usual.
- `replace_project_images(..., keep=...)` leaves the still-referenced external files in
  place; external files no longer referenced are deleted like stale EPUB files.
- EPUB import (new or re-import) and plain-text import still clear all references and
  files, since the phrase groups are rebuilt and old positions are meaningless. The tool
  that added the images re-applies its own placements.
- Everything else (the editor, project transfer, ABR export, the browser player) treats
  references alike, whatever their origin.

## ABR export

### Options

**Concatenate → Embed images** is shown for EPUB projects; its label shows the current
choice (an image-size preset, or `Disabled`), and it opens the **Embed images from the
source EPUB** screen: a single list with the export-only `epub_image_size` presets —
`original` (default), `medium` (up to 2 MP), `small` (up to 1 MP) — plus a final
`Disabled` choice. The per-project `embed_epub_images` setting defaults to `true`,
including for older projects that lack it. `Disabled` stores
`embed_epub_images = false` while remembering the last preset, so re-enabling restores
the previous size; turning embedding off omits both the overlay and the image bytes
from future exports, without changing imported files or references. The screen offers
the choices even before any images are available and suggests re-applying from the EPUB
to backfill older projects.

The reduced presets re-encode every still
image as lossy WebP (`EPUB_IMAGE_MEDIUM_WEBP_QUALITY` / `EPUB_IMAGE_SMALL_WEBP_QUALITY`,
currently 80 and 70), keeping the aspect ratio and never upscaling:

- alpha is kept only when some pixel is actually transparent; a fully opaque RGBA image
  is stored as RGB;
- EXIF orientation is applied and an RGB ICC profile is kept;
- animated images are kept unchanged, and an image already within the pixel limit is
  kept as-is if re-encoding would not make it smaller;
- without Pillow WebP support, these presets leave still images unchanged and warn at
  export.

Project image files are never modified, and the ABR overlay describes the bytes actually
embedded.

### Container layout

Images are stored as separate binary entries in the audio container, not as base64 in
the JSON payload:

- a FLAC metadata block is limited to 16 MiB, which would cap the whole Vorbis comment
  block, including all text;
- base64 adds about 33% and forces every image to be decoded at load.

| Container | Entry per image |
|---|---|
| MP4 / M4A / M4B | ABR v6: one trailing `uuid` box with an index by image ID; v5: a freeform `----` atom per image |
| FLAC | APPLICATION block (type 2) with application id `TTSA`, the UTF-8 image id, `0x00`, then the bytes; other players ignore it, whereas PICTURE blocks might show up as artwork |

The JSON payload gets a top-level `images` overlay that indexes the flattened leaf
sequence:

```json
"images": [
  {"id": "img-0003", "leaf_index": 812, "position": "before",
   "mime": "image/jpeg", "width": 1200, "height": 1700}
]
```

- `"before"` anchors to the group's first text-segment leaf, `"after"` to its last
  leaf. An image never lands inside a nested group's inline span, and the end of the
  book is "after" on the last leaf.
- `page` (optional, a positive integer) marks an image of an [image page](#image-pages):
  adjacent entries of one anchor and position with the same value are one page, shown
  outside the section's text, in the card of its run. It is a grouping key, not a
  sequence (a missing file leaves a
  gap), and is omitted for images among the text. A malformed value is ignored, never
  the entry.
- `width` / `height` are native pixel dimensions, so the player can reserve layout space
  before the bytes load.
- `id` matches the container entry name.
- The field is additive under the v5 forward-compatibility rule: older players show no
  images and need no version bump.

Format details are in the [ABR metadata spec](abr-metadata-spec.md#image-data).

### Writers

- `make_abr_images` ([abr_images_util.py](../tts_audiobook_tool/project_support/abr_images_util.py))
  builds the overlay and blobs for the **full book**, even in a split export or when
  some groups have no generated audio. Each part carries its own copy of the images,
  as it does for the text.
- `ConcatUtil.make_files` shares one `AbrImageCache` across its output files, so each
  image is read, measured and re-encoded once per export rather than once per part.
- Missing or unreadable files are reported and skipped.
- `AppMetadata` ([app_metadata.py](../tts_audiobook_tool/app_types/app_metadata.py))
  parses, validates and preserves `images` (`AppMetadataImage`, `AbrImageBlob`).
  `AppMetadata.save_to_mp4` / `save_to_flac` write the blobs
  ([audio_meta_util.py](../tts_audiobook_tool/sound/audio_meta_util.py)).
- The FLAC → AAC transcode (`TranscodeUtil.transcode_abr_flac_to_aac`) moves image
  bytes to the trailing MP4 box and updates the ABR version.
- The embedded JSON contains the image overlay, not the image bytes.

### URL loading and hosting requirements

With ABR v6 MP4, `+faststart` still places `moov` ahead of the audio, but the image
bytes and their index are in a box at the end. The player doesn't wait for that box
before showing the text and starting audio. Generic remuxing may strip the private
box; it is not required for playback.

For HTTP(S) URL loading, the audiobook endpoint must honor byte-range requests with
`206 Partial Content`. This is a player requirement for hosted files, not an ABR v6
format requirement, and it does not apply to local files. CORS permissions, where
needed, are separate from range support.

Lack of range support is uncommon on typical static-file hosts, but it can happen
with simple development servers (for example, Python's stock `http.server`) or custom
download endpoints. Failure in that case is intentional: the player rejects a full-file
`200 OK` rather than silently downloading the whole audiobook. The existing load error
is sufficient; no dedicated user-facing message or full-download fallback is planned.

## Browser player

### Reading

- For v6 MP4, `metadata-util.js` retains the JSON placements and sizes before it
  knows the image locations. The player resolves the shared trailing index without
  blocking text or audio. For legacy MP4 and FLAC it still reads image-entry headers
  during metadata discovery, not the image payloads.
- The image loader starts each image when its holder first comes within 1500 px of
  the viewport, once the image location is known. Local files use `File.slice`;
  HTTP(S) image bytes use range requests with the `fetch` hint `priority: "low"`.
  Audio and metadata (including the image index) keep their default priority.
- Several images can become eligible at once and their requests can overlap. The
  player deliberately leaves scheduling to the browser: no app-level queue,
  concurrency cap, reprioritization, or cancellation on scroll. Low priority is
  a hint, not a guarantee of download order. On reset or book change, the loader
  cancels pending image work and revokes object URLs.
- Malformed overlay entries are ignored. A v6 MP4 image that is missing or fails to
  load shows a small red × in its reserved space once approached. A file is never
  rejected because of its images.
- Loading space is untinted for local files. For URL images only, a delayed CSS
  animation tints the area after 150 ms of waiting and disappears when the image
  is ready or fails.

### Rendering

Book text is laid out as paragraphs, dividers and images; see
[browser-player-paragraph-structure.md](browser-player-paragraph-structure.md#images)
for placement and spacing details.

- `BookText._populateText` (`book-text.js`) emits "before" images ahead of the top-level
  entry starting at `leaf_index` and "after" images after the entry ending there. Like
  the section divider (`_appendTrailing`), images go between top-level entries, never
  inside a `segmentGroup` span.
- "after" images come after the leaf's trailing text and before the section-break
  divider, since they belong to the section the divider closes.
- **Placement:** an image at a paragraph boundary is a sibling between paragraphs; an
  image with no paragraph break around it stays inside its paragraph.
- **Spacing:** the line breaks on both sides of an image are dropped (after they have
  decided its placement), and the image's CSS margin alone spaces it: one line
  above and below (`1lh`, falling back to the `1.6em` line height) for images
  between paragraphs and in standalone image-page cards. An image inside a
  paragraph uses half a line (`0.5lh`, falling back to `0.8em`). Only line breaks
  go: the indentation after the last one stays with the text. Paragraph and image
  margins collapse, so the larger alone applies; margins of adjacent images
  collapse too. Both facing margins of a run of consecutive images are halved,
  so consecutive images sit half a line (`0.5lh`) apart while the run's outer
  margins keep their usual spacing.
- **Section dividers next to images:** a divider (three or more line breaks, in files
  with break audio) still renders after "after" images, since a space break there may
  be real. The `<hr>` is a sibling of the images, and collapsing margins keep the
  spacing between image and rule to the image's one line.
- Images fill the available text width, upscaling if needed, unless doing so would
  exceed `100vh`. In that case they render narrower and stay centered, preserving
  their aspect ratio without letterboxing. Space is reserved before lazy loading
  so layout and auto-scroll to the playing segment stay stable.
- Loaded images get a white background, so transparent line art stays legible in the
  dark theme.
- [Image pages](#abr-and-player) at a section's edges render as one card per edge,
  before or after the section's block; the book's first image page (the cover) has a
  card of its own.
- Section navigation (`navigation-panel.js`) scrolls a section's leading images into
  view, not just its first playable leaf. Image page cards are outside the section's
  block and are not revealed.

## Code map

| Area | Files |
|---|---|
| Data model | `app_types/phrase.py`, `constants.py` (`PROJECT_IMAGES_SUBDIR`) |
| Extraction | `text_ops/epub_extractor.py` |
| Placement, filtering, files | `text_ops/epub_images.py` |
| Import / re-apply | `menus/text_menu.py`, `text_ops/epub_format_reapply.py` |
| Editing | `text_ops/text_edit_session.py` |
| Project transfer | `project_support/project_transfer_util.py` |
| ABR | `app_types/app_metadata.py`, `sound/audio_meta_util.py`, `project_support/abr_images_util.py`, `concat_util.py`, `sound/transcode_util.py` |
| Browser | `metadata-util.js`, `image-loader.js`, `book-text.js`, `navigation-panel.js`, `app.js`, `header.js`, `main.css` |
| Tests | `tests/text/test_epub_images.py`, `tests/project/test_abr_images.py`, `tests/audio/test_audio_tools.py`, `tests/text/test_text_edit_session.py`, `tests/ui/browser_player_metadata.test.mjs`, `tests/ui/browser_player_book_images.test.mjs` |

## Limitations

- **Enhance flow** (EPUB source text for an existing audiobook): `EpubImportResult.images`
  is ignored, so enhanced files get no images, while the enhance book JSON still carries
  references that point at nothing. Supporting it needs an image sidecar next to
  `<stem>.abr.json` and a group → phrase-leaf mapping in `enhance_flow.create_output`.
- **Thresholds** for decorative images (200 px / 3 references) and the gaiji check were
  tuned on a few Yen Press / J-Novel books. The small-content exception (100 px / 50
  words) was tuned on a 98-book library, where the 200 px cutoff fell in a sparse range.
  Text rendered as an image (eg a wide chapter-heading banner under 200 px tall) is
  dropped at a document's edge. Mid-text, it is displayed unless its alt text names a
  heading.
- **Back matter above the size threshold** (author photos, publisher logos, "Also by"
  covers) is displayed when `EpubSectionSkipDetector` keeps its section. No size rule
  can drop these without also dropping illustrations of similar size.
- **Illustration vs scene break** follows the decorative thresholds: a large ornament
  used once or twice counts as an illustration, so its block or page becomes a
  paragraph break, as does a scene change marked only by an illustration or by the
  file split around an illustration page. Projects imported before these rules keep a
  space break at every illustration until re-imported.
- **Illustration pages and section boundaries:** the illustration-page rule only joins
  documents inside one navigation (TOC) section; it never creates or removes a section.
  EPUBs without usable navigation fall back to one section per document, so an
  illustration page that splits a chapter would leave a section boundary there. This
  is left as is: in a survey of 108 EPUBs, 9 used the fallback, and every illustration
  page between their text documents (10 cases) sat at a real boundary (part and
  chapter openings, back matter). Split file names are no evidence either way: *The
  Tainted Cup* has Calibre `index_split_NNN` files that split exactly at chapter starts.
- **SVG image resources** are dropped because Pillow can't measure them. Browsers could
  display them if dimensions came from the SVG's `viewBox`.
- **Publisher promo images** in sections the skip detector keeps (eg the logo on
  J-Novel's "About J-Novel Club" page) still appear. The skip detector's
  English-oriented rules decide this, not the image code.
- **Back-matter image pages** after the last chapter open the following kept section
  (eg "About J-Novel Club" on Rebuild World v5). Visually this is the same place as
  "after the last chapter"; only the section they attach to differs.
- **Image page cards are a workaround**: they have no title or navigation entry, and
  the text editor deletes them with their section's first or last group (see
  [Why not image-only sections](#why-not-image-only-sections)).
- **URL mode** can learn the true size from `Content-Range` when exposed by CORS;
  otherwise it checks the lengths of received image ranges.
- **Older players** with a v5 version ceiling cannot read v6 exports. A v6 player can
  still load older exports, though those formats don't get the v6 MP4 startup benefit.

## Future considerations: images that belong to neither section

### An unaccounted class of images

Placement currently recognizes two classes of image page at a section boundary: pages
that **close the previous section** (an end-of-chapter scene, a closing character
card) and pages that **open the next** (a TOC-targeted title page, an opening spread);
see [Image pages at section edges](#image-pages-at-section-edges). There is a third
class it doesn't account for: pages that **belong to neither adjacent section** and
shouldn't be visually connected to either, such as a volume title card, a character
gallery, or a map. Today such a page is forced into one of the two classes, mostly by
the reading-order fallback, and so is drawn as part of a section it has nothing to do
with.

Accounting for this class needs two things the code doesn't have:

1. **Detection:** a best-effort heuristic that identifies a boundary image page as
   belonging to neither section, alongside the existing "previous" and "next"
   outcomes of `opening_page_side`.
2. **Representation:** a way to store and render an image that belongs to no section.
   Every image attaches to a phrase group (`images_before` / `images_after`), so it
   always belongs to some section. [Image page](#image-pages) cards render the pages
   of text-less TOC sections outside the sections' text blocks; a boundary page with
   no TOC entry still goes inline into the previous or next section. A "neither"
   outcome could reuse the card rendering for it.

Neither is useful without the other. A detected "neither" page has nowhere to go
without a representation, and a representation has nothing to hold without detection.

### Motivating example

*Secrets of the Silent Witch* vol. 6 opens with the cover, inserts and the real title
page, then a cold-open Prologue. Only then comes `preface001.xhtml` (print page 10):
the series logo with "VI" and an epigraph, *"While her unchanted magecraft is
impressive, even more formidable is her precision… She could thread the eye of a
needle with her spells. Her skills are positively superhuman."* That epigraph
paraphrases a passage in Chapter 8, so the page is a volume-level title card for the
main story. It is neither Prologue nor Chapter 1 content. Chapter 1 follows.

`opening_page_side` places it at the end of the Prologue: its file name matches neither
neighbor, and Chapter 1's TOC target starts with text rather than a title page, so the
rule falls through to reading order. Vol. 5 has the same pattern (`preface004.xhtml`,
between its Prologue and Chapter 1).

Other likely members of the class: character galleries between the story and the
afterword, and maps between the dedication and Part 1. The back-matter guard already
treats galleries as ambiguous, which is evidence of the same gap.

A misplacement costs little: the image renders in the same spot on screen, only in the
other section's text block, on the other side of a section divider (in files with
break audio), and section navigation reveals it only when it opens a section. So this is only
worth pursuing if a survey shows a real population of such pages, the way the
opening-spread rule was first checked against 97 books.

### Detection: a "neither" heuristic

Signals available at a boundary, none conclusive alone:

- **Publisher typing:** the page's EPUB 3 `epub:type` differs in kind from both
  neighbors, eg `frontmatter preface` (`titlepage`, `halftitlepage`, `epigraph`)
  between two `bodymatter chapter` documents. The Silent Witch title cards fit this.
  Typing is EPUB 3 only and sometimes wrong (Eminence in Shadow vol. 2 marks chapter
  title pages as back matter), so it should only be trusted where it differs from
  *both* neighbors.
- **No TOC entry**, and no file-name grouping with either neighbor
  (`file_name_stem`), so nothing ties the page to a side.
- **Position:** after a cold-open prologue and before the first chapter (a title
  card), between the last chapter and back matter (a gallery), or between front matter
  and the first part or chapter (a map).

The heuristic should be surveyed like the opening-spread rule: classify every boundary
image page in a collection, inspect samples, and confirm that "neither" pages are
consistently title cards, galleries and maps rather than misread openers or closers.

### Representation options

#### A between-sections position (display-only)

A third placement: before a section, outside its text block, rendered between the two
sections' blocks in the player. The rendering half exists for the pages of text-less
TOC sections ([Image pages](#image-pages): `page` entries and cards); a "neither"
outcome would route boundary pages there too.

- **Project data:** eg `BookSection.images_before`, written only when non-empty.
- **ABR:** a `"before"` anchor on the next section's first leaf plus a flag such as
  `"between_sections": true`. Older players ignore the flag and show the image at the
  start of that section's block, as now, so the overlay stays backward compatible
  under the v5 forward-compatibility rule.
- **Player:** `book-text.js` renders flagged images between the section blocks, and
  section navigation can still reveal them when jumping to the following section.
- **Other touch points:** re-apply, the text editor (deleting a section's groups, or
  the section, needs a rule for its between-section images), project transfer and the
  ABR spec.
- **Effort:** moderate and contained: one field, one overlay flag, one rendering
  branch, plus the third outcome of `opening_page_side`.

This is the preferred representation: it states the "neither" class directly without
touching sections, audio or navigation.

#### A free-standing image-only section

Give such pages their own section, with a title and a navigation entry.

- **Why it is heavy:** sections are leaf ranges everywhere: project sections hold
  phrase groups, ABR `sections` index the flat leaf sequence, the player's navigation
  and text blocks are built from those ranges, and the text editor prunes sections left
  without groups. A zero-leaf section would need special handling in each.
- **Titles:** the TOC usually gives these pages none, so a title would have to be
  invented or left blank.
- **Rejected relative:** image-only pseudo phrase groups (see
  [Rejected alternative](#rejected-alternative-image-only-pseudo-groups)) would shift
  group indices, which are tied to generated audio.

Only worth it if image-only pages ever need to be navigable on their own, which no
case so far calls for.

### Interim: the better side

Without a representation, the forced choice is made as well as current signals allow.
The front-matter step of `opening_page_side` (see
[Image pages at section edges](#image-pages-at-section-edges)) is that interim: it
sends the Silent Witch title cards to the start of Chapter 1, closer to their role as
openers of the main story than the end of the Prologue. It still forces a side, so it
treats these "neither" pages as "next" rather than accounting for them. With a
between-sections representation, front-matter typing would become one of the
"neither" detection signals instead.
