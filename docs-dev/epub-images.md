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

## Data model

Two optional properties on `PhraseGroup`
([phrase.py](../tts_audiobook_tool/app_types/phrase.py)), following the `is_dialog` /
`Phrase.fmt` pattern:

- `images_before: list[str]`: images shown before the group's text
- `images_after: list[str]`: images shown after the group's text

Values are file names in the project's `images/` subdirectory (`PROJECT_IMAGES_SUBDIR`
in `constants.py`). Lists keep document order. They are written to `project.json` only
when non-empty, and malformed values are dropped on load.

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
| Edit a line's text | kept on the re-created group (both lists) |
| Split a line | `images_before` go to the left part, `images_after` to the right part, so images stay at their text position |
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
  never extracted. This drops publisher logos and ad thumbnails. The cover is handled
  separately (see below).

### Images of dropped sections

Image-only spine documents (cover pages, color inserts, illustration pages), empty
navigation sections and non-vocalizable sections produce no text, but their images are
kept. They move to the start of the next kept section, or to the end of the last
section (`EPUB_IMAGE_OFFSET_END`) when none follows
(`EpubExtractor.keep_chapters_carrying_images`). Dropping text-less sections means
"Color Illustrations"-style TOC entries don't appear in section navigation, while their
images still display.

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
  `DECORATIVE_MAX_MIN_DIMENSION` (200 px; ornaments such as 66×146 or 1276×48), or a
  resource referenced at least `DECORATIVE_MIN_REFERENCE_COUNT` (3) times (a reused
  scene-break ornament);
- drops images Pillow can't read or that aren't JPEG/PNG/GIF/WebP (eg SVG files);
- places the **cover** first in `images_before` of the book's first group, once,
  removing other references to it. The cover is exempt from the decorative filter.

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
re-extracts `project_text.epub`, pairs sections as for formatting, reassigns all image
references, and replaces the images directory. Groups of unpaired sections end up with
no images. Only display data changes, so generated audio is untouched. This is also the
backfill path for projects imported before images were supported.

## ABR export

### Options

**Create audiobook → Embed images from the source EPUB** is shown for EPUB projects. The
per-project `embed_epub_images` setting defaults to `true`, including for older
projects that lack it. Turning it off omits both the overlay and the image bytes from
future exports, without changing imported files or references. The submenu offers the
toggle even before any images are available and suggests re-applying from the EPUB to
backfill older projects.

**Image size** sets the export-only `epub_image_size` preset: `original` (default),
`medium` (up to 2 MP) or `small` (up to 1 MP). The reduced presets re-encode every still
image as lossy WebP (`EPUB_IMAGE_MEDIUM_WEBP_QUALITY` / `EPUB_IMAGE_SMALL_WEBP_QUALITY`,
currently both 80), keeping the aspect ratio and never upscaling:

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
| MP4 / M4A / M4B | freeform `----` atom, mean `tts-audiobook-tool`, name = image id |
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
  blocks to MP4 atoms along with the JSON.
- The `*.abr.metadata.json` debug sidecar shows the overlay only, not the bytes.

mutagen orders MP4 freeform atoms by value size, so image atoms can come before the
`audiobook-data` atom. The browser parser handles either order.

### URL loading cost

Exports use MP4 `+faststart`, so image atoms are part of `moov` at the start of the
file, and the `<audio>` element downloads all of `moov` before playback starts. A file
with many images therefore starts more slowly when loaded from a URL; local files are
unaffected. This is stated in the player's "Load URL" help text (`header.js`) and in a
console line at export when images are embedded (`concat_util.py`). A custom top-level
box after `mdat` would avoid the cost, but remuxing drops unknown boxes, so it wasn't
pursued.

## Browser player

### Reading

- `metadata-util.js` reads only the `mean`/`name` sub-atoms of `----` atoms (and the
  header of FLAC APPLICATION blocks) and records each image payload's offset and
  length, without reading the bytes.
- `image-loader.js` loads images lazily, when they come within 1500 px of the viewport
  (`IntersectionObserver`): object URLs from `File.slice` for local files, Range
  requests through `RemoteFileLike` for URLs. Object URLs are revoked on file change
  or reset.
- Malformed overlay entries, and entries without a matching container entry, are
  ignored. A file is never rejected because of its images.

### Rendering

- `BookText._populateText` (`book-text.js`) emits "before" images ahead of the top-level
  entry starting at `leaf_index` and "after" images after the entry ending there. Like
  the section divider (`_appendTrailingText`), images go between top-level entries,
  never inside a `segmentGroup` span.
- "after" images come after the leaf's trailing text and before the section-break
  divider, since they belong to the section the divider closes.
- Space is reserved with `aspect-ratio` from `width` / `height`, so lazy loads don't
  shift the layout or break auto-scroll to the playing segment. Tall images are
  letterboxed at `max-height: 90vh`.
- Loaded images get a white background, so transparent line art stays legible in the
  dark theme.
- Section navigation (`navigation-panel.js`) scrolls a section's leading images into
  view, not just its first playable leaf.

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
  tuned on a few Yen Press / J-Novel books. Text rendered as an image (eg a wide
  chapter-heading banner under 200 px tall) is dropped.
- **SVG image resources** are dropped because Pillow can't measure them. Browsers could
  display them if dimensions came from the SVG's `viewBox`.
- **Publisher promo images** in sections the skip detector keeps (eg the logo on
  J-Novel's "About J-Novel Club" page) still appear. The skip detector's
  English-oriented rules decide this, not the image code.
- **Back-matter image pages** after the last chapter land at the start of the following
  kept section (eg "About J-Novel Club" on Rebuild World v5). Visually this is the same
  place as "after the last chapter"; only the section block differs.
- **URL mode** never learns the true file size, so a truncated image read is detected
  only after the download, by its length.
- **Older players** reading a file with images: image atoms may come before the text
  atom, and older parsers read every `----` atom in full. In URL mode that downloads all
  images before the text. Local files are unaffected.
