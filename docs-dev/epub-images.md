# EPUB Display Images

EPUB body images (the cover, color inserts and illustrations, as in Japanese light
novels) are extracted at import and shown by the browser player at their position in
the text. Design history and status: [plans/epub-images-in-browser-player.md](../plans/epub-images-in-browser-player.md).

Images are **display-only**, with the same contract as the
[display formatting layer](text-formatting-layer.md): they never affect TTS text,
phrase-group indices, generated audio identity, validation, bookmarks or player
position identity.

## Project data

- `PhraseGroup.images_before` / `images_after`: lists of file names in the project's
  `images/` subdirectory (`PROJECT_IMAGES_SUBDIR`), shown before/after the group's text.
  Written to `project.json` only when non-empty; malformed values are dropped on load.
- Files are named `img-NNNN.<ext>` in book order. One EPUB resource used several times
  is one file referenced several times.
- Manual edit operations (split, merge, delete, the text editor) get no special
  handling: whatever they do to group objects decides whether references survive.
- Native dimensions are not stored; export reads them from the files with Pillow.
- New projects made from the current project or from an ABR file copy the referenced
  image files along with the text (`ProjectTransferUtil.transfer_project_images`). The
  references come from the copied `project_text.json`, so files are copied after the
  new project has loaded it. Missing files are reported, not fatal; re-applying from
  the EPUB restores them. The image bytes embedded in the ABR file are not used.

## Extraction and anchoring

`BeautifulSoupEpubChapterTextExtractor.append_node_text` records each block-level
`<img src>` and SVG `<image xlink:href|href>` (both are in `SKIP_TAGS`, so they still
contribute no text) by its index in the append-only piece list, like navigation
anchors. `resolve_image_sources` resolves the `src` relative to the document; external
and data URLs are dropped. Inline images are ignored (`is_inline_image`): a `gaiji`
class, or readable text directly in the nearest non-inline ancestor (a caption in a
separate block does not count).

Each image becomes an `EpubImageAnchor(path, word_offset)`, where `word_offset` is the
number of words of the containing text preceding it. Offsets are carried through slices
(`make_text_slices`) and section assembly (`assemble_navigation_text_chapters`, spine
fallback). Images of dropped sections (image-only documents in spine mode, empty
navigation sections, non-vocalizable sections) move to the start of the next kept
section, or to the end of the last one (`EPUB_IMAGE_OFFSET_END`) when none follows
(`EpubExtractor.keep_chapters_carrying_images`). Sections dropped by the skip detector
(copyright, ads, TOC) never reach extraction, so their images are dropped.

After segmentation, `text_ops/epub_images.py` places the anchors on groups
(`place_anchors`):

1. default: after the group holding the last preceding word → `images_after`
2. no preceding word in the section (eg a chapter-title illustration page) →
   `images_before` of the section's first group
3. the end sentinel → `images_after` of the section's last group

When words differ from the EPUB (re-apply after edits), words are aligned with difflib
and the nearest preceding matched word is used.

`assign_epub_images` then:

- drops decorative images: smaller native dimension below
  `DECORATIVE_MAX_MIN_DIMENSION` (200 px; ornaments like 66×146 or 1276×48), or a
  resource referenced at least `DECORATIVE_MIN_REFERENCE_COUNT` (3) times
  (a reused scene-break ornament)
- drops images Pillow can't read or that aren't JPEG/PNG/GIF/WebP (eg SVG files)
- places the cover first in `images_before` of the book's first group, once, removing
  other references to it. The cover is the manifest item with `properties="cover-image"`,
  else the one named by EPUB 2 `<meta name="cover">`.

`EpubImageLibrary.load(epub_path)` reads only the EPUB's `container.xml` and package
manifest, with `zipfile` rather than EbookLib (which reads every resource into memory).
Images are keyed like EbookLib's `file_name` (unquoted href, relative to the package
document) and their bytes are read from the zip on demand: once to measure each
referenced image, and again for those that are kept. Unreferenced and decorative
images are never held. The library is empty when the EPUB can't be opened (eg in
tests that stub `load_source_chapters`).
`EpubImportResult.images` carries the bytes; the text menu writes them with
`replace_project_images` after the project is saved (plain-text imports clear the
directory).

### Re-apply

Text menu → **Re-apply formatting and images from EPUB** re-extracts the EPUB, pairs
sections as for formatting, and reassigns all image references (groups of unpaired
sections end up with none), then replaces the images directory. This is the backfill
path for projects imported before images were supported.

## Export

**Create audiobook → Embed images from the source EPUB** is shown for EPUB projects.
The per-project `embed_epub_images` setting defaults to `true`, including for older
projects that lack the setting. Turning it off omits both the placement metadata and
image bytes from future exports without changing imported files or references. The
submenu offers the toggle even before any images are available and suggests re-applying
from the EPUB to backfill older projects.

**Image size** sets the export-only `epub_image_size` preset: `original` (default),
`medium` (up to 2 MP), or `small` (up to 1 MP). The reduced-size presets re-encode
every still image as lossy WebP (quality: `EPUB_IMAGE_MEDIUM_WEBP_QUALITY` /
`EPUB_IMAGE_SMALL_WEBP_QUALITY`, currently both 80), preserving aspect ratio without
upscaling. Alpha is kept only when some pixel is actually transparent; a fully opaque
RGBA image is stored as RGB. EXIF orientation is applied and an RGB ICC profile is
kept. Animated images are kept unchanged, and an image already within the pixel
limit is kept as-is if re-encoding would not reduce its file size. When Pillow lacks
WebP support, these presets skip still images, with a warning at export. The project
image files are not modified, and the ABR overlay describes the actual embedded bytes.

The browser player gives loaded images a white background, so transparent line art
stays legible in the dark theme.

`project_support/abr_images_util.make_abr_images` builds the ABR `images` overlay and
blobs for the full book, even in a split export or when some groups have no generated
audio. Each part carries its own copy of the images, like it does for the text.
`ConcatUtil.make_files` shares one `AbrImageCache` across its output files, so each
image is read, measured and re-encoded once per export rather than once per part.
`"before"` anchors to the group's first text-segment leaf, `"after"` to its last leaf.
Missing or unreadable files are
reported and skipped. `AppMetadata.save_to_mp4` / `save_to_flac` write the blobs (MP4
freeform atoms / FLAC APPLICATION blocks); the FLAC → AAC transcode tool copies them.
Container details: [ABR metadata spec](abr-metadata-spec.md#image-data).

## Browser player

`metadata-util.js` records image byte locations without reading them; images are loaded
lazily (object URLs from `File.slice` locally, Range requests for URLs) and rendered
between top-level text entries with space reserved from `width`/`height`.

## Not covered

- The enhance flow (EPUB source for an existing audiobook) does not write images.
