# Browser Player Paragraph Structure

## Purpose

The browser player used to render each section's book text as one `<pre>` element:
segment spans, line breaks as literal `\n` characters, and images and section
dividers as blocks inside the preformatted flow. Book prose is not preformatted
text, so `<pre>` was the wrong element.

The player now builds a semantic structure:

```html
<section class="textHolder">
  <p>…segment and group spans…</p>
  <span class="bookImage">…</span>
  <p>…</p>
  <hr>
  <p class="afterSpaceBreak">…</p>
</section>
```

Goals:

- **Correct structure** as a matter of principle: sections, paragraphs, thematic
  breaks.
- **Layout flexibility:** per-paragraph styling (indents, spacing, headings as blocks,
  justification) becomes possible, though none is planned yet.
- **No visible change.** Exact replication of the old vertical rhythm was not a hard
  requirement, but the CSS reproduces it: a sample book renders pixel-identical to the
  `<pre>` version in Chromium and Firefox (see [Verification](#verification)).

## Paragraphs are inferred from line breaks

ABR metadata has no paragraph concept. A leaf carries `text`, timing and `fmt`; the
EPUB's `<p>` elements and the segmenter's `PARAGRAPH` reasons are gone by export time.
Paragraphs are reconstructed from the line breaks in the text, following the EPUB
importer's conventions (`BeautifulSoupEpubChapterTextExtractor.append_node_text`):

| Line breaks | EPUB source | Markup |
|---|---|---|
| 1 | `<br>` | `<br>` inside the paragraph |
| 2 | end of a block element | paragraph boundary |
| 3 or more | scene break / spacer | paragraph boundary, plus a space break (below) |

So a poem or an address stays one paragraph with line breaks, as in the source.

### Only text between entries is structural

A top-level entry is a flat leaf or a nested group (one generated phrase). Its leading
and trailing whitespace (`Util.splitWhitespace` / `BookText._splitTextSegment`) lies
outside its span and is where structure comes from. Line breaks **inside** a span are
not structural: the span stays in one paragraph, and `white-space: pre-wrap` renders
them as before. This is the fallback for:

- **Leading ornaments** merged into the first phrase after them, eg
  `"* * *\n\nIt began here. "`. `Util.splitWhitespace` doesn't match text with an
  internal line break, so the whole text, ornament included, is the span's content.
- **Quoted beats**, eg `'he asked.\n\n"…"\n\n'`, which `_splitOrnamentalBreak`
  deliberately keeps as content (`_splitOuterWhitespace`).
- Legacy or third-party metadata, including a paragraph break between the children
  of a nested group.

Phrase grouping itself never crosses a line break: every line feed ends a group, for
every segmentation strategy. The two producer cases above come from merging ornament
or quote-only lines into a neighboring phrase, which is a data-level design flaw to be
fixed separately (see [Known limitations](#known-limitations)). Until then, such a
paragraph holds two visual paragraphs.

This mirrors the existing section rule: a group that would cross a section boundary
makes `_getDisplaySectionRanges` fall back to one section block, since an inline
element can't span two blocks.

## Layout

`BookText._populateText` builds each section in two steps.

### 1. Token stream

Entries are emitted in order as tokens (`_appendFlatSegment`, `_appendSegmentGroup`,
`_appendLeading`, `_appendTrailing`):

| Token | Content |
|---|---|
| `text` | text between entries: whitespace, or ornament text (a trailing ornamental line without section dividers) |
| `inline` | a segment span or group span; `empty` when it has no content |
| `image` | an image holder |
| `divider` | a section divider |

Per entry: "before" images, leading text, the span, then trailing text (or a divider
when dividers are enabled and the trailing text has three or more line breaks), then
"after" images before the divider.

### 2. Paragraph layout

`_prepareLayoutTokens` merges adjacent text, normalizes `\r\n`/`\r` to `\n`, and
resolves the text around images ([Images](#images)). `_layoutSection` then walks the
tokens:

- Text splits into content and line-break runs (horizontal whitespace between line
  breaks is dropped; after the last one it is the next line's indentation and is
  kept).
- Within an open paragraph, a run that brings the count to two or more line breaks
  closes the paragraph; a single line break becomes a `<br>` once more content
  follows.
- A paragraph opens only for content (a span or visible text), so **empty paragraphs
  are never created**. Whitespace before the first content (eg an indent) is held and
  added when the paragraph opens. A trailing `<br>` or trailing line breaks at the end
  of a paragraph produce nothing.
- An empty span (a leaf with no visible text) with no open paragraph joins the
  preceding paragraph rather than opening its own. It stays in the DOM, since spans are
  indexed by segment.
- Ornament text between entries (eg `"\n\n* * *\n\n"` as a trailing ornamental line,
  without section dividers) becomes a paragraph of its own.
- A paragraph opened after three or more line breaks, directly following another
  paragraph, gets the class `afterSpaceBreak`.
- Dividers become `<hr>` siblings between paragraphs.
- Line breaks at the very start or end of a section are dropped. (The `<pre>` rendered
  them as blank lines; producer text normally has none at a section start.)

## Images

### Placement

Images attach to top-level entries ([epub-images.md](epub-images.md#rendering)) and
sit between paragraphs or inside one:

- **At a paragraph boundary** (two or more line breaks around the image run), images
  are siblings between paragraphs. This is the normal case: EPUB images are
  block-level.
- **Mid-paragraph** (fewer than two line breaks, with paragraph content on both
  sides), images stay inside the paragraph, which continues after them. The holder is
  a `<span>` with `display: block`, so it is valid phrasing content.
- At a section's edge, or next to a divider, images are always siblings.

### Line breaks are classified before they are dropped

The image's CSS margin alone spaces it, so the line breaks next to it are dropped: in
the text before the image run, from its first trailing line break on; in the text
after, up to and including its last leading line break, keeping indentation after it.
This happens at render time, in the player; ABR metadata is unchanged.

Dropping them destroys the information that says whether the image's spot was a
paragraph boundary. `_prepareLayoutTokens` therefore counts the dropped line breaks
first and records the placement on the image tokens (`inline`), then trims.

## Spacing (main.css)

| Element | Spacing |
|---|---|
| `p` after any sibling | `margin-top: 1lh`, the blank line of the source text |
| `p.afterSpaceBreak` | `margin-top: 2lh` |
| `hr` | drawn as a small diamond flanked by hairlines that fade toward the ends: an inline SVG `mask-image` (18:1, the diamond its full height `--divider-size`) filled with `--color-text-dim`, centered; `margin: calc(1lh + 0.5em - var(--divider-size) / 2) auto` centers it on the line of the former thin rule, a blank line plus a half-em from the text on each side, as the old `<br>&nbsp;<hr><br>` markup rendered |
| `hr` next to an image | minus half the drawing's height on that side; it collapses with the image's one-line margin, so the drawing is centered one line from the image, as the old rule was (the side before an image uses `:has()`; without it the gap is larger) |
| `.bookImage` | `margin: 1lh auto`, unchanged |

Margins collapse between siblings, and the design relies on that: a paragraph next to
an image or divider is spaced by the larger margin alone, which reproduces the old
"image margin replaces the line breaks" rule. The pitfall is splitting one gap across
two margins: a `margin-bottom` on one paragraph and a `margin-top` on the next collapse
to the larger, not their sum. Each gap is therefore set on one side only, as the
following paragraph's `margin-top`.

The old `<pre>` rendered n line breaks as n−1 blank lines. Space breaks from the EPUB
importer have exactly three line breaks (two blank lines), which `afterSpaceBreak`
reproduces. Longer runs from plain-text imports now render as two blank lines.

`em` fallbacks precede each `lh` value for browsers without the `lh` unit.

`white-space: pre-wrap` stays on `.textHolder` and is inherited by paragraphs. It no
longer carries the paragraph structure, but it still preserves indentation, repeated
spaces, and line breaks inside spans. Because single line breaks between entries are
`<br>` elements, `white-space` could later change without merging poem lines; only
in-span line breaks (the fallback cases above) would still depend on it.

## Constraints for future styling

- **Bookmark indicators** (`span.bookmark::before`) are absolutely positioned in the
  left gutter. They take their horizontal position from the section (`position:
  relative` on `.textHolder`) and their vertical position from the span's line.
  Paragraphs must stay unpositioned and uncontained: `position`, `transform`,
  `contain` or `content-visibility` on a `<p>` would make it the indicators'
  containing block (and `contain: paint` would clip them).
- **Section edge rules** (`.textHolder > .bookImage:first-child` / `:last-child`, and
  the `startsWithImage` / `endsWithImage` classes) assume images at the edges are
  direct children of the section. Images inside a paragraph are never at the edge.
- **Hover and highlight** selectors (`.textHolder span.hasAudio:hover`,
  `.segmentGroup`, `span.highlight`) are descendant selectors and work unchanged.
  Every segment and group span is one element in one paragraph; nothing is split, so
  CSS `:hover` still covers the whole span at both highlight levels.

## Known limitations

- **Ornament and quoted-beat phrases** contain paragraph breaks inside their spans
  (see above). The structural fix is at the data level: keep ornaments and quote-only
  beats out of neighboring phrases, or export each segment's break reason so the
  player stops deriving breaks from text heuristics (the temporary quoted-beat rule in
  `_splitOrnamentalBreak` says the same).
- **What a single line break means is inconsistent.** The segmenter tags a phrase
  ending in one line feed as `PARAGRAPH`, while the EPUB importer uses one line break
  for `<br>` and two for a paragraph. The player follows the importer. Plain-text
  imports that separate paragraphs with single line breaks become one long paragraph
  with line breaks: rendered as before, semantically one paragraph. If break reasons
  are ever exported, "paragraph" needs one definition first.

## Possible later work

- **Headings as heading elements.** A paragraph whose visible text is entirely
  `<h>`-formatted (`fmtHeading`; see
  [text-formatting-layer.md](text-formatting-layer.md)) could be emitted as a heading
  element instead of `<p>`. Heading levels are not preserved in `fmt`, so one level
  would serve. It would look identical if the element inherits the same styles.
- Per-paragraph typography: indents (none after a heading or space break), paragraph
  spacing other than one blank line, drop caps.

## Verification

- `tests/ui/browser_player_book_images.test.mjs` pins the structure with a fake DOM:
  paragraph and `<br>` rules, space breaks, ornament paragraphs, the in-span fallback,
  empty segments, image placement at boundaries and mid-paragraph, and dividers.
  `tests/ui/browser_player_text_format.test.mjs` checks formatting on the token stream.
- Visual: *Through the Looking-Glass* (381 leaves, 241 groups) with section dividers
  forced on, a bookmark, the active highlight and synthetic images at paragraph
  boundaries and mid-paragraph rendered pixel-identical to the `<pre>` version over the
  full page in Chromium, and over the first 9000 px in Firefox. A small synthetic page
  with images directly before and after dividers was identical in Chromium too. (That
  was with the divider still a thin rule. The current drawing is centered within 1 px
  of where the rule was, and the content after it sits 2 px higher, the rule's own
  height.)

## Implementation map

| File | Responsibility |
|---|---|
| `browser_player/book-text.js` | `_populateText`, token emitters (`_appendFlatSegment`, `_appendSegmentGroup`, `_appendLeading`, `_appendTrailing`), `_prepareLayoutTokens`, `_layoutSection` |
| `browser_player/main.css` | paragraph, space-break and divider spacing; bookmark anchor note |
| `tests/ui/browser_player_book_images.test.mjs` | structure and placement tests |
| `tests/ui/browser_player_text_format.test.mjs` | formatting on the token stream |
