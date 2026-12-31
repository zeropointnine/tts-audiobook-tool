# Browser Player Highlight Color Taxonomy

This document describes the highlight/background states used in the browser
player's book text view, the CSS variables that implement them, and the
dimensions that affect their concrete colors.

The relevant CSS lives in `browser_player/base.css` (variable definitions)
and `browser_player/main.css` (rules that apply the variables).

## Overview

Highlight colors answer the question: *what is the background tint behind a
piece of book text, and why?* Two kinds of elements get tinted:

- **Segments** — the atomic `span.textSegment` leaves of the book text.
- **Segment groups** — the generated-phrase wrappers (`span.segmentGroup`)
  that cluster several sub-segments into a sub-list.

A given element is in exactly one highlight state at a time. The state
depends on the element's *role* (segment vs. group), its *status* (currently
active vs. being hovered), and whether it *bears audio*.

## State table

| State | Applies to | Audio? | Trigger | CSS variable |
|---|---|---|---|---|
| **Active** | Segment | has audio | The segment currently being played | `--color-segment-highlight` |
| **Active (paused)** | Segment | has audio | The active segment while the player is paused | `--color-segment-hover` |
| **Hover** | Segment | has audio | Pointer hovering a playable segment that is not active | `--color-segment-hover` |
| **Hover, no audio** | Segment | no audio | Pointer hovering a segment with no associated audio | `--color-segment-noaudio-hover` |
| **Group active** | Segment group | group has audio | The group containing the currently active segment | `--color-segment-group-current` |
| **Group hover** | Segment group | group has audio | Pointer hovering a group whose segments bear audio | `--color-segment-group-hover` |
| **Group hover, no audio** | Segment group | no audio | Pointer hovering a group with no associated audio | `--color-segment-group-noaudio-hover` |

Notes:

- "Active" and "hover" are mutually exclusive in appearance: the active
  segment keeps its active color even while hovered.
- A group's audio status is *any child bears audio* — computed once in JS
  (`book-text.js`) when the group span is built and expressed as a
  `hasAudio` / `noAudio` class on the group span.
- The active (playing) segment always sits inside its active group, so the
  two "current" tints stack: the group's tint shows around the gaps between
  child segments (separators), while the segment's own tint covers the
  segment text itself. Both are opaque, so within the segment's box the
  segment tint replaces rather than composites over the group tint.

## Color derivation

All audio-bearing highlight colors derive from two per-theme base values —
`--color-segment-hue` (the color) and `--color-segment-strength` (the
reference coverage) — and every tint is premixed against the content
background (`--color-content-bg`) to be **fully opaque**, never translucent.
This guarantees every audio-bearing state is visibly the same *color* and
differs only in strength, and it makes overlapping painted regions harmless
(see [Line-gap contiguity](#line-gap-contiguity)).

| Variable | Derivation (hue premixed with the content background) | Relative strength |
|---|---|---|
| `--color-segment-highlight` | Hue at `--color-segment-strength` | Strongest |
| `--color-segment-hover` | Hue at 60% of the strength | Medium |
| `--color-segment-group-current` | Hue at 25% of the strength | Light |
| `--color-segment-group-hover` | Hue at 25% of the strength | Light |

The no-audio hover states do **not** use the highlight hue. They premix the
theme's text tone (`--color-text`) instead, signaling "inert text" rather
than "playable text", at the effective coverage the previous translucent
dim-base mixes produced:

| Variable | Derivation | Character |
|---|---|---|
| `--color-segment-noaudio-hover` | Text tone at 13% (12% in dark) | Neutral, cool |
| `--color-segment-group-noaudio-hover` | Text tone at 7% | Neutral, faint |

The percentages in `base.css` are the effective coverages of the previous
translucent definitions (e.g. the light-theme highlight was `#ffaa4488`:
0x88/255 = 53%; the dim bases carried 0x48/255 = 28% and 0x44/255 = 27%), so
rendered colors match what the old alphas produced over the content
background. `--color-segment-highlight` is also used outside the text area
(focus outlines, the drag overlay, the color-button icon), where the premix
differs from the old composite by roughly 1% or less.

## Line-gap contiguity

Segment and group spans carry vertical padding that extends each line
fragment's painted band into the leading above and below the text
(`box-decoration-break: clone` in `main.css` gives every fragment the padding
and the rounding; the default `slice` would only pad and round the box's two
ends). Vertical padding on inline boxes does not affect line layout: the band
grows into the line's existing leading, the same extension applies above a
span's first line and below its last, and inter-paragraph margins (1lh/2lh)
are much larger than any of it, so paragraphs never merge.

The amount that fills a line box exactly is the leading above and below
the inline box. That is not a symmetric half-leading, and it is not a
font-metric constant in `em`: Chromium places the inline box
`floor(half-leading)` below the line-box top and gives the fractional
remainder to the bottom gap (32px: 7.0px above, 8.19px below), and
Firefox quantizes the inline box height to whole pixels (45px at 32px,
26px at 18px), so its gap varies with the text size (0.097em at 32px,
0.078em at 18px). `band-metrics.js` therefore measures the two gaps
directly from a wrapped probe block in the running engine — the first
line's offset from the block top, and the pitch between the first two
lines — and publishes them as `--band-pad-top` / `--band-pad-bottom`, in
`em`, re-measured on every text-size change and viewport resize.
Headings are measured separately at their own 1.2em bold size
(`--band-pad-top-heading` / `--band-pad-bottom-heading`, overridden on
`h2`): the whole-pixel quantization means the body value in `em` does
not carry into the heading size either. A single `--band-epsilon`
constant in `base.css` adds a further overlap on each side (currently
`0px`: the measured gaps already make neighboring fragments' edges
coincide). Canvas font-bounding-box metrics are not a substitute: they
match neither engine's layout metrics nor its gap distribution. The
values in the table are the CSS fallbacks for when the script is
unavailable.

Three elements, each answering a different scale of highlight:

| Element | Padding | Why |
|---|---|---|
| `.textSegment` (standalone and inner) | `calc(max(var(--band-pad-top, 0.25em) - 0.1em, 0px)) 0 calc(max(var(--band-pad-bottom, 0.25em) - 0.1em, 0px))` | Measured line-box band inset `0.1em` per side (floored at `0px`), always-on so hover/highlight changes only color (no mid-hover geometry change / pixel-snap). Insetting from the measured band keeps the inner/outer inset `0.1em` in both engines (~`0.097em` in Firefox, where the floor engages); a fixed `0.1em` pad made inner and outer the same height in Firefox, whose measured gaps are ~`0.097em` per side. |
| `.segmentGroup` (outer) | `calc(var(--band-pad-top, 0.25em) + var(--band-epsilon, 0px)) 0.15em calc(var(--band-pad-bottom, 0.25em) + var(--band-epsilon, 0px))` | Vertical padding is the measured line-box band (`--band-pad-top`/`--band-pad-bottom`); the inner `.textSegment` band is inset `0.1em` from it. Horizontal padding is hardcoded to `0.15em`: the measured gaps differ too much between engines (Chromium ~0.22-0.26em per side, Firefox ~0.097em), so a delta against the inner band collapses to ~`0px` in Firefox. The outer band extends sideways past each line fragment's first/last glyph by a fixed `0.15em` in both engines, without growing taller. |

Because a multi-line highlight paints every fragment at once and neighboring
fragments' bands can overlap, the tints must be opaque: painting an opaque
color twice is indistinguishable from painting it once, whereas translucent
colors would double-darken the overlap into strips. This is what the premixing
above buys.

Hit contiguity follows the padding in browsers that include an inline box's
vertical padding in hit-testing; where they do not, a dead band between lines
remains for pointer hits. That residual is accepted: it is no worse than the
behavior before any padding existed — every line gap was dead then — and a
caret-snapped JS hit-test (`caretRangeFromPoint`) remains the unimplemented
fallback if it ever starts to matter.

## Dimensions

Concrete colors depend on two orthogonal settings, both applied as
attributes on the root element:

### Colorway (`data-segment-colors`)

Selects the *hue* of the highlight family (e.g. the default orange, or blue,
or red; blue also carries a per-theme strength). Colorway only redefines
`--color-segment-hue` / `--color-segment-strength`; every derived variable
automatically follows because they are `color-mix()` formulas over them.

### Light / dark theme (`data-theme`)

Selects light or dark rendering. The theme redefines the highlight strength
and the no-audio coverage (the text tone comes from `--color-text`, which the
theme already redefines) with values suited to the background; the derived
variables follow automatically.

| Dimension | What it changes | Where overridden |
|---|---|---|
| Colorway | Hue (+ dark-theme strength) | `data-segment-colors` blocks, per theme |
| Theme | Highlight strength + no-audio coverage | `data-theme` blocks |

In short: **colorway and theme only define base values; every highlight
state is a formula over those bases.** Adding a new colorway requires
exactly one new hue/strength definition per theme, nothing else.

## Behavioral rules in CSS

| Rule (abridged) | Effect |
|---|---|
| `span.highlight` | Active segment gets the highlight color |
| `[data-player-status="pause"] span.highlight` | Active segment drops to the hover color while paused |
| `.segmentGroup.groupHighlight` | Active group gets the group-current color |
| `.segmentGroup.hasAudio:hover` | Group hover color (pointer devices only) |
| `.segmentGroup.noAudio:hover` | Group no-audio hover color |
| `.textSegment.hasAudio:hover` | Segment hover color |
| `.textSegment.noAudio:hover` | Segment no-audio hover color |
| `.segmentGroup > .textSegment.highlight:hover` | Active segment keeps the highlight color even when hovered |

Hover rules are wrapped in `@media (pointer: fine)` so touch devices never
produce a "stuck hover" appearance.

## Interaction diagram

```
                    audio-bearing? ── no ──> dim-tone hover (segment/group)
                           │ yes
                           ▼
             group: group-current tint surrounds the
             active segment's stronger tint
                           │
              segment active? ── yes ──> highlight color
              (playing)          paused ─> hover color
                           │ no
                           ▼
                  hovered? ── yes ──> hover color
                           └─ no ──> no tint
```
