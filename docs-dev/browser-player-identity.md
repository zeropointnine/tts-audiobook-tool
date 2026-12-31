# Browser Player Playback Identity

## Overview

The browser player persists local playback state in `localStorage`. Two primary persisted state types are tied to an opened ABR audiobook:

- resumed playback position (`audio.currentTime`)
- locally edited bookmark indices

These two state types do **not** have identical identity requirements, so the browser player derives two separate IDs from ABR metadata:

- `positionId`: text and playable timings, for resuming at an exact second on the same timeline
- `textId`: flattened text identity, for bookmarks and one cross-version resume marker

Older browser-player versions used a single `fileId` for both concerns. The current player intentionally does **not** match or recover state from those old localStorage keys because the old identity semantics were overloaded.

---

## ABR text/timeline model

ABR metadata `text_segments` represents the full audiobook text segment sequence. It is not limited to the currently rendered or exported audio span. ABR v4 may wrap the leaves of one subdivided generated phrase in a one-level nested list. The browser normalizes that wire shape into one conceptual flattened leaf sequence; nesting is retained separately as display-only group ranges.

Segments with playable audio have positive duration:

```text
time_end > time_start
```

Segments without playable audio use zero timing:

```text
time_start = 0
time_end = 0
```

Zero-timed segments may be:

- outside the rendered/exported range
- missing generated audio
- non-verbal or formatting-related text

---

## Bookmark identity

Bookmarks are stored as indices into the conceptual flattened leaf sequence of `text_segments`.

Therefore bookmark identity is based on the full flattened text sequence, ignoring audio timing and nesting topology.

Conceptually:

```js
textId = hash({
  kind: "browser-player-bookmark-text-v1",
  texts: textSegments.map(segment => segment.text || "")
})
```

This means local bookmarks survive regenerated audio, changed durations, partial/complete render changes, or regrouping between equivalent flat and nested wire representations as long as the flattened text sequence remains stable.

---

## Exact resume

A saved `audio.currentTime` is only restored for the same `positionId`. The identity includes the full text fingerprint and unrounded timings for every playable leaf. Unplayed leaves keep their slots so identical timestamps for different leaves cannot stand in for a matching timeline. This checks the text-to-time mapping, not the audio bytes.

Conceptually:

```js
positionId = hash({
  kind: "browser-player-position-timeline-v2",
  textId,
  timings: textSegments.map(segment =>
    segment.time_end > segment.time_start ? [segment.time_start, segment.time_end] : null)
})
```

---

## Resume across ABR versions

While listening or explicitly seeking, the player also saves the index of the current **flattened text leaf** under `textId`. This is an index into the full text, not into the playable subset. A position in a gap can still be saved in seconds without replacing the last listened-to leaf.

When there's no exact position, the player seeks to the start of that leaf on the new timeline. If the leaf has no audio, it uses the nearest earlier playable leaf. If there is none, the player does not seek ahead. This can replay some text, but it does not depend on the old and new timings agreeing. Opening a file and restoring a position does not itself write a save.

A changed flattened text sequence changes `textId` and does not share the marker. One `[resume]` console line on open reports an exact restore, inheritance (including any earlier fallback), or no restore.

---

## localStorage keys

Current keys:

```text
abrPlayer:v3:position-exact:${positionId}
abrPlayer:v3:bookmarks:${textId}
abrPlayer:v3:resume-leaf:${textId}
```

The exact key stores seconds; the resume-leaf key stores one integer. The older `position` and `position-history` keys are not read or rewritten: neither can reliably prove which leaf a timestamp belonged to. Existing bookmarks under `v3:bookmarks` are unaffected.

`v3` is the browser storage namespace version, not the opened file's embedded ABR version. Older and newer ABR payloads are normalized into the same browser identity model.

Legacy keys are intentionally not read:

```text
fileId_${legacyFileId}
bookmarks_fileId_${legacyFileId}
```

This means old ABR files still load, but previously saved browser-player positions/bookmarks stored under the old `fileId` scheme start fresh under the new identity scheme.

---

## Hashing

Identity hashes use stable deep serialization before FNV-1a hashing, so nested object keys are sorted and nested object contents affect identity. Hash collisions can produce false positives.
