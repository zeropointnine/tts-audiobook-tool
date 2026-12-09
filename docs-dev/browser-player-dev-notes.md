# Browser Player Dev Notes

Working notes on the browser player (`browser_player/`): design rationale,
non-obvious behavior, and decisions worth remembering. Dated entries, newest
first. This is not a comprehensive design document; it accumulates focused
observations as they come up.

---

## 2026-12-09: Load errors and session lifecycle

### Error-branch behavior (failed metadata load)

When `App.loadAudioFileOrUrl` fails to load metadata (parse error, missing
`tts-audiobook-tool` metadata, or an ABR version newer than the player
supports), the error branch deliberately does **not** reset the page if a
session is already active:

- The failed load never starts its own poll loop (polling begins in
  `start()`), so there is nothing new to stop.
- If a book is displayed, it stays displayed; the address bar is left
  untouched because its `?url=` still mirrors what a refresh would reload.
- The address bar is cleared (`syncAddressBar(null)`) only when nothing is
  loaded, so a refresh doesn't retry a broken URL.
- Player visibility is restored (`restorePlayerVisibility`) if the user was
  touching, pinned, or hovering the player when the load began, since the
  load flow hides the player up front and the visibility controller only
  reacts to hover *changes*.

Historical note: this branch used to call `reset()` unconditionally
(commit `040cb31`, added with the ABR-version blocker). That tore down an
active reading session whenever a secondary load failed, and the reset was
mainly papering over the resulting address-bar inconsistency. The
conditional approach above removes the need for it.

### Known limitation: invalid local files destroy the previous session

Loading a local file (drop or file picker) wipes the previous session
*before* metadata parsing, at the early `this.reset(true)` in
`loadAudioFileOrUrl`. Consequently, loading an invalid local file — e.g. a
playable FLAC without `tts-audiobook-tool` metadata — kills the currently
displayed book regardless of how the error branch behaves. The user lands on
a fresh page with an alert, losing the previous document.

This is accepted behavior, not an oversight. The early reset exists for two
reasons (commit `97b4906`):

1. **Poller identity race.** The previous book's 50 ms poller saves
   `audio.currentTime` under the current storage identity. If it kept
   running while a new file's audio played, it would save the new file's
   position under the old book's identity.
2. **Mobile autoplay gesture.** `audio.src` + `playerPlay(false)` happen
   while the file-selection/drop gesture is still active. Deferring the
   audio element's mutation until after metadata parsing can lose mobile
   Firefox's autoplay permission, since parsing crosses several async file
   reads.

A third structural constraint compounds it: the page has a single audio
element, and its src is hijacked by the new file at load start. For a
playable-but-metadata-less file, the *new* file may audibly start playing
mid-parse, so even full state restoration would leave an interruption.

Options considered for changing this (none adopted):

- **Guard-rail prompt:** `confirm()` "discard current book?" when a session
  is active and the user picks a file. Cheap, but the dialog may burn the
  user-gesture token on mobile, and it adds friction to every book swap.
- **Deferred reset with audio repoint:** early, only clear the poller
  interval (keeping file/url/metadata/UI and the previous `currentTime`);
  on error, teardown the new src, repoint `audio.src` to the old source
  (recreate the object URL from `this.file` for file sessions, use
  `this.url` for URL sessions), restore position, restart the poller.
  Genuinely restores the document, at moderate complexity; the audible
  interruption for playable-but-invalid files remains.
- **Full defer (reset + src assignment after successful parse):** cleanest
  state story, but forfeits the mobile autoplay fix entirely. Not
  recommended.