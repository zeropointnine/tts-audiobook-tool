# Browser Player Dev Notes

Working notes on the browser player (`browser_player/`): design rationale,
non-obvious behavior, and decisions worth remembering. Dated entries, newest
first. This is not a comprehensive design document; it accumulates focused
observations as they come up.

---

## 2026-12-09: Book text as paragraphs instead of `<pre>`

Each section is now a `<section class="textHolder">` of `<p>`, `<hr>` and image
siblings, inferred from the line breaks between entries; the rendering is
unchanged. Design, rules and limitations:
[browser-player-paragraph-structure.md](browser-player-paragraph-structure.md).

---

## 2026-12-09: Local-file media errors — per-code messages, single alert

`App.onAudioError` used to report every local-file media error as "File
missing or renamed", which misdescribes the codec/corruption sub-case (the
file is present and readable; the audio just won't decode). It now maps
`MediaError.code` to a message that names its condition without claiming a
cause the code can't confirm (`App.localAudioMediaErrorMessage`): NETWORK →
"File missing or renamed" (handle died mid-read), DECODE → "File could
not be decoded", SRC_NOT_SUPPORTED → "File unreadable or in an
unsupported format", anything unrecognized → "File could not be read or
played". The raw error is logged at the call site. ABORTED and null errors are
silently ignored — an aborted load is an intentional teardown, not a failure
state (our own `reset()` teardown is already suppressed by the `this.file`
guard, since `reset()` nulls `file` synchronously and error events fire
async).

**Double-alert suppression.** A load-time format failure can fire both the
element's `error` event and the `play()` `NotSupportedError` rejection,
which used to stack two dialogs. `mediaErrorReported` (set in
`onAudioError`, cleared at the top of every `loadAudioFileOrUrl`) makes the
`playerPlay` branch skip its alert while still running teardown. The
reverse ordering — `play()` rejecting before the error event fires — is
already covered: the rejection's `reset()` nulls `this.file`, so the event
handler bails on its guard. Note the flag must *not* be cleared in
`reset()`: `handleLocalAudioFileUnavailable` calls `reset()` immediately
after setting it, and the pending `play()` rejection arrives after that.

---

## 2026-12-09: Content-based file validation

File acceptance is detected from container signatures, never from file-name
suffixes, and lives in exactly one place per path so every input method
(drag-drop, file picker, URL) behaves identically:

- `MetadataUtil.detectContainer` reads the first 8 bytes (exact read, no
  read-ahead window, so sniffing never touches the audio/image payload):
  `"fLaC"` at offset 0 → FLAC, `"ftyp"` at offset 4 → MP4 family (M4A/M4B),
  otherwise `null`.
- Local files are validated at the top of `App.loadAudioFileOrUrl`, *before*
  the early `reset(true)`, so a rejected file cannot retire the current
  session. URL sources are validated inside `loadAppMetadata` after the
  source is opened (you cannot sniff before fetching).
- Scanner selection (FLAC vs MP4 parse path) uses the sniffed container, so
  a misnamed but valid file loads correctly instead of producing a confusing
  parse error.
- `DragDropController` no longer validates extensions; the file input's
  `accept` attribute was removed with it. Rejections share
  `MetadataUtil.UNSUPPORTED_FILE_MESSAGE`.

Consequence: the "invalid local file destroys the previous session"
limitation below now applies only to *valid containers without ABR metadata*
(e.g. a playable FLAC with no `TTS_AUDIOBOOK_TOOL` tag), not to junk files.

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

### Known limitation: valid containers without metadata destroy the previous session

Loading a local file (drop or file picker) wipes the previous session
*before* metadata parsing, at the early `this.reset(true)` in
`loadAudioFileOrUrl`. Consequently, loading a valid container that lacks
ABR metadata — e.g. a playable FLAC without `tts-audiobook-tool` metadata —
kills the currently displayed book regardless of how the error branch
behaves. The user lands on a fresh page with an alert, losing the previous
document. (Signature-less junk files are rejected before this point; see the
content-based file validation entry above.)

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