# Path pickers

Full-screen Textual pickers that return one file or directory path. For EPUB import, text import, opening an existing project, choosing a new project's directory (all three New Project options) and the ABR audio file to take a new project's settings from, choosing a voice sample, the speed-up tool's sound clip, the enhance-audiobook source audio and text/EPUB prompts, local model and per-voice LoRA directories, and the audio concatenation tool's source directory, **Options → Program preferences → File dialogs** chooses the Textual browser (default), the tkinter dialog (with console fallback if unavailable), or a direct console path prompt. Other call sites still use `ask.ask_file_path()` or `ask.ask_dir_path()` independently of this setting.

## Remembered directories

Voice samples, text/EPUB imports, Enhance audiobook inputs, and Open/New Project
remember the parent of a returned selection before the app validates or accepts
it. Browsing, cancellation, and choices rejected inside the picker itself don't
change this history. If the remembered directory is usable, it takes priority
when choosing where the next file browser opens, including over the current
audiobook or project location for those pickers. The project pickers share one
history entry for the folder containing the projects, not the selected project
folder itself.

Local LoRA selections also remember the selected adapter's parent before
validation, in one app-wide `last_lora_dir` shared by all voices and models.
The current voice's local adapter for that model takes priority if its parent
still exists; otherwise the browser uses the remembered directory, then its
normal default. Hugging Face selections and base model pickers don't use or
change LoRA history.

## Layers

| Layer | Where | Role |
|---|---|---|
| `PickSpec` | [pick_spec.py](<../tts_audiobook_tool/textual/fspicker/pick_spec.py>) | The mode, as data: `Kind` (file/directory) × `Existence` (must exist / may exist / must not exist), plus filters, default suffix, overwrite confirmation and a `validate` callback. |
| `decide()` | same | Pure rules: typed text + current directory + spec → `Choose`, `Navigate`, `ConfirmOverwrite` or `Reject`. Holds the whole mode table. |
| `PickerScreen` | [picker_screen.py](<../tts_audiobook_tool/textual/fspicker/picker_screen.py>) | The only screen class. Lays out navigation, path input, filter and buttons; applies `decide()`'s result; runs the final `validate()`. Dismisses with a `Path` or `None`. |
| `PickerApp` / `run_picker()` | [picker_app.py](<../tts_audiobook_tool/textual/picker_app.py>) | Hosts one picker full-screen; nothing is printed around it. Returns a normalized `str`, or `""`. |
| `SoundPickerScreen` | [sound_picker_screen.py](<../tts_audiobook_tool/textual/sound_picker_screen.py>) | A per-type subclass: sound-file filters (`SOUND_FILTERS`, from `SOUND_FILES_LABEL` / `SOUND_FILE_SUFFIXES` in [constants.py](<../tts_audiobook_tool/constants.py>), shared with the tkinter `FILE_REQUESTOR_SOUND_TYPES`), and P to preview the highlighted file, S to stop playback, with "[P] Preview audio" plus the highlighted file's duration left-aligned below the title and "[S] Stop" right-aligned under the Escape hint while anything plays (each line always present, blank when unused). |
| `ask_*_path()` | eg [text_menu.py](<../tts_audiobook_tool/menus/text_menu.py>) (EPUB and text import, differing only in file filter), [project_menu.py](<../tts_audiobook_tool/menus/project_menu.py>) (existing project directory), `ProjectNewMenu.ask_new_project_dir_path` in [project_new_menu.py](<../tts_audiobook_tool/menus/project_new_menu.py>) (new project directory: new, or existing and empty; and `ask_abr_file_path`, the ABR audio file, with `SoundPickerScreen` and an in-dialog file type check), `VoiceMenuShared.ask_sound_file_path` in [voice_menu_shared.py](<../tts_audiobook_tool/menus/voice/voice_menu_shared.py>) (any sound file, with `SoundPickerScreen`; used for voice samples and the speed-up tool), `_ask_file_path` in [enhance_flow.py](<../tts_audiobook_tool/enhance/enhance_flow.py>) (enhance source audiobook, with `SoundPickerScreen`; text/EPUB source) | Per-use entry points: build a spec and a screen, then `run_picker()`. |

The four usual modes are the `PickSpec` factories: `choose_file()`, `new_file()`, `choose_directory()`, `new_directory()`. "New" modes only return a path; the caller creates or writes it. The picker itself creates a directory only when the user explicitly asks for one (`offer_mkdir`, below), or briefly, to remove it again at once (`probe_create`, below).

### Probing new directories (`probe_create`)

No portable API says whether a name is valid: reserved characters and names differ by OS and by filesystem (a FAT32 stick on Linux, an NTFS drive under WSL, a network share), and the standard library has no cross-platform check (`os.path.isreserved` is 3.13+ and Windows rules only). So a new-directory spec can set `probe_create=True`, and the picker asks the filesystem itself, in `PickerScreen._accept` after `decide()` has chosen a path and before `validate`:

- A directory that doesn't exist is created with `os.mkdir` (one level, like the callers that later create it for real), its canonical path read back, and then removed ([probe.py](<../tts_audiobook_tool/textual/fspicker/probe.py>)). If creation fails, the OS's short reason shows in the error line (eg "Can't create directory: Permission denied") and the picker stays open. If the removal fails (eg, briefly locked on Windows), the empty directory is left and the pick still succeeds.
- An existing directory is returned in canonical form too, so every pick is returned the same way.
- `validate` sees the canonical path.

`decide()` stays pure; the probe is an opt-in screen step, not part of the mode table. It only applies in the TUI picker: with the tkinter or console options, an uncreatable name still fails after the dialog, in the caller.

**Canonical form** changes only the path's last component, to its name as the filesystem records it (`probe.canonical_path`). On Linux that is the typed name, unchanged. On Windows it can differ: the actual case of an existing directory typed in another case, and likely names without the trailing dots and spaces Windows drops. Links are never followed (see [Links](#links)): the rest of the path is kept as typed, and a last component that is a symlink, junction or other reparse point is returned as is. That is not a portability concern for projects: the project directory path is machine-local wherever it is stored (`Prefs.project_dir`; `project.json`'s `dir_path`, which is never trusted when read back; an ABR snapshot's display-only `source_dir_display`), and project-relative paths inside a project are unaffected.

### "New directory" button (`offer_mkdir`)

A directory spec with `offer_mkdir=True` (not one that refuses existing directories, since the one made then exists) adds a **New directory** button to the input bar, and Ctrl+N, which the path input doesn't use. It is separate from `probe_create` because, unlike the probe, it has a lasting effect: it really creates the directory.

The button opens `NewDirectoryDialog` ([new_directory_dialog.py](<../tts_audiobook_tool/textual/fspicker/new_directory_dialog.py>)), titled "Enter directory name" and naming the directory shown, which is where the new one goes (not the highlighted entry). Escape closes only the dialog. Enter on blank input does nothing; otherwise the trimmed name goes to `PickerScreen.make_named_directory`, which checks, then creates:

1. `check_directory_name()` in [pick_spec.py](<../tts_audiobook_tool/textual/fspicker/pick_spec.py>), shape only, pure and parameterized by path grammar (`ntpath`/`posixpath`) for testing: no separator (`os.sep` or `os.altsep`, so both `\` and `/` on Windows; on Linux and macOS `\` is an ordinary character), not made only of dots and whitespace (`.`, `..`, and eg `...` or `. .`, which some systems allow but are never sensible; "Not a valid directory name"), no leading dot (it would hide the directory by default: on Linux and macOS, and in the picker's own list on every OS, since `DirectoryNavigation.is_hidden` uses the dot rule everywhere), and no drive. Without it, `mkdir("a/b")` would quietly create inside an existing `a`, and Windows `C:foo` (no separator, but relative to drive C's current directory) somewhere else entirely.
2. `make_directory()` in [probe.py](<../tts_audiobook_tool/textual/fspicker/probe.py>), the same `os.mkdir` and error wording as the probe. An existing entry by that name, including one differing only in case on a case-insensitive filesystem, or a dangling symlink, is "A file or directory with that name already exists": the action is "new". (A path typed in the input can still choose an existing directory.)

An error shows on a line below the dialog's input (always one row, `COL_ERROR`), and the dialog stays open with the name to fix; any edit clears it. On success the dialog closes and the picker opens the new directory, without returning it: the usual confirm rules (eg, Select or Enter on empty input picks the directory shown) then pick it, and no list refresh or highlight is needed. Cancelling the picker afterward leaves the directory, as with any explicit creation.

## Where a change goes

| Change | Where |
|---|---|
| All pickers | `PickerScreen` |
| Depends on mode | `PickSpec` / `decide()` for behavior, `PickerScreen.MODE_UI` for UI defaults (button label, placeholder) |
| Per call (title, labels, start location, default name) | `PickerScreen` constructor |
| Per picker type (eg, a sound preview) | A `PickerScreen` subclass (below) |
| What counts as a valid pick (eg, "must be an empty directory") | `PickSpec(validate=...)`, or override `PickerScreen.validate()` |

Never subclass to change mode. Mode and UI vary independently, so a "sound picker" works as both choose-file and new-file with the same class.

## Subclassing for UI

The dialog fills the screen without a border. At its top, `#header` (sized to its contents, above a dim rule) holds `#header-main` on the left, with the title line, which `set_header_text()` replaces (sized to its text, at most 65% of the width, cut with an ellipsis beyond), and `#header-extras`, taking the rest: lines stacked down from the title row, each right-aligned, starting with the dim `[ESC] cancel` hint (`#escape-hint`). A subclass adds right-aligned lines below it with `yield from super().compose_header_extras()` (eg the sound picker's stop hint), or lines below the title with `compose_header` (eg its play hint). Each line is full-width with `text-align: right`, because Textual's `align` would move the lines only as one block, and full-width lines can't size an auto-width column. There is no cancel button: as in the app's other full-screen UIs, Escape cancels, and the hint says so. Errors show in `#error`, a line above the input bar that is blank while empty.

`compose()` is split into sections: `compose_header` (inside `#header-main`; the title), `compose_header_extras` (inside `#header-extras`; empty), `compose_current_directory`, `compose_navigation`, `compose_side` (empty), `compose_input`, `compose_input_extras` (file filter), `compose_buttons`, `compose_footer` (empty). Override one to add widgets, using `yield from super().compose_x()` to keep the base's, or to replace it. Subclass `DEFAULT_CSS` and `BINDINGS` merge with the base's. Textual runs each class's own handlers (eg `on_mount`, and `@on` handlers) along the MRO, so a subclass handler adds to the base's and must not call `super()`'s.

Required widgets: a subclass may move, wrap or restyle these but must keep them with their ids: `#dialog`, `#header`, `#header-text`, `#error`, `#navigation`, `#path-input`, `#select`. The base looks up widgets and handles their events by id only, so a subclass can add its own `Input`, `Select` or `Button` without triggering filtering or confirmation.

The highlighted directory-list entry is mirrored in the reactive `PickerScreen.highlighted_path`. A preview can follow it with `watch_highlighted_path` in the subclass, or `self.watch(self.screen, "highlighted_path", ...)` in a widget. Messages bubble up, so a sibling widget wouldn't see the list's `Highlighted` messages directly.

## Confirm rules

Enter in the path input, or the select button, runs `decide()`. Empty (or whitespace-only) input means the directory shown, except that Enter on it in a file picker does nothing. One pair of matching outer quotes is dropped first, as the console path prompt does, since a pasted path often has them (Windows "Copy as path", a path dropped on a Linux terminal); a name that really is wrapped in quotes can't be typed, but a list click fills it in as `./name`.

- A typed directory other than the one shown is navigated to. In directory modes, the select button chooses it directly instead.
- File modes reject a directory ("A file must be chosen"), and anything else the list doesn't show, such as a FIFO, socket or device ("Not a regular file"): opening a FIFO with no writer blocks, and a device such as `/dev/zero` never ends. Directory modes reject a file ("Not a directory").
- A broken (dangling) link is rejected in every mode ("That name is a broken link"): picking it would not name an existing entry, and writing or creating through it would put the result at the link's target, somewhere else.
- `MUST_EXIST` rejects missing paths. Other modes accept a missing path whose parent directory exists.
- `MUST_NOT_EXIST` rejects existing paths. `new_file()` asks for a second confirmation before returning an existing file. Editing the input or navigating cancels that confirmation.
- `default_suffix` is appended to a typed file name that has no suffix and doesn't exist.
- Directory modes reject a directory that can't be listed and entered (no read or search permission, eg `chmod 000`; "The directory can't be opened (permission denied)"): the picker shows it empty, and the caller couldn't use it either. It can still be navigated into, which shows "Permission error" and a `..` row that leads back up. Write permission is left to the caller's `validate`, since some directory pickers only read.
- Text no path can hold (eg, a pasted NUL, for which Python raises `ValueError`) is rejected in every mode ("The path contains an invalid character"), rather than raising out of the picker. So is a path the OS won't look up for another reason, with its short reason (eg "File name too long", for a name over 255 bytes on Linux), since the "Selects:" line runs `decide()` on every keystroke.

A start location that doesn't exist (eg, a deleted project) falls back to its nearest existing ancestor.

### List clicks

Enter or a double click on a file in the list confirms it directly, leaving the input alone. A single click on an entry the picker could pick puts its name in the input (focus stays on the list), so the select button acts on it, as in Tk's dialogs: files in file pickers; directories in directory pickers, except "create" mode (`MUST_NOT_EXIST`), where existing directories can't be picked. `..` never fills. A name starting with `~` is filled as `./~name`, so it isn't read as a home directory. Arrow keys don't fill: Enter already picks from the list, and browsing shouldn't overwrite a typed name.

A clicked name, while unedited, is cleared on navigating, since it names an entry of the old directory (eg, the first click of a double click into a directory). Typed text, including a clicked name since edited and a `default_name`, survives navigating.

### Links

A picked path is the path the user selected, never its symlink target. Typed paths and navigation are made absolute with `.` and `..` removed as text (`pick_spec.absolute_path`, the same shape as `path_norm.normalize_native_path` gives the tkinter and console prompts), not with `Path.resolve()`. So a file reached through a symlinked directory keeps that directory in its path, `link/..` is the directory holding the link (as with a shell's `cd`), and a link to a file is validated and used by its own name: eg, `book.m4b` linking to a suffixless file passes the ABR file type check, and the speed-up tool writes its output beside the link. A typed path naming the directory shown, in another case on Windows, picks the directory as shown. Consumers that need a link's target (eg, cache keys) canonicalize it themselves.

Since the highlighted list entry never counts (only a clicked one, through the input), which directory Select picks isn't obvious, so directory pickers show it: a dim line below the input bar (`SelectTarget`, in [select_target.py](<../tts_audiobook_tool/textual/fspicker/parts/select_target.py>), composed by `compose_footer`) reads "Selects: /path", cut from the start ("…/w/MyBook") to fit, since a path's end is the informative part. It is recomputed on every input change and navigation by calling `decide(..., from_button=True)`, the select button's own rule, so it can't drift from what Select does. It is blank where Select would show an error (eg, a half-typed path whose parent doesn't exist), so typing isn't nagged before anything is confirmed. It shows the path as `decide()` resolves it, without the probe or canonical form, so typing never creates anything. File pickers don't show it: the file typed or chosen in the list is already clear.
