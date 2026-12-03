# Path pickers

Full-screen Textual pickers that return one file or directory path. For EPUB import, text import, opening an existing project, choosing a voice sample, the speed-up tool's sound clip, the enhance-audiobook source audio and text/EPUB prompts, local model and per-voice LoRA directories, and the audio concatenation tool's source directory, **Options → Program preferences → File dialogs** chooses the Textual browser (default), the tkinter dialog (with console fallback if unavailable), or a direct console path prompt. Other call sites still use `ask.ask_file_path()` or `ask.ask_dir_path()` independently of this setting.

## Layers

| Layer | Where | Role |
|---|---|---|
| `PickSpec` | [pick_spec.py](<../tts_audiobook_tool/textual/fspicker/pick_spec.py>) | The mode, as data: `Kind` (file/directory) × `Existence` (must exist / may exist / must not exist), plus filters, default suffix, overwrite confirmation and a `validate` callback. |
| `decide()` | same | Pure rules: typed text + current directory + spec → `Choose`, `Navigate`, `ConfirmOverwrite` or `Reject`. Holds the whole mode table. |
| `PickerScreen` | [picker_screen.py](<../tts_audiobook_tool/textual/fspicker/picker_screen.py>) | The only screen class. Lays out navigation, path input, filter and buttons; applies `decide()`'s result; runs the final `validate()`. Dismisses with a `Path` or `None`. |
| `PickerApp` / `run_picker()` | [picker_app.py](<../tts_audiobook_tool/textual/picker_app.py>) | Hosts one picker full-screen and prints the console lines around it. Returns a normalized `str`, or `""`. |
| `SoundPickerScreen` | [sound_picker_screen.py](<../tts_audiobook_tool/textual/sound_picker_screen.py>) | A per-type subclass: sound-file filters (`SOUND_FILTERS`, from `SOUND_FILES_LABEL` / `SOUND_FILE_SUFFIXES` in [constants.py](<../tts_audiobook_tool/constants.py>), shared with the tkinter `FILE_REQUESTOR_SOUND_TYPES`), and P to preview the highlighted file, with a key hint flush right in the header. |
| `ask_*_path()` | eg [text_menu.py](<../tts_audiobook_tool/menus/text_menu.py>) (EPUB and text import, differing only in file filter), [project_menu.py](<../tts_audiobook_tool/menus/project_menu.py>) (existing project directory), `VoiceMenuShared.ask_sound_file_path` in [voice_menu_shared.py](<../tts_audiobook_tool/menus/voice/voice_menu_shared.py>) (any sound file, with `SoundPickerScreen`; used for voice samples and the speed-up tool), `_ask_file_path` in [enhance_flow.py](<../tts_audiobook_tool/enhance/enhance_flow.py>) (enhance source audiobook, with `SoundPickerScreen`; text/EPUB source) | Per-use entry points: build a spec and a screen, then `run_picker()`. |

The four usual modes are the `PickSpec` factories: `choose_file()`, `new_file()`, `choose_directory()`, `new_directory()`. The picker never creates anything. "New" modes only return a path; the caller creates or writes it.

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

The dialog fills the screen without a border. At its top, `#header` (sized to its contents, above a dim rule) holds `#header-main` on the left, with the title line, which `set_header_text()` replaces, and `#header-extras` flush right (eg a key hint; takes no space while empty). Errors show in `#error`, a line above the input bar that is blank while empty.

`compose()` is split into sections: `compose_header` (inside `#header-main`; the title), `compose_header_extras` (inside `#header-extras`; empty), `compose_current_directory`, `compose_navigation`, `compose_side` (empty), `compose_input`, `compose_input_extras` (file filter), `compose_buttons`, `compose_footer` (empty). Override one to add widgets, using `yield from super().compose_x()` to keep the base's, or to replace it. Subclass `DEFAULT_CSS` and `BINDINGS` merge with the base's. Textual runs each class's own handlers (eg `on_mount`, and `@on` handlers) along the MRO, so a subclass handler adds to the base's and must not call `super()`'s.

Required widgets: a subclass may move, wrap or restyle these but must keep them with their ids: `#dialog`, `#header`, `#header-text`, `#error`, `#navigation`, `#path-input`, `#select`, `#cancel`. The base looks up widgets and handles their events by id only, so a subclass can add its own `Input`, `Select` or `Button` without triggering filtering or confirmation.

The highlighted directory-list entry is mirrored in the reactive `PickerScreen.highlighted_path`. A preview can follow it with `watch_highlighted_path` in the subclass, or `self.watch(self.screen, "highlighted_path", ...)` in a widget. Messages bubble up, so a sibling widget wouldn't see the list's `Highlighted` messages directly.

## Confirm rules

Enter in the path input, or the select button, runs `decide()`. Empty (or whitespace-only) input means the directory shown, except that Enter on it in a file picker does nothing.

- A typed directory other than the one shown is navigated to. In directory modes, the select button chooses it directly instead.
- File modes reject a directory ("A file must be chosen"). Directory modes reject a file ("Not a directory").
- `MUST_EXIST` rejects missing paths. Other modes accept a missing path whose parent directory exists.
- `MUST_NOT_EXIST` rejects existing paths. `new_file()` asks for a second confirmation before returning an existing file. Editing the input or navigating cancels that confirmation.
- `default_suffix` is appended to a typed file name that has no suffix and doesn't exist.

A start location that doesn't exist (eg, a deleted project) falls back to its nearest existing ancestor.
