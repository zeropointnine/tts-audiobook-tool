# Vendored: textual-fspicker

- Upstream: https://github.com/davep/textual-fspicker
- Version: 1.0.1 (tag `v1.0.1`, commit `e3d8d55baa5f87c8ddb9a23cfcf188957ac087d9`)
- Source path: `src/textual_fspicker/` (plus root `LICENSE`)
- License: MIT (see `LICENSE`)

The initial commit ("vendor textual-fspicker 1.0.1") contains the upstream
files unmodified. This copy is owned and edited freely; it isn't kept in sync
with upstream.

## Notable local changes

- `__init__.py`: hard-code `__version__` instead of reading it from installed
  package metadata (`importlib.metadata.version`), which doesn't exist for a
  vendored copy.
- Removed `__main__.py` (upstream demo app; imports the package by its
  upstream name `textual_fspicker`).
- Removed `file_save.py` (`FileSave`); not needed.
- `FileSystemPickerScreen` (`base_dialog.py`), `BaseFileDialog`
  (`file_dialog.py`), `FileOpen` (`file_open.py`) and `SelectDirectory`
  (`select_directory.py`) replaced by one `PickerScreen`
  (`picker_screen.py`) configured by a `PickSpec` (`pick_spec.py`): file or
  directory, and must exist / may exist / must not exist. Confirm rules for
  all modes are in the pure `decide()`. The screen composes in overridable
  sections and queries/handles its own widgets by id only. Button labels are
  plain strings (no format callables). See
  [docs-dev/path-pickers.md](<../../../docs-dev/path-pickers.md>).
- Files in the list: Enter or a double click confirms the file directly
  (same rules as Enter in the path input), leaving the input and focus alone.
  `DirectoryNavigation.Selected` is posted for Enter and double clicks only.
  A single click that neither selects nor opens posts
  `DirectoryNavigation.Clicked`; the screen fills the input with the entry's
  name if the picker could pick it, leaving focus on the list. Upstream filled
  the input and focused it on any selection.
- `DirectoryNavigation` scanning: navigating clears the list to a disabled
  `...` placeholder until the new location's scan finishes (`is_scanning`),
  so the previous location's rows can't be picked meanwhile. A scan works on
  its own copies (location, flags, entry list) and publishes only if no newer
  scan has started. Upstream left the old rows actionable and let a
  superseded scan leak entries into the new listing.
- The list sorts case-insensitively within each group (directories first):
  the sort key folds names (`casefold()`), with the raw name as tiebreaker, so
  eg "Apple" and "apricot" interleave. Upstream sorted on the raw name, which
  compares by code point: every upper-case name came first, before any
  lower-case one. Tab completion already matched case-insensitively
  (`suggest_path.py`); now the listing agrees with it.
- Links aren't followed: typed paths and directories opened from the list
  are made absolute with `.`/`..` removed as text (`absolute_path` in
  `pick_spec.py`), so a pick keeps the path the user selected. Upstream
  called `Path.resolve()`, returning a symlink's target instead.
- Typed paths aren't trimmed: spaces at either end are part of the name.
  Whitespace-only input counts as empty (the directory shown). One pair of
  matching outer quotes is dropped, as in the app's console path prompt (a
  pasted path often has them); a clicked name that has them is filled in as
  `./name`, like one starting with `~`.
- File modes pick regular files only (or links to them), as the list shows:
  a typed FIFO, socket or device is rejected.
- Enter on a typed directory goes there; Enter again (empty input) chooses
  it in directory modes. The select button chooses a typed directory
  directly in directory modes.
- `SuggestPath`: escapes glob characters (`[ ]` in app file names), suggests
  directories first then by name, takes an `include` filter (directory mode:
  directories only; file mode: the active file filter), expands `~`, skips
  hidden entries unless a dot is typed, and completes by appending to the
  typed text (no `/`-based prefix stripping). Navigating clears the input's
  pending suggestion along with moving the suggester's root, so Right can't
  accept a completion made against the previous directory.
- `DriveNavigation` (Windows) leaves no drive highlighted for a location
  whose drive has no entry (eg, a UNC share or `\\?\` path). Upstream raised
  `OptionDoesNotExist`, closing the app.
- `safe_tests` swallow any `OSError` (eg, a disconnected network share), not
  just `PermissionError`, keeping each test's "can't tell" answer.
- `DirectoryNavigation` scan failures: any `OSError` from listing (eg, a
  dropped share, a directory deleted meanwhile) posts `ScanFailed` with the
  error, and the picker shows its reason. Replaces the `PermissionError`
  message; upstream let other errors escape the worker, closing the app.
