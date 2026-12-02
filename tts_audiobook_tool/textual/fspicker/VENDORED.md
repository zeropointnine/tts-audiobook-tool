# Vendored: textual-fspicker

- Upstream: https://github.com/davep/textual-fspicker
- Version: 1.0.1 (tag `v1.0.1`, commit `e3d8d55baa5f87c8ddb9a23cfcf188957ac087d9`)
- Source path: `src/textual_fspicker/` (plus root `LICENSE`)
- License: MIT (see `LICENSE`)

The initial commit ("vendor textual-fspicker 1.0.1") contains the upstream
files unmodified. Diff against that commit to see local changes.

## Local changes

- `__init__.py`: hard-code `__version__` instead of reading it from installed
  package metadata (`importlib.metadata.version`), which doesn't exist for a
  vendored copy.
- Removed `__main__.py` (upstream demo app; imports the package by its
  upstream name `textual_fspicker`).
