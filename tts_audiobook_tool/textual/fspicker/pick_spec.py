"""What a picker picks, and how a typed path is turned into a decision.

`PickSpec` is the picker's mode, as data: the kind of path (file or
directory) and whether it must already exist. Its four factories cover the
usual cases (choose a file, specify a new file, choose a directory, specify
a new directory). A screen is never subclassed to change mode; subclasses
change UI only.

`decide()` holds the confirm rules for every mode in one function, with no
UI dependency, so the whole mode table can be tested directly.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType
from typing import TypeAlias

from .path_filters import Filters
from .path_maker import MakePath


class Kind(Enum):
    """The kind of path a picker returns."""

    FILE = "file"
    DIRECTORY = "directory"


class Existence(Enum):
    """Whether the picked path must already exist."""

    MUST_EXIST = "must_exist"
    MAY_EXIST = "may_exist"
    """New or existing (eg, save, or an empty directory to use)."""
    MUST_NOT_EXIST = "must_not_exist"


Validator: TypeAlias = Callable[[Path], "str | None"]
"""A final check on a picked path: returns an error message, or `None` if acceptable."""


@dataclass(frozen=True)
class PickSpec:
    """The picker's mode. Prefer the factories over the constructor.

    The picker only returns a path, and the caller creates or writes it. The
    picker itself creates a directory only when the user explicitly asks
    (`offer_mkdir`), or briefly, to remove it again at once (`probe_create`).
    """

    kind: Kind
    existence: Existence = Existence.MUST_EXIST
    filters: Filters | None = None
    """File-type filters offered in the picker (files only)."""
    default_suffix: str = ""
    """Appended to a typed file name that has no suffix and doesn't exist (eg, ".m4b")."""
    confirm_overwrite: bool = False
    """Require a second confirmation before returning an existing file (new-file mode)."""
    validate: Validator | None = None
    """Domain check on the picked path, shown inline as an error if it fails."""
    probe_create: bool = False
    """New-directory pickers: before returning a directory that doesn't exist,
    create and remove it (see `probe.probe_create`), so a name the filesystem
    rejects is reported while the picker is open. Every pick, new or existing,
    is returned with its last component in the filesystem's canonical form
    (eg, its actual case on Windows; see `probe.canonical_path`), and
    `validate` sees that form."""
    offer_mkdir: bool = False
    """Directory pickers: offer a "New directory" button (and Ctrl+N), which
    really creates the named directory in the one shown, then opens it, so the
    usual confirm rules pick it."""

    def __post_init__(self) -> None:
        if self.kind is Kind.DIRECTORY and (self.filters or self.default_suffix):
            raise ValueError("filters and default_suffix only apply to file pickers")
        if self.default_suffix and not self.default_suffix.startswith("."):
            raise ValueError(f"default_suffix must start with '.': {self.default_suffix!r}")
        if self.confirm_overwrite and not (
            self.kind is Kind.FILE and self.existence is Existence.MAY_EXIST
        ):
            raise ValueError("confirm_overwrite only applies to new-file pickers that allow existing files")
        if self.probe_create and not (
            self.kind is Kind.DIRECTORY and self.existence is not Existence.MUST_EXIST
        ):
            raise ValueError("probe_create only applies to new-directory pickers")
        # A directory just made exists, so it can't then be picked where existing ones are refused
        if self.offer_mkdir and not (
            self.kind is Kind.DIRECTORY and self.existence is not Existence.MUST_NOT_EXIST
        ):
            raise ValueError("offer_mkdir only applies to directory pickers that accept existing directories")

    @property
    def picks_directories(self) -> bool:
        return self.kind is Kind.DIRECTORY

    @classmethod
    def choose_file(
        cls, *, filters: Filters | None = None, validate: Validator | None = None
    ) -> PickSpec:
        """An existing file."""
        return cls(Kind.FILE, Existence.MUST_EXIST, filters=filters, validate=validate)

    @classmethod
    def new_file(
        cls,
        *,
        filters: Filters | None = None,
        default_suffix: str = "",
        allow_existing: bool = True,
        confirm_overwrite: bool = True,
        validate: Validator | None = None,
    ) -> PickSpec:
        """A file to be written: new, or (if `allow_existing`) one to replace."""
        return cls(
            Kind.FILE,
            Existence.MAY_EXIST if allow_existing else Existence.MUST_NOT_EXIST,
            filters=filters,
            default_suffix=default_suffix,
            confirm_overwrite=confirm_overwrite and allow_existing,
            validate=validate,
        )

    @classmethod
    def choose_directory(cls, *, validate: Validator | None = None) -> PickSpec:
        """An existing directory."""
        return cls(Kind.DIRECTORY, Existence.MUST_EXIST, validate=validate)

    @classmethod
    def new_directory(
        cls,
        *,
        allow_existing: bool = True,
        validate: Validator | None = None,
        probe_create: bool = False,
        offer_mkdir: bool = False,
    ) -> PickSpec:
        """A directory to be created: new, or (if `allow_existing`) an existing one to use."""
        return cls(
            Kind.DIRECTORY,
            Existence.MAY_EXIST if allow_existing else Existence.MUST_NOT_EXIST,
            validate=validate,
            probe_create=probe_create,
            offer_mkdir=offer_mkdir,
        )


# --- Decisions


@dataclass(frozen=True)
class Choose:
    """Return this path (after the screen's final validation)."""

    path: Path


@dataclass(frozen=True)
class Navigate:
    """Show this directory and keep picking."""

    path: Path


@dataclass(frozen=True)
class ConfirmOverwrite:
    """The path is an existing file; return it only if confirmed again."""

    path: Path


@dataclass(frozen=True)
class Reject:
    """Stay put and show this error."""

    message: str


Decision: TypeAlias = Choose | Navigate | ConfirmOverwrite | Reject


class Errors:
    """Error messages produced by `decide()`, `check_directory_name()` and the probe."""

    PERMISSION = "Permission error"
    FILE_REQUIRED = "A file must be chosen"
    FILE_MUST_EXIST = "The file must exist"
    FILE_EXISTS = "The file already exists"
    NOT_A_DIRECTORY = "Not a directory"
    NOT_A_FILE = "Not a regular file"
    DIRECTORY_MUST_EXIST = "The directory must exist"
    DIRECTORY_EXISTS = "The directory already exists"
    DIRECTORY_INACCESSIBLE = "The directory can't be opened (permission denied)"
    PARENT_MUST_EXIST = "The parent directory must exist"
    BROKEN_LINK = "That name is a broken link"
    INVALID_CHARACTER = "The path contains an invalid character"
    """The OS can't even be asked about it (eg, an embedded NUL)."""
    NAME_HAS_SEPARATOR = "Directory name cannot include a directory separator character"
    NAME_HAS_DRIVE = "Directory name cannot include a drive"
    NAME_INVALID = "Not a valid directory name"
    NAME_HIDDEN = "Directory name cannot start with a dot (it would be hidden)"
    NAME_EXISTS = "A file or directory with that name already exists"


def os_error_message(error: OSError) -> str:
    """What to show for an `OSError`: its short reason, without the path.

    Eg, ENAMETOOLONG for a name over 255 bytes on Linux, or "The network name
    cannot be found" for a share that's gone.
    """
    if isinstance(error, PermissionError):
        return Errors.PERMISSION
    return error.strerror or str(error)


def check_directory_name(name: str, pathmod: ModuleType = os.path) -> str | None:
    """Check that `name` is a plain directory name, not a path: an error message, or `None`.

    Only the shape is checked (one path component, naming a new entry); whether
    the filesystem accepts the name is left to creating it (`probe.make_directory`).

    Args:
        name: The name, already trimmed.
        pathmod: The path grammar to check against (`ntpath` or `posixpath`);
            the running OS's by default.
    """
    if any(sep in name for sep in (pathmod.sep, pathmod.altsep) if sep):
        return Errors.NAME_HAS_SEPARATOR
    # Dots and whitespace only: "." and ".." mean here and the parent, and the
    # rest (eg, "...", ". .") are legal on some systems but never sensible
    # (Windows drops trailing dots and spaces, leaving such a name empty)
    if all(char == "." or char.isspace() for char in name):
        return Errors.NAME_INVALID
    # A leading dot hides the directory by default, so it would seem to vanish
    # from listings: on Linux and macOS, and in this picker's own list on any OS
    if name.startswith("."):
        return Errors.NAME_HIDDEN
    # Eg, Windows "C:foo": no separator, but relative to drive C's current
    # directory, so joining it onto the directory shown would discard that
    if pathmod.splitdrive(name)[0]:
        return Errors.NAME_HAS_DRIVE
    return None


def absolute_path(path: Path) -> Path:
    """`path` made absolute, with `.` and `..` removed as text.

    Links are not followed: a path through a symlink (or a Windows junction)
    keeps naming the link, as the user selected it. So `link/..` is the
    directory holding the link, as with a shell's `cd`.
    """
    return MakePath.of(os.path.normpath(path.absolute()))


def same_location(a: Path, b: Path) -> bool:
    """Do two absolute paths name the same entry, by the OS's path grammar (eg, ignoring case on Windows)?"""
    return os.path.normcase(a) == os.path.normcase(b)


def strip_outer_quotes(typed: str) -> str:
    """`typed` without one pair of matching outer quotes, as a pasted path often has.

    Eg, Windows "Copy as path" adds double quotes, and Linux terminals wrap a
    dropped path with spaces in single quotes. Same rule as the console prompt
    (`text_util.strip_quotes_around_path_string`), so a name that really starts
    and ends with a quote can't be typed in either.
    """
    if len(typed) >= 2 and typed[0] == typed[-1] and typed[0] in "'\"":
        return typed[1:-1]
    return typed


def resolve_typed_path(typed: str, current: Path) -> Path:
    """Turn typed text into an absolute path; empty means the current directory.

    Text is used as typed (spaces at either end are part of a name), except
    that one pair of outer quotes is dropped (`strip_outer_quotes`) and
    whitespace-only counts as empty. Links are not followed (see
    `absolute_path`).

    Raises `RuntimeError` (eg, `~` with no home directory), `OSError`, or
    `ValueError` (a character no path may contain, eg NUL).
    """
    typed = strip_outer_quotes(typed)
    if "\x00" in typed:
        # Nothing below asks the OS (which would raise), and pathlib's checks
        # (eg, `is_dir()`) quietly answer False for it
        raise ValueError("embedded null character in path")
    if not typed.strip():
        return absolute_path(current)
    if typed.startswith("~"):
        return absolute_path(MakePath.of(typed).expanduser())
    return absolute_path(current / typed)


def decide(spec: PickSpec, typed: str, current: Path, *, from_button: bool) -> Decision:
    """What confirming `typed` (Enter, or the select button) should do.

    A typed directory other than the one shown is navigated to, except that a
    directory picker's select button chooses it directly. Confirming the
    directory shown (eg, Enter on an empty input) chooses it in directory
    pickers. Otherwise the path is checked against the spec's kind and
    existence rules.
    """
    try:
        target = resolve_typed_path(typed, current)
        current = absolute_path(current)
    except ValueError:
        # Python's own message ("lstat: embedded null character in path")
        # names a syscall, not the problem
        return Reject(Errors.INVALID_CHARACTER)
    except (RuntimeError, OSError) as error:
        return Reject(str(error))
    try:
        return _decide(spec, target, current, from_button=from_button)
    except OSError as error:
        # Anything the OS refuses to answer about
        return Reject(os_error_message(error))
    except ValueError:
        return Reject(Errors.INVALID_CHARACTER)


def _decide(spec: PickSpec, target: Path, current: Path, *, from_button: bool) -> Decision:
    picks_directories = spec.picks_directories

    if target.is_dir():
        is_current = same_location(target, current)
        if not is_current and not (from_button and picks_directories):
            return Navigate(target)
        if not picks_directories:
            return Reject(Errors.FILE_REQUIRED)
        if spec.existence is Existence.MUST_NOT_EXIST:
            return Reject(Errors.DIRECTORY_EXISTS)
        if not _can_open_directory(target):
            return Reject(Errors.DIRECTORY_INACCESSIBLE)
        # The directory shown, typed in another case, is picked as shown
        return Choose(current if is_current else target)

    if spec.default_suffix and not target.suffix and not target.exists():
        target = target.with_name(target.name + spec.default_suffix)
        if target.is_dir():
            return Reject(Errors.FILE_REQUIRED)

    # A link to nothing: neither picking it nor writing through it (which
    # would create its target, somewhere else) is what was asked for
    if os.path.lexists(target) and not target.exists():
        return Reject(Errors.BROKEN_LINK)

    if target.exists():
        if picks_directories:
            return Reject(Errors.NOT_A_DIRECTORY)
        if spec.existence is Existence.MUST_NOT_EXIST:
            return Reject(Errors.FILE_EXISTS)
        # Only what the list offers: eg, reading a FIFO with no writer blocks,
        # and a device such as /dev/zero never ends
        if not target.is_file():
            return Reject(Errors.NOT_A_FILE)
        if spec.confirm_overwrite:
            return ConfirmOverwrite(target)
        return Choose(target)

    if spec.existence is Existence.MUST_EXIST:
        return Reject(Errors.DIRECTORY_MUST_EXIST if picks_directories else Errors.FILE_MUST_EXIST)
    if not target.parent.is_dir():
        return Reject(Errors.PARENT_MUST_EXIST)
    return Choose(target)


def _can_open_directory(directory: Path) -> bool:
    """Can `directory` be listed and entered (eg, not `chmod 000`)?

    The picker shows such a directory empty, with a permission error, and the
    caller couldn't use it either. Whether it is writable is left to the
    caller (eg, a `validate` callback), since some pickers only read.

    Raises `OSError` for failures other than permissions.
    """
    try:
        with os.scandir(directory):  # Listing: read permission (Windows: the ACL)
            pass
    except PermissionError:
        return False
    # Entering: search permission (always granted on Windows, where it isn't a separate right)
    return os.access(directory, os.X_OK)
