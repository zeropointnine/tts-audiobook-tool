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

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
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

    The picker never creates anything; it only returns a path, and the caller
    creates or writes it.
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

    def __post_init__(self) -> None:
        if self.kind is Kind.DIRECTORY and (self.filters or self.default_suffix):
            raise ValueError("filters and default_suffix only apply to file pickers")
        if self.default_suffix and not self.default_suffix.startswith("."):
            raise ValueError(f"default_suffix must start with '.': {self.default_suffix!r}")
        if self.confirm_overwrite and not (
            self.kind is Kind.FILE and self.existence is Existence.MAY_EXIST
        ):
            raise ValueError("confirm_overwrite only applies to new-file pickers that allow existing files")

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
        cls, *, allow_existing: bool = True, validate: Validator | None = None
    ) -> PickSpec:
        """A directory to be created: new, or (if `allow_existing`) an existing one to use."""
        return cls(
            Kind.DIRECTORY,
            Existence.MAY_EXIST if allow_existing else Existence.MUST_NOT_EXIST,
            validate=validate,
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
    """Error messages produced by `decide()`."""

    PERMISSION = "Permission error"
    FILE_REQUIRED = "A file must be chosen"
    FILE_MUST_EXIST = "The file must exist"
    FILE_EXISTS = "The file already exists"
    NOT_A_DIRECTORY = "Not a directory"
    DIRECTORY_MUST_EXIST = "The directory must exist"
    DIRECTORY_EXISTS = "The directory already exists"
    PARENT_MUST_EXIST = "The parent directory must exist"


def resolve_typed_path(typed: str, current: Path) -> Path:
    """Turn typed text into an absolute path; empty means the current directory.

    Text is used as typed (spaces at either end are part of a name), except
    that whitespace-only counts as empty.

    Raises `RuntimeError` (eg, `~` with no home directory) or `OSError`.
    """
    if not typed.strip():
        return current.resolve()
    if typed.startswith("~"):
        return MakePath.of(typed).expanduser().resolve()
    return (current / typed).resolve()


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
        current = current.resolve()
    except (RuntimeError, OSError) as error:
        return Reject(str(error))
    try:
        return _decide(spec, target, current, from_button=from_button)
    except PermissionError:
        return Reject(Errors.PERMISSION)


def _decide(spec: PickSpec, target: Path, current: Path, *, from_button: bool) -> Decision:
    picks_directories = spec.picks_directories

    if target.is_dir():
        if target != current and not (from_button and picks_directories):
            return Navigate(target)
        if not picks_directories:
            return Reject(Errors.FILE_REQUIRED)
        if spec.existence is Existence.MUST_NOT_EXIST:
            return Reject(Errors.DIRECTORY_EXISTS)
        return Choose(target)

    if spec.default_suffix and not target.suffix and not target.exists():
        target = target.with_name(target.name + spec.default_suffix)
        if target.is_dir():
            return Reject(Errors.FILE_REQUIRED)

    if target.exists():
        if picks_directories:
            return Reject(Errors.NOT_A_DIRECTORY)
        if spec.existence is Existence.MUST_NOT_EXIST:
            return Reject(Errors.FILE_EXISTS)
        if spec.confirm_overwrite:
            return ConfirmOverwrite(target)
        return Choose(target)

    if spec.existence is Existence.MUST_EXIST:
        return Reject(Errors.DIRECTORY_MUST_EXIST if picks_directories else Errors.FILE_MUST_EXIST)
    if not target.parent.is_dir():
        return Reject(Errors.PARENT_MUST_EXIST)
    return Choose(target)
