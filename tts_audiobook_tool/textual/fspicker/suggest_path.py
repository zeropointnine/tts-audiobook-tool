"""Provides a suggester for paths."""

##############################################################################
# Backward compatibility.
from __future__ import annotations

##############################################################################
# Python imports.
import glob
import os
from collections.abc import Callable
from pathlib import Path

##############################################################################
# Textual imports.
from textual.suggester import Suggester

##############################################################################
# Local imports.
from .safe_tests import is_dir

_SEPARATORS = tuple(sep for sep in (os.sep, os.altsep, "/") if sep)


##############################################################################
class SuggestPath(Suggester):
    """A textual `Input` suggester that suggests a path.

    The suggestion is the typed text plus the remainder of the first matching
    directory entry's name, so it keeps whatever form the user typed
    (relative, absolute, `~`, either separator).
    """

    def __init__(
        self,
        *,
        root: str | Path = ".",
        include: Callable[[Path], bool] | None = None,
    ) -> None:
        """Initialise the suggester

        Args:
            root: The directory that relative input is resolved against.
            include: Optional test an entry must pass to be suggested.
        """
        super().__init__(use_cache=False, case_sensitive=True)
        self.root = Path(root)
        """The root directory to work from when taking suggestions."""
        self.include = include
        """Optional test an entry must pass to be suggested."""

    async def get_suggestion(self, value: str) -> str | None:
        """Get a suggested completion for the given value.

        Args:
            value: The value to make a suggestion for.

        Returns:
            A suggested completion, or `None` if none could be made.
        """
        if not value:
            return None
        try:
            typed = Path(value).expanduser()
            path = typed if typed.is_absolute() else self.root / typed

            # A trailing separator means "complete inside this directory"
            if value.endswith(_SEPARATORS):
                parent, stem = path, ""
            else:
                if path.exists():
                    return None  # Already complete
                parent, stem = path.parent, path.name

            # Escaped so that names containing [ ] * ? match literally
            candidates = [
                candidate
                for candidate in parent.glob(f"{glob.escape(stem)}*")
                if (stem.startswith(".") or not candidate.name.startswith("."))
                and (self.include is None or self.include(candidate))
            ]
        # RuntimeError: `~` with no home directory. ValueError: a character no
        # path may contain, eg NUL (pathlib's own tests swallow it, but don't rely on that)
        except (OSError, RuntimeError, ValueError):
            return None
        if not candidates:
            return None

        # Same order as the directory list: directories first, then by name
        match = min(candidates, key=lambda entry: (not is_dir(entry), entry.name.lower()))
        return value + match.name[len(stem):]


### suggest_path.py ends here
