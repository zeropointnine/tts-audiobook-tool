"""Support functions for doing safe filesystem tests.

This module provides some functions for performing tests on entries in the
filesystem in a way that swallows errors that we don't want causing the
application to crash on. Most often a [`PermissionError`][PermissionError],
but any [`OSError`][OSError] (eg, an unreachable or disconnected network
share, a stale mount) is better treated as "can't tell" than raised in UI code.
pathlib only swallows a few errors itself (eg, not found) before Python 3.14.
"""

##############################################################################
# Python imports.
from pathlib import Path


##############################################################################
def is_dir(location: Path) -> bool:
    """A safe version of [`is_dir`][pathlib.Path.is_dir].

    Args:
        location: The location to test.

    Returns:
        [`True`][True] if the location looks like a directory,
            [`False`][False] if not, or if it could not be determined.

    This function swallows [`OSError`][OSError] (eg, [`PermissionError`][PermissionError]) and just
    returns that the location isn't a directory.
    """
    try:
        return location.is_dir()
    except OSError:
        return False


##############################################################################
def is_file(location: Path) -> bool:
    """A safe version of [`is_file`][pathlib.Path.is_file].

    Args:
        location: The location to test.

    Returns:
        [`True`][True] if the location looks like a file or if it could not
            be determined, [`False`][False] it can be known it doesn't look like
            a file.

    This function swallows [`OSError`][OSError] (eg, [`PermissionError`][PermissionError]) and just
    returns that the location is a file.
    """
    try:
        return location.is_file()
    except OSError:
        return True


##############################################################################
def is_symlink(location: Path) -> bool:
    """A safe version of [`is_symlink`][pathlib.Path.is_symlink].

    Args:
        location: The location to test.

    Returns:
        [`True`][True] if the location looks like a symlink,
            [`False`][False] if not, or if it could not be determined.

    This function swallows [`OSError`][OSError] (eg, [`PermissionError`][PermissionError]) and just
    returns that the location isn't a symlink.
    """
    try:
        return location.is_symlink()
    except OSError:
        return False


### safe_tests.py ends here
