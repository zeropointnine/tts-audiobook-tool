"""Creating directories, for real (`make_directory`) or to ask the filesystem (`probe_create`).

No portable API says whether a name would be accepted on a given filesystem
(reserved characters and names differ by OS, and by filesystem: a FAT32 stick
on Linux, an NTFS drive under WSL, a network share). The only authoritative
answer is to try: `probe_create()` creates the directory and removes it again,
so it has no net effect on disk. Both report failures in the same words.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from .pick_spec import Errors


def canonical_path(path: Path) -> Path:
    """`path` with its last component as the filesystem records it, for an existing path.

    Eg, on Windows, the actual case of an existing directory typed in another
    case, or a name without the trailing dots or spaces Windows drops.

    Links are never followed: the rest of the path is kept as given (so a
    symlinked parent stays the link), and a last component that is itself a
    link (or a Windows junction or other reparse point) is returned unchanged,
    rather than as its target. Unchanged too if it can't be read.
    """
    try:
        if _is_link(path):
            return path
        return path.with_name(path.resolve(strict=True).name)
    except (OSError, RuntimeError, ValueError):  # ValueError: eg, a root, which has no name
        return path


def _is_link(path: Path) -> bool:
    """Is `path` itself a symlink, or (on Windows) a junction or other reparse point?"""
    st = os.lstat(path)
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def make_directory(path: Path) -> Path | str:
    """Create directory `path`, one level only (`os.mkdir`).

    Returns the new directory's canonical path (see `canonical_path`), or an
    error message giving the OS's short reason.
    """
    try:
        os.mkdir(path)
    except FileExistsError:
        # Eg, the same name in another case on a case-insensitive filesystem,
        # or something created since the picker looked
        return Errors.NAME_EXISTS
    except OSError as error:
        return f"Can't create directory: {error.strerror or error}"
    except ValueError:  # eg, an embedded NUL (`decide()` rejects it in typed paths)
        return Errors.INVALID_CHARACTER
    return canonical_path(path)


def probe_create(path: Path) -> Path | str:
    """Check that directory `path` (which must not exist) can be created, leaving nothing behind.

    Creates one level only, like the caller that later creates it for real.
    Returns what `make_directory` would.

    If the directory can't be removed again (eg, briefly locked by an indexer
    on Windows), it is left behind, empty, and its path is still returned:
    the name has been proven to work, and an existing empty directory is an
    acceptable pick.
    """
    result = make_directory(path)
    if isinstance(result, Path):
        try:
            os.rmdir(path)
        except OSError:
            pass
    return result
