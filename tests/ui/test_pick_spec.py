"""The picker's mode table: `PickSpec` and `decide()`, without any UI."""
import errno
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tts_audiobook_tool.textual.fspicker import Existence, Filters, Kind, PickSpec
from tts_audiobook_tool.textual.fspicker.pick_spec import (
    Choose,
    ConfirmOverwrite,
    Errors,
    Navigate,
    Reject,
    decide,
)
from tts_audiobook_tool.textual.fspicker import PickerScreen, picker_screen
from tts_audiobook_tool.textual.fspicker.picker_screen import nearest_existing_directory


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """tmp_path/{sub/, notes.txt}"""
    (tmp_path / "sub").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    return tmp_path


def _enter(spec: PickSpec, typed: str, current: Path) -> object:
    return decide(spec, typed, current, from_button=False)


def _button(spec: PickSpec, typed: str, current: Path) -> object:
    return decide(spec, typed, current, from_button=True)


def test_factories_map_to_kind_and_existence() -> None:
    assert (PickSpec.choose_file().kind, PickSpec.choose_file().existence) == (Kind.FILE, Existence.MUST_EXIST)
    assert PickSpec.new_file().existence is Existence.MAY_EXIST
    assert PickSpec.new_file(allow_existing=False).existence is Existence.MUST_NOT_EXIST
    assert PickSpec.choose_directory().existence is Existence.MUST_EXIST
    assert PickSpec.new_directory().existence is Existence.MAY_EXIST
    assert PickSpec.new_directory(allow_existing=False).existence is Existence.MUST_NOT_EXIST
    # Overwrite confirmation only makes sense when existing files are allowed
    assert PickSpec.new_file().confirm_overwrite
    assert not PickSpec.new_file(allow_existing=False).confirm_overwrite


def test_spec_rejects_options_that_do_not_apply() -> None:
    with pytest.raises(ValueError):
        PickSpec(Kind.DIRECTORY, filters=Filters(("All", lambda _p: True)))
    with pytest.raises(ValueError):
        PickSpec(Kind.DIRECTORY, default_suffix=".m4b")
    with pytest.raises(ValueError):
        PickSpec(Kind.FILE, default_suffix="m4b")
    with pytest.raises(ValueError):
        PickSpec(Kind.FILE, Existence.MUST_EXIST, confirm_overwrite=True)
    # Probing creation only makes sense where a new directory may be picked
    with pytest.raises(ValueError):
        PickSpec(Kind.FILE, Existence.MAY_EXIST, probe_create=True)
    with pytest.raises(ValueError):
        PickSpec(Kind.DIRECTORY, Existence.MUST_EXIST, probe_create=True)
    # A directory made in the picker exists, so it must be pickable as such
    with pytest.raises(ValueError):
        PickSpec(Kind.FILE, Existence.MAY_EXIST, offer_mkdir=True)
    with pytest.raises(ValueError):
        PickSpec.new_directory(allow_existing=False, offer_mkdir=True)
    PickSpec(Kind.DIRECTORY, Existence.MUST_EXIST, offer_mkdir=True)  # choosing an existing one: fine


# --- Every mode: a typed directory other than the one shown is navigated to on Enter

@pytest.mark.parametrize("spec", [
    PickSpec.choose_file(), PickSpec.new_file(), PickSpec.choose_directory(), PickSpec.new_directory(),
])
def test_enter_on_other_directory_navigates(tree: Path, spec: PickSpec) -> None:
    assert _enter(spec, "sub", tree) == Navigate(tree / "sub")


# --- Choose file

def test_choose_file(tree: Path) -> None:
    spec = PickSpec.choose_file()
    assert _enter(spec, "notes.txt", tree) == Choose(tree / "notes.txt")
    assert _enter(spec, "", tree) == Reject(Errors.FILE_REQUIRED)
    assert _enter(spec, "missing.txt", tree) == Reject(Errors.FILE_MUST_EXIST)
    # The button doesn't pick directories in file pickers; it navigates like Enter
    assert _button(spec, "sub", tree) == Navigate(tree / "sub")


# --- New file

def test_new_file(tree: Path) -> None:
    spec = PickSpec.new_file()
    assert _enter(spec, "out.txt", tree) == Choose(tree / "out.txt")
    assert _enter(spec, "notes.txt", tree) == ConfirmOverwrite(tree / "notes.txt")
    assert _enter(spec, "nodir/out.txt", tree) == Reject(Errors.PARENT_MUST_EXIST)
    assert _enter(spec, "", tree) == Reject(Errors.FILE_REQUIRED)


def test_new_file_without_confirmation_or_replacement(tree: Path) -> None:
    assert _enter(PickSpec.new_file(confirm_overwrite=False), "notes.txt", tree) == Choose(tree / "notes.txt")
    assert _enter(PickSpec.new_file(allow_existing=False), "notes.txt", tree) == Reject(Errors.FILE_EXISTS)


def test_default_suffix_applies_only_to_missing_suffixless_names(tree: Path) -> None:
    spec = PickSpec.new_file(default_suffix=".m4b")
    assert _enter(spec, "book", tree) == Choose(tree / "book.m4b")
    assert _enter(spec, "book.flac", tree) == Choose(tree / "book.flac")
    (tree / "README").write_text("x")
    # An existing suffixless file is taken as typed
    assert _enter(spec, "README", tree) == ConfirmOverwrite(tree / "README")


# --- Choose directory

def test_choose_directory(tree: Path) -> None:
    spec = PickSpec.choose_directory()
    assert _enter(spec, "", tree) == Choose(tree)
    assert _button(spec, "sub", tree) == Choose(tree / "sub")
    assert _enter(spec, "notes.txt", tree) == Reject(Errors.NOT_A_DIRECTORY)
    assert _enter(spec, "missing", tree) == Reject(Errors.DIRECTORY_MUST_EXIST)


# --- New directory

def test_new_directory(tree: Path) -> None:
    spec = PickSpec.new_directory()
    assert _enter(spec, "fresh", tree) == Choose(tree / "fresh")
    assert _enter(spec, "", tree) == Choose(tree)  # an existing one is fine
    assert _enter(spec, "a/b", tree) == Reject(Errors.PARENT_MUST_EXIST)
    assert _enter(spec, "notes.txt", tree) == Reject(Errors.NOT_A_DIRECTORY)
    assert not (tree / "fresh").exists()  # deciding never creates anything


def test_new_directory_that_must_not_exist(tree: Path) -> None:
    spec = PickSpec.new_directory(allow_existing=False)
    assert _enter(spec, "", tree) == Reject(Errors.DIRECTORY_EXISTS)
    assert _button(spec, "sub", tree) == Reject(Errors.DIRECTORY_EXISTS)
    assert _enter(spec, "fresh", tree) == Choose(tree / "fresh")


def test_typed_forms_resolve(tree: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tree))
    spec = PickSpec.choose_file()
    assert _enter(spec, "~/notes.txt", tree / "sub") == Choose(tree / "notes.txt")
    assert _enter(spec, str(tree / "notes.txt"), tree / "sub") == Choose(tree / "notes.txt")
    assert _enter(spec, "../notes.txt", tree / "sub") == Choose(tree / "notes.txt")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows drops trailing spaces from names")
def test_surrounding_spaces_are_part_of_the_name(tree: Path) -> None:
    # Spaces are legal at either end of a name, so typed text isn't trimmed
    (tree / " padded.txt ").write_text("x")
    spec = PickSpec.choose_file()
    assert _enter(spec, " padded.txt ", tree) == Choose(tree / " padded.txt ")
    assert _enter(spec, "padded.txt", tree) == Reject(Errors.FILE_MUST_EXIST)
    assert _enter(spec, " notes.txt", tree) == Reject(Errors.FILE_MUST_EXIST)
    assert _enter(PickSpec.new_file(), "notes.txt ", tree) == Choose(tree / "notes.txt ")


@pytest.mark.parametrize("spec", [
    PickSpec.choose_file(), PickSpec.new_file(default_suffix=".m4b"), PickSpec.choose_directory(), PickSpec.new_directory(),
])
@pytest.mark.parametrize("typed", ["a\x00b", "a\x00b/c", "sub/\x00", "~\x00"])
def test_nul_is_rejected_not_raised(tree: Path, spec: PickSpec, typed: str) -> None:
    # No path may contain NUL; Python raises ValueError for one, which must
    # become an in-dialog error rather than escape and close the picker
    assert _button(spec, typed, tree) == Reject(Errors.INVALID_CHARACTER)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has its own name-length limits and errors")
@pytest.mark.parametrize("spec", [
    PickSpec.choose_file(), PickSpec.new_file(default_suffix=".m4b"), PickSpec.choose_directory(), PickSpec.new_directory(),
])
def test_too_long_name_is_rejected_not_raised(tree: Path, spec: PickSpec) -> None:
    # The OS refuses even to look up a name over 255 bytes (ENAMETOOLONG);
    # its short reason shows, without the path, rather than closing the picker
    reason = os.strerror(errno.ENAMETOOLONG)
    assert _button(spec, "a" * 256, tree) == Reject(reason)
    assert _enter(spec, "a" * 256, tree) == Reject(reason)
    if spec.default_suffix:
        # A name within the limit as typed can exceed it with the suffix added
        assert _enter(spec, "a" * 253, tree) == Reject(reason)


@pytest.fixture
def locked_sub(tree: Path, request) -> Iterator[Path]:
    """tree/sub with only the permissions given by the test's `mode` parameter."""
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("needs POSIX permissions, enforced (not root)")
    sub = tree / "sub"
    sub.chmod(request.param)
    yield sub
    sub.chmod(0o700)


@pytest.mark.parametrize("locked_sub", [0o000, 0o300, 0o600], indirect=True, ids=["none", "no-read", "no-search"])
@pytest.mark.parametrize("spec", [PickSpec.choose_directory(), PickSpec.new_directory()])
def test_directory_that_cannot_be_opened_is_not_chosen(tree: Path, locked_sub: Path, spec: PickSpec) -> None:
    # The picker can't list it (or its entries), and the caller couldn't use
    # it either; it can still be opened in the list, to see why
    refused = Reject(Errors.DIRECTORY_INACCESSIBLE)
    assert _enter(spec, "", locked_sub) == refused
    assert _button(spec, "sub", tree) == refused
    assert _enter(spec, "sub", tree) == Navigate(locked_sub)
    assert _enter(spec, "", tree) == Choose(tree)  # its parent is unaffected


def test_outer_quotes_are_dropped_as_in_the_console(tree: Path) -> None:
    # Pasted paths often come quoted; like the console prompt, one matching
    # pair is removed, so a quoted name isn't created with the quotes in it
    assert _enter(PickSpec.choose_file(), f'"{tree / "notes.txt"}"', tree) == Choose(tree / "notes.txt")
    assert _enter(PickSpec.choose_file(), "'notes.txt'", tree) == Choose(tree / "notes.txt")
    assert _enter(PickSpec.new_directory(), '"My Book"', tree) == Choose(tree / "My Book")
    assert _enter(PickSpec.choose_directory(), "''", tree) == Choose(tree)
    # Unmatched or inner quotes are part of the name
    assert _enter(PickSpec.new_directory(), "'My Book\"", tree) == Choose(tree / "'My Book\"")
    assert _enter(PickSpec.new_directory(), "Bob's Book", tree) == Choose(tree / "Bob's Book")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_file_modes_reject_entries_the_list_hides(tree: Path) -> None:
    # The list shows only directories and regular files; typing a FIFO's name
    # mustn't pick it either (reading one with no writer blocks, and writing
    # one in place of a new file isn't saving a file)
    os.mkfifo(tree / "pipe")
    assert _enter(PickSpec.choose_file(), "pipe", tree) == Reject(Errors.NOT_A_FILE)
    assert _enter(PickSpec.new_file(), "pipe", tree) == Reject(Errors.NOT_A_FILE)
    assert _enter(PickSpec.new_file(allow_existing=False), "pipe", tree) == Reject(Errors.FILE_EXISTS)
    # A link to a regular file is still a file
    (tree / "link.txt").symlink_to(tree / "notes.txt")
    assert _enter(PickSpec.choose_file(), "link.txt", tree) == Choose(tree / "link.txt")


def test_whitespace_only_counts_as_empty(tree: Path) -> None:
    # The one exception to keeping spaces: blank input means the directory shown
    assert _enter(PickSpec.choose_directory(), "   ", tree) == Choose(tree)
    assert _enter(PickSpec.new_file(), " ", tree) == Reject(Errors.FILE_REQUIRED)


def test_nearest_existing_directory(tmp_path: Path, monkeypatch) -> None:
    # A stale or not-yet-created start location falls back to its nearest existing ancestor
    assert nearest_existing_directory(tmp_path / "gone" / "deeper") == tmp_path
    assert nearest_existing_directory(tmp_path / "notes.txt") == tmp_path


def test_start_location_defaults_to_home(tmp_path: Path, monkeypatch) -> None:
    # No location (eg, nothing remembered) starts at home, not cwd (the app's
    # install directory when started by launch.py); as does a location with no
    # existing ancestor (eg, a missing Windows drive)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(tmp_path)
    assert nearest_existing_directory("") == home
    assert PickerScreen(PickSpec.choose_directory())._location == home
    monkeypatch.setattr(picker_screen, "is_dir", lambda path: path == home)
    assert nearest_existing_directory(tmp_path / "gone") == home


# --- Links: the picked path is the one selected, not the link's target

def _symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as error:  # eg, Windows without the symlink privilege
        pytest.skip(f"can't create symlinks: {error}")


def test_link_to_file_is_picked_by_its_own_name(tree: Path) -> None:
    # A visible `book.m4b` linking to a suffixless file: validators (eg, the
    # ABR file type check) and callers see the link's name and directory
    (tree / "blob").write_text("x")
    _symlink(tree / "book.m4b", tree / "blob")
    assert _enter(PickSpec.choose_file(), "book.m4b", tree) == Choose(tree / "book.m4b")
    assert _enter(PickSpec.new_file(), "book.m4b", tree) == ConfirmOverwrite(tree / "book.m4b")


def test_paths_through_a_linked_directory_keep_the_link(tree: Path) -> None:
    # `..` is removed as text, as with a shell's `cd`: `elsewhere/..` is the
    # directory holding the link, not the parent of its target (tree/deep)
    (tree / "deep" / "real").mkdir(parents=True)
    (tree / "deep" / "real" / "clip.wav").write_text("x")
    _symlink(tree / "elsewhere", tree / "deep" / "real", directory=True)
    linked = tree / "elsewhere"
    assert _enter(PickSpec.choose_file(), "elsewhere", tree) == Navigate(linked)
    assert _button(PickSpec.choose_directory(), "elsewhere", tree) == Choose(linked)
    assert _enter(PickSpec.choose_directory(), "", linked) == Choose(linked)
    assert _enter(PickSpec.choose_file(), "elsewhere/clip.wav", tree) == Choose(linked / "clip.wav")
    assert _enter(PickSpec.choose_file(), "../notes.txt", linked) == Choose(tree / "notes.txt")


@pytest.mark.parametrize("spec", [
    PickSpec.choose_file(), PickSpec.new_file(), PickSpec.new_directory(), PickSpec.new_directory(allow_existing=False),
])
def test_broken_link_is_rejected(tree: Path, spec: PickSpec) -> None:
    # Choosing it, or writing or creating through it, would land on its
    # target, somewhere other than the name picked
    _symlink(tree / "dangling", tree / "sub" / "missing", directory=spec.picks_directories)
    assert _button(spec, "dangling", tree) == Reject(Errors.BROKEN_LINK)
    assert not (tree / "sub" / "missing").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="needs a case-insensitive filesystem")
def test_directory_shown_typed_in_another_case_is_picked_as_shown(tree: Path) -> None:
    assert _enter(PickSpec.choose_directory(), str(tree / "SUB"), tree / "sub") == Choose(tree / "sub")
