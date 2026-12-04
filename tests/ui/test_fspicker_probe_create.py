"""`probe_create`: new directory names are tried on the filesystem while the picker is open."""
import os
from pathlib import Path

import pytest
from textual.widgets import Button, Static

from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.fspicker import picker_screen, probe
from tts_audiobook_tool.textual.fspicker.parts import DirectoryNavigation
from tts_audiobook_tool.textual.fspicker.pick_spec import Errors
from tts_audiobook_tool.textual.fspicker.probe import canonical_path, make_directory, probe_create
from tts_audiobook_tool.textual.picker_app import PickerApp
from textual_editor_stubs import run, wait_until


@pytest.fixture
def read_only_dir(tmp_path: Path):
    """A directory nothing can be created in (permissions don't bind root)."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    yield locked
    locked.chmod(0o700)


# --- probe_create itself

def test_probe_returns_canonical_path_and_leaves_nothing(tmp_path: Path) -> None:
    assert probe_create(tmp_path / "fresh") == (tmp_path / "fresh").resolve()
    assert not (tmp_path / "fresh").exists()


def test_probe_reports_the_os_short_reason(read_only_dir: Path) -> None:
    # The OS's strerror, not the full exception text with errno and path,
    # so the message fits the picker's one-line error area
    assert probe_create(read_only_dir / "fresh") == "Can't create directory: Permission denied"


def test_make_directory_keeps_it_and_returns_canonical_path(tmp_path: Path) -> None:
    assert make_directory(tmp_path / "fresh") == (tmp_path / "fresh").resolve()
    assert (tmp_path / "fresh").is_dir()


def test_probe_reports_an_existing_name_plainly(tmp_path: Path) -> None:
    # Eg, the same name in another case on a case-insensitive filesystem
    (tmp_path / "taken").mkdir()
    assert probe_create(tmp_path / "taken") == Errors.NAME_EXISTS


def test_probe_reports_nul_as_an_invalid_character(tmp_path: Path) -> None:
    # Normally rejected earlier by decide(); the probe stays safe on its own
    assert probe_create(tmp_path / "a\x00b") == Errors.INVALID_CHARACTER


def test_probe_returns_the_path_even_if_it_cannot_remove_it(monkeypatch, tmp_path: Path) -> None:
    # The name has been proven to work, and an existing empty directory is an
    # acceptable pick, so a failed removal is not an error
    real_rmdir = os.rmdir
    target = tmp_path / "fresh"

    def locked(path, *args, **kwargs) -> None:
        if Path(path) == target:
            raise PermissionError("in use")
        real_rmdir(path, *args, **kwargs)  # pytest's own cleanup uses os.rmdir too
    monkeypatch.setattr(probe.os, "rmdir", locked)
    assert probe_create(tmp_path / "fresh") == (tmp_path / "fresh").resolve()
    assert (tmp_path / "fresh").is_dir()


# --- In the picker

def _app(tmp_path: Path) -> PickerApp:
    return PickerApp(PickerScreen(PickSpec.new_directory(probe_create=True), tmp_path))


async def _loaded(pilot, app: PickerApp, location: Path) -> PickerScreen:
    screen = app.screen
    assert isinstance(screen, PickerScreen)
    nav = screen.query_one(DirectoryNavigation)
    await wait_until(pilot, lambda: nav.location == location and not nav.is_scanning, what="listing")
    return screen


def test_uncreatable_name_errors_in_dialog(read_only_dir: Path) -> None:
    app = _app(read_only_dir.parent)

    async def exercise() -> None:
        async with app.run_test() as pilot:
            screen = await _loaded(pilot, app, read_only_dir.parent)
            screen.path_input.value = "locked/fresh"
            screen.query_one("#select", Button).press()
            error = screen.query_one("#error", Static)
            await wait_until(pilot, lambda: str(error.content).startswith("Can't create directory:"), what="error")
            assert app.return_value is None

    run(exercise())


def test_picks_are_returned_in_canonical_form(monkeypatch, tmp_path: Path) -> None:
    # Whatever form the filesystem records (eg, Windows dropping a trailing dot,
    # or the actual case of an existing directory) is what the caller gets, for
    # new and existing directories alike. Faked here: Linux changes nothing.
    (tmp_path / "existing").mkdir()
    monkeypatch.setattr(picker_screen, "canonical_path", lambda path: path.with_name("Canon-" + path.name))
    monkeypatch.setattr(picker_screen, "probe_create", lambda path: path.with_name("Probed-" + path.name))
    results = []
    for typed in ("existing", "fresh"):
        app = _app(tmp_path)

        async def exercise() -> None:
            async with app.run_test() as pilot:
                screen = await _loaded(pilot, app, tmp_path)
                screen.path_input.value = typed
                screen.query_one("#select", Button).press()
                await wait_until(pilot, lambda: app.return_value is not None, what="exit")

        run(exercise())
        results.append(app.return_value)
    assert results == [str(tmp_path / "Canon-existing"), str(tmp_path / "Probed-fresh")]


# --- Canonical form never follows links

def _symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError) as error:  # eg, Windows without the symlink privilege
        pytest.skip(f"can't create symlinks: {error}")


def test_canonical_path_keeps_links(tmp_path: Path) -> None:
    # Only the last component's recorded name is taken (eg, its case on
    # Windows): a linked directory, or one inside a linked parent, keeps the
    # path the user picked rather than turning into the link's target
    (tmp_path / "real" / "inner").mkdir(parents=True)
    _symlink(tmp_path / "link", tmp_path / "real")
    assert canonical_path(tmp_path / "link") == tmp_path / "link"
    assert canonical_path(tmp_path / "link" / "inner") == tmp_path / "link" / "inner"
    assert make_directory(tmp_path / "link" / "fresh") == tmp_path / "link" / "fresh"
