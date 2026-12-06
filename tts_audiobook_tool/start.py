"""
Application entry-point

- Sets global tts type based on current environment introspection
- Does other dependency checks and blocks or shows warning if necessary
- Shows other one-time warnings as needed
- Launches either `App` or `Server`

Imports must be staged carefully due to dependency checks, etc.
"""

# Must be imported as early as possible (see that module's docstring)
# The import is for side effects only (see hf_bootstrap.py)
import tts_audiobook_tool.hf_bootstrap  # pyright: ignore[reportUnusedImport]

import os
import sys
from typing import Callable
from tts_audiobook_tool.util import *
from tts_audiobook_tool import app_support
from tts_audiobook_tool.app_support import hints
from tts_audiobook_tool.app_types import DeviceType, Hint
from tts_audiobook_tool.constants_hints import *
from tts_audiobook_tool.tts_models.chatterbox_api_detect import ChatterboxApiDetect

# This pulls in some dependencies we would ideally first like to test for the existence of,
# but can't be helped
from tts_audiobook_tool.tts import Tts


class Start:

    def __init__(self) -> None:

        import argparse
        _parser = argparse.ArgumentParser()
        _parser.add_argument("--server", action="store_true")
        _parser.add_argument("--host", type=str, default="127.0.0.1")
        _parser.add_argument("--port", type=int, default=5001)
        _parser.add_argument("--project", type=str, default="")
        _args = _parser.parse_args()

        self.is_server: bool = _args.server
        self.server_host: str = _args.host
        self.server_port: int = _args.port
        self.project_path: str = _args.project

    def apply_project_override(self) -> None:
        """
        If a `--project` path was given on the command line, validates and applies it.

        Server mode: a valid path is used for this run only (prefs are not updated,
        and no confirmation prompt is shown); an invalid path prints an error and
        exits with a non-zero code.

        App mode: a valid path is persisted to prefs (so `State`, which re-loads
        prefs from disk, picks it up). On an invalid path, prints "Bad project
        path."; if prefs has a stored project_dir the user is asked whether to keep
        it (yes keeps the stored path; no exits). If there is no stored path, the
        user is prompted to press enter, and startup continues with no project.
        """
        if not self.project_path:
            return

        err_message = COL_ERROR + f"{self.project_path} does not appear to be a project directory"

        from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil

        if self.is_server:
            if ProjectLoadUtil.is_valid_project_dir(self.project_path):
                printt(err_message)
                exit(1)
            return

        from tts_audiobook_tool import ask
        from tts_audiobook_tool.prefs import Prefs

        prefs = Prefs.load()
        resolved, should_continue = resolve_project_override(
            self.project_path,
            prefs.project_dir,
            ProjectLoadUtil.is_valid_project_dir,
            lambda: printt(err_message),
            ask.ask_confirm,
            ask.ask_enter_to_continue,
        )

        if not should_continue:
            exit(1)

        if resolved != prefs.project_dir:
            prefs.project_dir = resolved
            prefs.save()

    def start(self) -> None:
        """ App entrypoint """

        from tts_audiobook_tool.system_support.terminal import enable_windows_vt_processing
        enable_windows_vt_processing()

        print()
        if not self.is_server:
            self.exit_on_unsupported_terminal()
        self.init_tts_or_exit()
        # Must precede the cuda-only model check, which would otherwise
        # pre-empt the more informative wrong-torch-flavor message
        self.exit_on_wrong_torch_flavor_windows()
        self.exit_on_cuda_unavailable_for_cuda_only_model()
        self.exit_on_missing_ffmpeg_libs()
        self.exit_on_incompatible_chatterbox_package()
        self.exit_on_missing_or_outdated_packages()

        self.apply_project_override()
        if self.is_server:
            from tts_audiobook_tool.app_support import app_hint_util
            from tts_audiobook_tool.prefs import Prefs
            temp_prefs = Prefs.load(save_if_dirty=False)
            app_hint_util.show_shared_startup_hints(temp_prefs, is_server=True)
            # ... else, gets triggered on main menu first time shown

        self.init_logging()
        self.start_app_or_server()

    # ---

    def exit_on_unsupported_terminal(self) -> None:
        from tts_audiobook_tool.system_support.terminal import can_use_full_screen_terminal

        if can_use_full_screen_terminal():
            return

        print(
            f"{APP_NAME} requires a full-featured interactive terminal.\n"
            "The current terminal is unsupported. Exiting.",
            flush=True,
        )
        exit(1)

    def init_tts_or_exit(self) -> None:
        """ Inits TTS else prompt to continue anyway.

        Also fixes the process-level backend mode (probed from the
        remote-client markers) before any further checks run.
        """

        tts_model_type, num_matches = Tts.init_local_model_type()

        # dots.tts win32 special treatment:
        #
        # On Windows, PyTorch 2.8's internal static CUDA launcher passes a 64-bit
        # CUDA stream handle through a 32-bit C long, causing dots.tts compile
        # warm-up to fail with "Python int too large to convert to C long".
        # Disable only that launcher so Inductor falls back to Triton's normal
        # launcher; torch.compile and dots.tts's reduce-overhead/fullgraph
        # optimizations remain enabled. This must run before importing torch or
        # dots_tts because TorchInductor reads the setting at import.
        if tts_model_type.id == "dots_local" and sys.platform == "win32":
            if "torch" in sys.modules:
                raise RuntimeError(
                    "Cannot configure the dots.tts Windows CUDA compile workaround "
                    "because torch was already imported"
                )
            os.environ.setdefault("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER", "0")

        if num_matches > 1:
            error = "\nMore than one of the supported TTS models' core libraries is currently installed.\n"
            error += "This is not recommended. Please re-install your virtual environment, \n"
            error += "following the instructions in the project's README."
            printt(COL_ERROR + error)
            exit(1)

    def exit_on_wrong_torch_flavor_windows(self) -> None:
        if not _is_cpu_only_torch_on_windows_nvidia_system():
            return
        if Tts.is_remote_mode():
            # SGL-Omni backend: local torch is not used at all
            return

        printt(f"{COL_ERROR}An NVIDIA GPU was detected, but the installed PyTorch build does not include CUDA support.")
        printt(f"{COL_DEFAULT}Reinstall torch using the CUDA wheel appropriate for your model requirements.")
        printt()

        if self._is_cuda_only_local_model():
            # Running anyway is not an option
            model_name = self._get_model_name()
            printt(f"{COL_ERROR}{model_name} requires CUDA ('cuda' is its only supported torch device). Exiting.")
            exit(1)

        prompt = f"Or press {make_hotkey_string('Y')} to run anyway without CUDA support: "
        from tts_audiobook_tool import ask
        hotkey = ask.ask_hotkey(prompt)
        if hotkey != "y":
            exit(1)

    def exit_on_cuda_unavailable_for_cuda_only_model(self) -> None:
        """
        Local cuda-only model guard:

        Some local models only support the 'cuda' torch device (no cpu
        fallback, see `local_torch_devices`). In app mode on the local
        backend, such a model cannot run at all without CUDA, so fail fast
        with a clear error instead of an obscure crash later on.

        Must run after `init_tts_or_exit()` (dots.tts win32 env var workaround
        must precede torch import) and after `exit_on_wrong_torch_flavor_windows()`
        (which gives the more specific diagnosis when applicable).
        """
        if not self._is_cuda_only_local_model():
            return

        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:
            has_cuda = False

        if not has_cuda:
            model_name = self._get_model_name()
            printt(f"{COL_ERROR}{model_name} requires an NVIDIA GPU for inference ('cuda' is its only supported torch device).")
            printt(f"{COL_ERROR}torch.cuda.is_available() returned False. Exiting.")
            exit(1)

    def _is_cuda_only_local_model(self) -> bool:
        """
        True if the active local model supports only the 'cuda' torch device and
        local torch will actually be used (ie, app mode, not remote mode).
        Server mode and SGL-Omni/remote mode are exempt: local torch is not used there.
        """
        if self.is_server or Tts.is_remote_mode():
            return False
        devices = Tts.get_local_model_type().value.local_torch_devices
        return bool(devices) and set(devices) == {DeviceType.CUDA}

    def _get_model_name(self) -> str:
        model_type = Tts.get_local_model_type()
        return model_type.value.ui.get("proper_name") or model_type.value.id

    def exit_on_missing_ffmpeg_libs(self) -> None:
        """
        Only for local models that declare `requires_ffmpeg_libs` (the per-model
        exception to the app's pip-only audio stack). The app's own audio I/O uses
        PyAV's bundled FFmpeg and needs no system FFmpeg.
        """
        spec = Tts.get_local_model_type().value
        if not spec.requires_ffmpeg_libs:
            return
        from tts_audiobook_tool.sound.ffmpeg_util import FfmpegUtil
        if not FfmpegUtil.are_ffmpeg_libraries_available():
            printt(COL_ERROR + FfmpegUtil.make_missing_libs_message(spec))
            exit(1)

    def exit_on_incompatible_chatterbox_package(self) -> None:
        if (
            Tts.get_local_model_type().id == "chatterbox_local"
            and not ChatterboxApiDetect.has_required_v3_features()
        ):
            hints.print_hint(HINT_CHATTERBOX_PACKAGE_UPDATE)
            exit(1)

    def exit_on_missing_or_outdated_packages(self) -> None:
        """
        Blocks when a required package is missing, or is installed but older
        than the app needs (eg `av`, which older venvs already have through
        faster-whisper, at whatever version was current when they were made).
        """
        from importlib import util

        problems: list[str] = []
        for package in self.get_new_packages():
            if not util.find_spec(package):
                problems.append(f"{package} (not installed)")
        for package, minimum in self.get_minimum_package_versions().items():
            installed = installed_version_below(package, minimum)
            if installed:
                problems.append(f"{package} (installed: {installed}, required: {minimum} or newer)")
        if not problems:
            return

        package_lines = "\n".join(f"- {COL_ERROR}{problem}{COL_DEFAULT}" for problem in problems)
        hint = Hint(
            "none",
            "The app's dependencies have changed",
            "The following packages are missing or below the required version:\n"
            f"{package_lines}\n"
            "You may have updated the app from the repository without updating its dependencies.\n"
            "Update your virtual environment by re-running:\n"
            f"`{Ansi.BOLD}pip install -r {Tts.get_requirements_file_name()}{Ansi.RESET}`."
        )
        hints.print_hint(hint)
        exit(1)

    def get_minimum_package_versions(self) -> dict[str, str]:
        """
        Minimum versions of installed packages, keyed by distribution name.
        Only for packages an existing venv may already have at an older version.
        """
        return {
            # Pinned to 18.1.0 (16.1.x for vibevoice, capped by aiortc); 19.x (which
            # an older venv may have picked up through faster-whisper) also works.
            # 16.0 added OutputContainer.set_chapters(), which M4B export needs.
            "av": "16.1",
            # 4.x ships the new/retrained models and per-language predefined
            # voices that the Pocket model and voice menus list.
            "pocket-tts": "4.0.1",
        }

    def get_new_packages(self) -> list[str]:
        """
        Packages that have been added to the requirements files since first release.
        """

        new_packages = [
            "audiotsm", "psutil", "num2words", "chardet", "metaphone", "whisper_normalizer",
            "pydantic", "requests", "text_to_num", "ebooklib", "bs4", "httpx", "textual",
            "prompt_toolkit", "LavaSR", "wakepy", "av", "PIL"
        ]

        # apple silicon vs not
        is_apple_silicon = ("darwin" and platform.machine() == "arm64")
        if is_apple_silicon:
            new_packages.append("mlx_whisper")
        else:
            new_packages.append("faster_whisper")

        # win32
        if sys.platform == "win32":
            new_packages.append("win32api") # ie, pywin32

        # chatterbox
        if Tts.get_local_model_type().id == "chatterbox_local":
            new_packages.append("chatterbox.tts_turbo")

        # vibevoice
        if Tts.get_local_model_type().id == "vibevoice_local":
            new_packages.append("peft")

        return new_packages

    def init_logging(self) -> None:
        app_support.init_logging()
        printt()
        if DEV:
            printt(f"### DEV ###")
            from tts_audiobook_tool.app_support import dev_hooks_loader
            dev_hooks_loader.load()

    def start_app_or_server(self) -> None:
        # Start
        printt()
        if self.is_server:
            from tts_audiobook_tool.server.server import Server
            Server(project_dir=self.project_path).run(host=self.server_host, port=self.server_port)
        else:
            from tts_audiobook_tool.app import App
            from tts_audiobook_tool.model_runtime import mark_interactive_main

            mark_interactive_main()
            _ = App()


def main() -> None:
    Start().start()

# ---

def installed_version_below(distribution: str, minimum: str) -> str:
    """
    The installed version of `distribution` when it is below `minimum`, else "".
    Also "" when it isn't installed (the missing-package check covers that) or
    its version can't be read or parsed: only a known-old version blocks.
    Compares release numbers only, so a pre-release counts as its release.
    """
    from importlib import metadata

    try:
        installed = metadata.version(distribution)
    except Exception:
        return ""
    installed_release = _release_numbers(installed)
    minimum_release = _release_numbers(minimum)
    if not installed_release or not minimum_release:
        return ""
    width = max(len(installed_release), len(minimum_release))
    pad = lambda release: release + (0,) * (width - len(release))
    return installed if pad(installed_release) < pad(minimum_release) else ""


def _release_numbers(version: str) -> tuple[int, ...]:
    """Leading numeric release segment ("16.1.0rc1" -> (16, 1, 0)); () if none."""
    import re

    match = re.match(r"\d+(?:\.\d+)*", version.strip())
    return tuple(int(part) for part in match.group(0).split(".")) if match else ()


def resolve_project_override(
    override_path: str,
    current_prefs_project_dir: str,
    is_valid_project_dir: Callable[[str], str],
    report_invalid: Callable[[], None],
    confirm: Callable[[str], bool],
    enter_to_continue: Callable[[], None],
) -> tuple[str, bool]:
    """
    Pure resolution logic for the `--project` CLI override (app mode only;
    server mode validates directly and exits on failure).

    :param override_path: Path given via `--project`
    :param current_prefs_project_dir: The `project_dir` currently stored in prefs
    :param is_valid_project_dir: Validator that returns an error string ("" if valid)
    :param report_invalid: Called once if the override path is invalid, before any
                           further user interaction (e.g. to print an error line)
    :param confirm: Confirmation prompt used to ask whether to keep a stored path
    :param enter_to_continue: Called when the path is invalid and no stored path
                              exists, so the user is aware before continuing
                              without a project
    :return: `(project_dir_to_persist, should_continue)` — `should_continue` is
             False when the caller should abort (stored path was declined)
    """
    if not is_valid_project_dir(override_path):
        return (override_path, True)

    report_invalid()

    if not current_prefs_project_dir:
        enter_to_continue()
        return ("", True)

    if confirm(f"Do you want to load last used project path ({current_prefs_project_dir})?"):
        return (current_prefs_project_dir, True)
    return ("", False)

# ---

def _is_cpu_only_torch_on_windows_nvidia_system() -> bool:
    """ Infers whether vanilla Torch is installed on CUDA-capable Windows system """
    if sys.platform != "win32":
        return False

    try:
        import torch
    except Exception:
        return False

    return (
        not torch.cuda.is_available()
        and torch.version.cuda is None
        and _has_nvidia_gpu_windows()
    )

def _has_nvidia_gpu_windows() -> bool:
    """ Infers whether Nvidia CUDA exists on Windows """

    if sys.platform != "win32":
        return False

    import subprocess

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return False

    return result.returncode == 0 and bool(result.stdout.strip())
