"""
User-input helpers for the interactive application.

This module centralizes the app's standard console/file-dialog prompting
behavior, including line input, hotkey input, path selection, and simple
save-back helpers for project/prefs values.
"""

import os
import re
import sys
from typing import Callable
from tts_audiobook_tool import text_util
from tts_audiobook_tool.app_support import app_paths, path_norm
from tts_audiobook_tool.app_types import Saveable
from tts_audiobook_tool.ask_advanced import AskAdvanced
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.constants_config import *
from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool.util import *


# Whether single-key hotkey input is currently available.
# This starts from the TTY capability check, and can later be downgraded
# to False if a low-level hotkey read fails unexpectedly.
can_hotkey = sys.stdin.isatty()

# ANSI/VT terminal escape sequences that can end up in completed line input
# (cursor/function keys, pasted terminal output). Alternatives are ordered
# longest-introducer first: OSC (ESC ]) and DCS/SOS/PM/APC (ESC P/X/^/_)
# must be tried before the generic two-byte form, which would otherwise
# consume only the introducer and leave the payload behind.
#
# Fails closed: a string control runs to its terminator, the next ESC, or the
# end of input, and its payload is dropped either way. An unterminated CSI or
# a stray ESC is dropped as well.
terminal_escape_sequence_pattern = re.compile(
    r"\x1b(?:"
    r"\][^\x07\x1b]*(?:\x07|\x1b\\)?"  # OSC, terminated by BEL or ST
    r"|[PX^_][^\x1b]*(?:\x1b\\)?"  # DCS/SOS/PM/APC, terminated by ST
    r"|\[[0-?]*[ -/]*(?:[@-~]|$)"  # CSI
    r"|O[ -~]"  # SS3 (application-mode cursor and F1-F4 keys)
    r"|[ -/]*[0-~]"  # other ESC sequences (two-byte and nF)
    r"|"  # stray ESC
    r")"
)


def ask_input(message: str="", lower: bool=True, extra_line: bool=True, prefill: str="") -> str:
    """
    App-standard way of getting user text input.
    Should behave like a drop-in replacement for `input()`.
    Prints extra line after the input by default.
    """

    if not DEV:
        _clear_input_buffer()

    message = f"{message}{Ansi.RESET}{COL_INPUT}"

    prefill = prefill.strip()
    if lower:
        prefill = prefill.lower()

    try:
        inp = AskAdvanced.ask(message, prefill)

    except Exception as e:
        # If running env cannot handle app's standard input mechanism, this is in the almost-fatal category
        # Might as well print out error in-place
        printt(COL_ERROR + make_error_string(e))
        return ""

    inp = _strip_terminal_escape_sequences(inp)
    inp = inp.strip()
    if lower:
        inp = inp.lower()

    print(Ansi.RESET, end="")
    if extra_line:
        printt()

    return inp

def ask_multiline() -> str:
    """ App standard way of getting multi-line string input from user. """
    return sys.stdin.read().strip()

# ---

def ask_hotkey(message: str="", lower: bool=True) -> str:
    """
    Blocks until a single hotkey press is read.
    Falls back to vanilla input()-based input if necessary.
    """
    global can_hotkey

    if not can_hotkey:
        return _ask_hotkey_vanilla(message, lower)

    if message:
        printt(message.strip() + " ", end="")

    if not DEV:
        _clear_input_buffer()

    try:
        if os.name == 'nt':
            s = _read_hotkey_windows()
        else:
            s = _read_hotkey_posix()
    except KeyboardInterrupt:
        return "\x03"
    except Exception:
        can_hotkey = False
        return _ask_hotkey_vanilla("", lower)

    if message:
        printt()

    if lower:
        s = s.lower()

    return s

def ask_enter_to_continue(value: str="", is_replacement: bool=False) -> None:
    """
    Blocks until the user acknowledges with Enter.
    In hotkey mode, a lone Escape is accepted as well (unadvertised, but
    consistent with Escape backing out of menus).
    """
    if is_replacement:
        message = value
    else:
        message = f"{value}\n{COL_DEFAULT}Press {make_hotkey_string('ENTER')} {COL_DEFAULT}to continue: "

    if can_hotkey:
        while True:
            key = ask_hotkey(message)
            # A failed hotkey read downgrades to line input, which has
            # already consumed a full line, so treat that as acknowledgement
            if key in ["\r", "\n", "\x1b"] or not can_hotkey:
                printt()
                return
            message = ""
    else:
        ask_input(message)


def ask_confirm(message: str="", *, echo_yes: bool=False) -> bool:
    """Accept Y or y, optionally echoing it after the prompt in hotkey mode."""
    if not message:
        message = f"Press {make_hotkey_string('Y')} to confirm: "
    key = ask_hotkey(message, lower=False)
    confirmed = key.lower() == "y"
    if can_hotkey:
        if confirmed and echo_yes:
            printt(key)
        printt()
    return confirmed


def ask_error(error_message: str) -> None:
    """
    App-standard way of displaying a user-facing error message.
    Prints user-facing error message in red plus blank line, and asks for enter key
    """
    printt(f"{COL_ERROR}{error_message}")
    printt()
    ask_enter_to_continue()

# ---

def _normalize_entered_path(path: str) -> str:
    """
    Expands a leading `~` *before* making the path absolute.
    `abspath` first would leave `~` as a literal directory component
    under the cwd, which later `expanduser` calls cannot undo.

    Shared with the rest of the app through `path_norm`, so a path accepted
    here is stored in the same shape everywhere else.
    """
    return path_norm.normalize_native_path(path)

def ask_file_path(
        console_message: str,
        dialog_title: str,
        filetypes: list[tuple[str, str]] = [],
        initialdir: str="",
        prefill: str=""
) -> str:
    """
    Gets a file path string from user using either gui file requestor or input().
    """
    try:
        from tkinter import filedialog
        printt(f"{COL_DIM_ITALICS}GUI file dialog: {COL_DEFAULT}{dialog_title.rstrip().rstrip(':')}")
        path = filedialog.askopenfilename(
            title=dialog_title, filetypes=filetypes, initialdir=initialdir or app_paths.get_default_dialog_dir(),
        )
        did_tk = True
        if isinstance(path, tuple):
            path = ""
    except Exception:
        path = ask_path_input(console_message, prefill=prefill)
        did_tk = False

    if not path:
        return ""
    path = _normalize_entered_path(path)

    if did_tk:
        printt(path)
    printt()
    return path

def ask_dir_path(
        console_message: str,
        dialog_title: str,
        initialdir: str = "",
        mustexist: bool = True,
) -> str:
    """
    Gets a dir path string from user using either gui file requestor or input().
    """
    try:
        from tkinter import filedialog
        printt(f"{COL_DIM_ITALICS}GUI directory dialog: {COL_DEFAULT}{dialog_title.rstrip().rstrip(':')}")
        path = filedialog.askdirectory(
            title=dialog_title, initialdir=initialdir or app_paths.get_default_dialog_dir(), mustexist=mustexist,
        )
        did_tk = True
        if isinstance(path, tuple):
            path = ""
    except Exception:
        path = ask_path_input(console_message)
        did_tk = False

    if not path:
        return ""
    path = _normalize_entered_path(path)

    if did_tk:
        printt(path)
    printt()
    return path

def ask_console_path(console_message: str, prefill: str = "") -> str:
    """Prompt for a typed or pasted path and return it normalized, or empty on cancel."""
    path = ask_path_input(console_message, prefill=prefill)
    if not path:
        return ""
    printt()
    return _normalize_entered_path(path)


def ask_path_input(message: str="", prefill: str="") -> str:
    """
    Get file/directory path. Strip outer quotes if necessary.
    """
    printt(message)
    inp = ask_input(lower=False, prefill=prefill)
    inp = text_util.strip_quotes_around_path_string(inp)
    return inp

def _get_saveable_attr(saveable: Saveable, target: str | SettingRef) -> Any:
    """Read a saveable value addressed by an explicit SettingRef or a plain attribute."""
    if isinstance(target, SettingRef):
        from tts_audiobook_tool.project import Project
        if not isinstance(saveable, Project):
            raise ValueError(f"Model setting on non-Project saveable: {saveable}")
        return saveable.get_model_setting(target.model_id, target.name)
    return getattr(saveable, target)

def _set_saveable_attr(saveable: Saveable, target: str | SettingRef, value: Any) -> None:
    if isinstance(target, SettingRef):
        from tts_audiobook_tool.project import Project
        if not isinstance(saveable, Project):
            raise ValueError(f"Model setting on non-Project saveable: {saveable}")
        saveable.set_model_setting(target.model_id, target.name, value)
        return
    setattr(saveable, target, value)

def _has_saveable_attr(saveable: Saveable, target: str | SettingRef) -> bool:
    if isinstance(target, SettingRef):
        return True
    return hasattr(saveable, target)

def ask_number_and_save(
    saveable: Saveable,
    target: str | SettingRef,
    prompt: str | list[str],
    min_value: float,
    max_value: float,
    default_value: float,
    success_prefix: str,
    is_int: bool=False,
    print_range_info: bool=True,
    is_minus_one_default: bool=False,
    prefill_value: float | None=None,
) -> None:
    """Ask and save a bounded number using the standard prompt format.

    A list prompt prints each string on its own line, with the range info on a
    further line of its own; a string prompt has the range info appended inline.

    An optional prefill_value displays an effective value without changing the
    stored setting or enabling special reset inputs.
    """
    from tts_audiobook_tool.prefs import Prefs
    from tts_audiobook_tool.project import Project
    if not isinstance(saveable, Project) and not isinstance(saveable, Prefs):
        raise ValueError(f"Not Project or Prefs: {saveable}")

    if not _has_saveable_attr(saveable, target):
        raise ValueError(f"No such attribute {target}")

    if is_int:
        min_value = int(min_value)
        max_value = int(max_value)
        default_value = int(default_value)

    stored_value = _get_saveable_attr(saveable, target)
    is_effective_default_prefill = is_minus_one_default and stored_value == -1
    prefill = prefill_value if prefill_value is not None else (
        default_value if is_effective_default_prefill else stored_value)
    if is_int:
        prefill = int(prefill) # for good measure
    prefill = str(prefill)

    range_info = f"{COL_DIM}(valid range: {min_value}-{max_value}; default: {default_value})"
    if isinstance(prompt, list):
        lines = [line.strip() for line in prompt]
        if print_range_info:
            lines.append(range_info)
        prompt = "\n".join(lines)
    else:
        prompt = prompt.strip()
        if print_range_info:
            prompt += " " + range_info
    printt(prompt)

    value = ask_input(prefill=prefill)
    if not value:
        return
    if value == prefill:
        # Do not save an unchanged displayed value. This also preserves a
        # stored "use default" sentinel when its effective value was shown.
        return
    try:
        value = float(value)
    except Exception:
        ask_error("Bad value")
        return
    if is_int:
        value = int(value)
    if value == stored_value:
        return
    is_default_sentinel = is_minus_one_default and value == -1
    if not is_default_sentinel and not (min_value <= value <= max_value):
        ask_error("Out of range")
        return

    _set_saveable_attr(saveable, target, value)
    saveable.save()

    print_feedback(success_prefix, str(value))

def ask_string_and_save(
    saveable: Saveable,
    prompt_line: str,
    target: str | SettingRef,
    success_prefix: str,
    loop_on_error: bool=False,
    validator: Callable[[str], str] | None = None,
    normalizer: Callable[[str], str] | None = None,
) -> bool:
    """
    Helper to ask for a string value and save it to the project (Saveable).
    Prefills input with current value.

    :param validator: Takes in the user input string and returns error string if invalid (optional)
    :param normalizer: Normalizes the user input before validation and saving (optional)
    :return: Whether a value was successfully saved
    """
    if not _has_saveable_attr(saveable, target):
        raise ValueError(f"No such attribute {target}")

    current_value = _get_saveable_attr(saveable, target)
    prefill = current_value

    while True:
        printt(prompt_line)
        value = ask_input(prefill=prefill, lower=False)
        prefill = "" # ie, only prefill on first try
        if not value:
            return False
        if value == current_value:
            return False
        if normalizer:
            value = normalizer(value)
        if value == current_value:
            return False
        if validator:
            err = validator(value)
            if err:
                ask_error(err)
                if loop_on_error:
                    continue
                return False
        break

    _set_saveable_attr(saveable, target, value)
    saveable.save()
    print_feedback(success_prefix, value)
    return True

# ---

def _clear_input_buffer() -> None:
    """Use before input reads to prevent buffered keystrokes from being consumed."""
    try:
        import msvcrt
        while msvcrt.kbhit(): # type: ignore
            msvcrt.getch() # type: ignore
    except ImportError:
        if not sys.stdin.isatty():
            return
        import termios
        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH) # type: ignore
        except termios.error:
            return


def _strip_terminal_escape_sequences(value: str) -> str:
    """Remove ANSI/VT terminal escape sequences from line input."""
    return terminal_escape_sequence_pattern.sub("", value)


def _read_hotkey_windows(block: bool=True) -> str | None:
    """
    Read one hotkey on Windows and normalize common special keys.

    When `block` is False, returns None if no key is waiting.
    """
    import msvcrt

    if not block and not msvcrt.kbhit(): # type: ignore
        return None

    ch = msvcrt.getwch() # type: ignore
    if ch in ("\x00", "\xe0"):
        special = msvcrt.getwch() # type: ignore
        mapped = {
            "H": "\x1b[A",
            "P": "\x1b[B",
            "K": "\x1b[D",
            "M": "\x1b[C",
            "S": "\x1b[3~",
            "G": "\x1b[H",
            "O": "\x1b[F",
            "I": "\x1b[5~",
            "Q": "\x1b[6~",
        }.get(special)
        if mapped is not None:
            return mapped
        return ch + special

    if ch == "\r":
        return "\r"
    if ch == "\x08":
        return "\x08"
    if ch == "\x03":
        return "\x03"
    if ch == "\x1b":
        return "\x1b"
    return ch


def _read_hotkey_posix() -> str:
    """
    Read one hotkey on POSIX terminals.

    This treats a lone Escape keypress as Escape after a short timeout
    instead of always blocking for the next byte in a possible escape
    sequence.
    """
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setcbreak(fd)

        first = os.read(fd, 1)
        if first != b"\x1b":
            return first.decode("utf-8", errors="replace")

        sequence = first
        if not select.select([sys.stdin], [], [], 0.05)[0]:
            return "\x1b"

        for _ in range(8):
            if not select.select([sys.stdin], [], [], 0)[0]:
                break
            sequence += os.read(fd, 1)

        return sequence.decode("utf-8", errors="replace")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _ask_hotkey_vanilla(message: str="", lower: bool=True) -> str:
    inp = ask_input(message, lower, extra_line=True)
    if inp:
        inp = inp[0]
    return inp
