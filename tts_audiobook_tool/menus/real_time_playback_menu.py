from tts_audiobook_tool import ask, text_util
from tts_audiobook_tool.app_support import app_hint_util
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil, MenuSubheader
from tts_audiobook_tool.text_ops.range_string_util import RangeStringUtil
from tts_audiobook_tool import readiness
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.sound.sound_output import get_sound_output_error
from tts_audiobook_tool.state import State
from tts_audiobook_tool.textual.real_time_playback_app import (
    run_real_time_playback_modal,
)
from tts_audiobook_tool.util import *

class RealTimePlaybackMenu:

    @staticmethod
    def menu(state: State):

        def make_start_label(_: State) -> str:
            label = "Start"
            err = readiness.get_generate_blocker_text(state, verbose=False)
            if err:
                return make_menu_label(label, err, value_prefix="", color_code=COL_ERROR)
            else:
                return label

        def make_range_label(_) -> str:
            line_range = get_active_line_range(state)
            if line_range:
                value = f"{line_range[0]}-{line_range[1]}"
                if line_range[1] == len(state.project.phrase_groups):
                    value += " end"
            else:
                value = "all"
            return make_menu_label("Line range", value)

        # Menu
        items = [
            MenuItem(make_start_label, lambda _, __: do_start(state)),
            MenuSubheader("Options"),
            MenuItem(
                make_range_label, lambda _, __: RealTimePlaybackMenu.ask_line_range(state),
            ),
            MenuItem(
                lambda _: make_menu_label("Save output", state.project.realtime_save),
                lambda _, __: RealTimePlaybackMenu.save_menu(state)
            )
        ]
        MenuUtil.menu(
            state,
            "Realtime audiobook playback",
            items,
            subheading=REAL_TIME_SUBHEADING,
            breadcrumb="Realtime playback"
        )

    @staticmethod
    def ask_line_range(state: State) -> None:

        phrase_groups = state.project.phrase_groups
        length = len(phrase_groups)

        s = f"Enter starting line number or a line range {COL_DIM}(eg, \"50\" for 50 to end; \"5-15\"; or \"all\"){COL_DEFAULT}:"
        printt(s)
        line_range = get_active_line_range(state)
        prefill = f"{line_range[0]}-{line_range[1]}" if line_range else "all"
        inp = ask.ask_input(prefill=prefill)
        if not inp:
            return
        result = RangeStringUtil.parse_range_string_normal(inp, length)
        if isinstance(result, str):
            ask.ask_error(result)
            return

        if result == (0, 0):
            result = None

        if result != state.project.realtime_line_range:
            state.project.realtime_line_range = result
            state.project.save()

        # Print feedback
        is_all = result is None or (result[0] == 1 and result[1] == len(phrase_groups))
        if is_all:
            value = f"1-{len(phrase_groups)} (all)"
        else:
            assert result is not None
            value = f"{result[0]}-{result[1]}"
            if result[1] == len(phrase_groups):
                value += " (end)"
        print_feedback("Line range set:", value)

    @staticmethod
    def save_menu(state: State) -> None:

        def on_select(value: bool) -> None:
            state.project.realtime_save = value
            state.project.save()
            print_feedback(f"Set to:", state.project.realtime_save)

        if os.path.exists(state.project.realtime_path):
            path_text = text_util.make_terminal_hyperlink(state.project.realtime_path, is_file=True)
        else:
            path_text = state.project.realtime_path
        subheading = (
            f"Saves sound segment FLAC files generated while using realtime playback to\n"
            f"{path_text}"
        )

        MenuUtil.options_menu(
            state=state,
            heading_text="Save output to files",
            subheading=subheading,
            labels=["True", "False"],
            values=[True, False],
            current_value=state.project.realtime_save,
            default_value=PROJECT_DEFAULT_REALTIME_SAVE,
            on_select=on_select,
            breadcrumb="Save output",
        )

# ---

def get_active_line_range(state: State) -> tuple[int, int] | None:
    line_range = state.project.realtime_line_range
    if line_range == (0, 0):
        return None
    return line_range

def do_start(state: State) -> None:

    text_groups = state.project.phrase_groups
    line_range = get_active_line_range(state)

    if not text_groups:
        ask.ask_error("No text segments specified")
        return

    sound_output_error = get_sound_output_error()
    if sound_output_error:
        ask.ask_error(sound_output_error)
        return

    # Check model and other app blockers (forced remote probe: playback is about to start)
    err = readiness.get_run_blocker_text(state, verbose=True)
    if err:
        ask.ask_error(err)
        return

    # Show pre-inference hint/warning if necessary, then confirm start
    # (single prompt serves both the start confirmation and any confirm-type hint)
    start_prompt = f"Press {make_hotkey_string('Y')} to start: " if ask.can_hotkey else ""
    can_continue = app_hint_util.show_pre_inference_hints(
        state.prefs, state.project, start_prompt=start_prompt
    )
    if not can_continue:
        return

    # Pre-flight: verify shared voice samples (and transcripts) before the
    # full-screen playback app takes over the console.
    from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
    # Match playback's one-based inclusive range and defensive start clamp.
    phrase_indices = (
        range(max(line_range[0] - 1, 0), line_range[1])
        if line_range is not None
        else range(len(text_groups))
    )
    voice_indices = ProjectVoiceUtil.get_job_voice_indices(state.project, phrase_indices)
    if not VoiceMenuShared.validate_voices(state, voice_indices=voice_indices):
        return

    run_real_time_playback_modal(
        state=state,
        phrase_groups=text_groups,
        line_range=line_range,
    )

REAL_TIME_SUBHEADING = (
    f'For uninterrupted playback, TTS inference must be to be faster-than-realtime.\n'
    f'Validation/retry activates when there is {COL_ACCENT}60{COL_DEFAULT} seconds of buffered audio.'
)
