from tts_audiobook_tool.app_support.audio_cpp_util import AudioCppUtil
from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsDiscovery
from tts_audiobook_tool.app_types import FileDialogType, SttConfig, SttVariant
from tts_audiobook_tool.ask_advanced import AskAdvanced
from tts_audiobook_tool.constants_hints import *
from tts_audiobook_tool import ask, text_util
from tts_audiobook_tool.menus.llm_settings_menu import LlmSettingsMenu
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil, MenuSubheader
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind
from tts_audiobook_tool.util import *

class OptionsMenu:

    @staticmethod
    def menu(state: State) -> None:

        def on_unload(_: State, __: MenuItem) -> None:
            # All local models live inside the worker process, so a dead
            # worker guarantees nothing is loaded; a live worker can be
            # queried for its resident model inventory.
            if not ModelWorker.is_alive():
                print_feedback("No models to unload")
                return
            snapshot, state_error = ModelWorker.get_model_state_blocking()
            if snapshot is not None and not snapshot.any_loaded:
                print_feedback("No models to unload")
                return
            # If the state query failed (eg, worker busy), fall through and
            # attempt the unload anyway.
            reset_error = state_error or ModelWorker.unload_models_blocking()
            if reset_error:
                ask.ask_error(reset_error)
            else:
                print_feedback("Models unloaded")

        def on_hints(_: State, __: MenuItem) -> None:
            state.prefs.reset_hints()
            state.prefs.save()
            s = "One-time contextual hints have been reset.\n"
            s += "They will now appear again when relevant."
            print_feedback(s, long_pause=True)

        def item_maker(_: State) -> list[MenuItem]:

            items = []
            remote_mode = Tts.is_remote_mode()

            # Whisper controls are shared, but follow the server controls in remote mode.
            from tts_audiobook_tool.stt import Stt
            use_mlx_whisper = Stt.should_use_mlx_whisper()
            whisper_items = []
            if not use_mlx_whisper:
                whisper_items.append(MenuItem(
                    lambda _: make_menu_label("Whisper model", state.prefs.stt_variant.id, SttVariant.get_default().id),
                    lambda _, __: OptionsMenu.stt_model_menu(state),
                ))
                whisper_items.append(MenuItem(
                    lambda _: make_menu_label("Whisper device", state.prefs.stt_config.description),
                    lambda _, __: OptionsMenu.whisper_device_menu(state),
                ))

            if remote_mode:
                items.append(MenuSubheader(lambda _: OptionsMenu.make_remote_tts_section_header()))
                items.append(MenuItem(
                    lambda _: make_menu_label(
                        "Server URL",
                        text_util.make_terminal_hyperlink(state.prefs.remote_tts_url,
                            ellipsize(state.prefs.remote_tts_url, 50))
                        if state.prefs.remote_tts_url else f"{COL_ERROR}required"),
                    lambda _, __: OptionsMenu.ask_remote_tts_url(state)))
                items.append(MenuItem(
                    lambda _: OptionsMenu.make_refresh_remote_tts_label(),
                    lambda _, __: OptionsMenu.refresh_remote_tts(state)))
                if state.project.get_tts_model_type().id != "none":
                    items.append(MenuItem(
                        lambda _: f"About current TTS model: {state.project.get_tts_model_type().value.ui['proper_name']}",
                        lambda _, __: print_about_model(state),
                    ))
                snapshot = RemoteTtsDiscovery.get_snapshot()
                if (snapshot.backend_kind is TtsBackendKind.AUDIO_CPP
                        and any(model.get("loaded") is True for model in snapshot.models)):
                    items.append(MenuItem(
                        "Unload audio.cpp models",
                        lambda _, __: OptionsMenu.unload_audio_cpp_models(),
                    ))
                # Speech-to-text section: the whisper controls, or (with mlx
                # whisper in use, which offers none) just the unload action below.
                items.append(MenuSubheader("Speech-to-text model"))
                items.extend(whisper_items)
            else:
                # "Model options" heads the whisper controls; mlx whisper
                # offers none, leaving the model items below unheaded.
                if whisper_items:
                    items.append(MenuSubheader("Model options"))
                items.extend(whisper_items)

                # TTS force cpu
                import torch
                from tts_audiobook_tool.app_types import DeviceType
                model_devices = state.project.get_tts_model_type().value.local_torch_devices
                has_gpu = (
                    (torch.cuda.is_available() and DeviceType.CUDA in model_devices) or
                    (torch.backends.mps.is_available() and DeviceType.MPS in model_devices)
                )
                if model_devices and has_gpu:
                    items.append(MenuItem(
                        make_menu_label("TTS model - Force CPU", state.prefs.tts_force_cpu, False),
                        lambda _, __: OptionsMenu.tts_force_cpu_menu(state),
                    ))

                # About TTS model
                if state.project.get_tts_model_type().id != "none":
                    items.append(MenuItem(
                        lambda _: f"TTS model - About {state.project.get_tts_model_type().value.ui['proper_name']}",
                        lambda _, __: print_about_model(state),
                    ))

            # Unload models
            items.append(MenuItem(
                "Unload local models" if remote_mode else "Unload models", on_unload,
            ))

            # Various options
            items.append(MenuSubheader("Various options"))
            items.append(
                MenuItem(
                    lambda _: make_menu_label(
                        "LLM settings",
                        text_util.make_terminal_hyperlink(
                            state.prefs.llm_url,
                            ellipsize(state.prefs.llm_url, 50)
                        ) if state.prefs.llm_url else "none"
                    ),
                    lambda _, __: LlmSettingsMenu.menu(state),
                )
            )

            items.append(
                MenuItem(
                    make_menu_label("AAC/M4B bitrate", state.prefs.aac_bitrate, AAC_BITRATE_DEFAULT),
                    lambda _, __: OptionsMenu.aac_bitrate_menu(state)
                )
            )

            items.append(
                MenuItem(
                    lambda _: OptionsMenu.make_import_limit_silence_label(state),
                    lambda _, __: OptionsMenu.import_limit_silence_menu(state)
                )
            )

            items.append(MenuSubheader("Program preferences"))
            items.append(
                MenuItem(
                    lambda _: make_menu_label(
                        "File dialogs", state.prefs.file_dialog_type.label, FileDialogType.get_default().label
                    ),
                    lambda _, __: OptionsMenu.file_dialog_menu(state),
                )
            )

            items.append(
                MenuItem(
                    make_menu_label("Save log files", state.prefs.save_gen_log),
                    lambda _, __: OptionsMenu.save_gen_log_menu(state)
                )
            )

            items.append(
                MenuItem(
                    make_menu_label("Save debug files", state.prefs.save_debug_files),
                    lambda _, __: OptionsMenu.save_debug_files_menu(state)
                )
            )

            items.append(MenuItem("Reset contextual hints", on_hints))
            return items

        # Entering Options is an explicit server-inspection action: refresh
        # before the heading/status and controls are rendered, not on redraws.
        if Tts.is_remote_mode():
            RemoteTtsDiscovery.refresh(force=True)
        MenuUtil.menu(state, "Options", item_maker, breadcrumb="Options")

    @staticmethod
    def stt_model_menu(state: State) -> None:

        def on_select(value: SttVariant) -> None:
            state.prefs.stt_variant = value
            state.prefs.save()
            if value is SttVariant.DISABLED:
                error = ModelWorker.clear_models_if_running_blocking(stt_only=True)
                if error:
                    ask.ask_error(error)
            print_feedback(f"Set to:", state.prefs.stt_variant.id)

        MenuUtil.options_menu(
            state=state,
            heading_text="Whisper model",
            labels=[item.id for item in list(SttVariant)],
            sublabels=[item.description for item in list(SttVariant)],
            values=[item for item in list(SttVariant)],
            current_value=state.prefs.stt_variant,
            default_value=SttVariant.get_default(),
            on_select=on_select,
            hint=HINT_TRANSCRIPTION,
            breadcrumb="Whisper model",
        )

    @staticmethod
    def whisper_device_menu(state: State) -> None:

        def on_select(value: SttConfig) -> None:
            if state.prefs.stt_config != value:
                state.prefs.stt_config= value
                state.prefs.save()
            print_feedback(f"Set whisper device to:", str(state.prefs.stt_config.description))

        labels = []
        for item in list(SttConfig):
            s = item.description
            if not item.is_available():
                s += f" {COL_DIM}(unavailable)"
            labels.append(s)

        MenuUtil.options_menu(
            state=state,
            heading_text="Whisper device",
            labels=labels,
            values=[item for item in list(SttConfig)],
            current_value=state.prefs.stt_config,
            # Hardware-dependent: CUDA int8 where supported, else float16 or CPU
            default_value=SttConfig.get_default(),
            on_select=on_select,
            breadcrumb="Whisper device",
        )

    @staticmethod
    def tts_force_cpu_menu(state: State) -> None:

        def on_select(value: bool) -> None:
            if state.prefs.tts_force_cpu != value:
                state.prefs.tts_force_cpu = value
                state.prefs.save()
            print_feedback(f"Set to:", str(state.prefs.tts_force_cpu))

        subheading = f"Forces TTS model to use CPU as its torch device even when GPU is available."

        MenuUtil.options_menu(
            state=state,
            heading_text="TTS model - use CPU as device",
            subheading=subheading,
            labels=["True", "False"],
            values=[True, False],
            current_value=state.prefs.tts_force_cpu,
            default_value=False,
            on_select=on_select
        )

    @staticmethod
    def file_dialog_menu(state: State) -> None:
        def on_select(value: FileDialogType) -> None:
            state.prefs.file_dialog_type = value
            state.prefs.save()
            print_feedback("Set to:", value.label)

        MenuUtil.options_menu(
            state=state,
            heading_text="File dialogs",
            subheading=(
                "Choose the interface type for file/folder dialogs\n"
                "(eg, for selecting sound clips or other files or folders)"
            ),
            labels=[item.label for item in FileDialogType],
            values=list(FileDialogType),
            current_value=state.prefs.file_dialog_type,
            default_value=FileDialogType.get_default(),
            on_select=on_select,
            breadcrumb="File dialogs",
        )

    @staticmethod
    def save_gen_log_menu(state: State) -> None:

        def on_select(value: bool) -> None:
            if state.prefs.save_gen_log != value:
                state.prefs.save_gen_log = value
                state.prefs.save()
            print_feedback(f"Set to:", str(state.prefs.save_gen_log))

        subheading = "Saves log file when generating TTS audio"

        MenuUtil.options_menu(
            state=state,
            heading_text="Save log files",
            subheading=subheading,
            labels=["True", "False"],
            values=[True, False],
            current_value=state.prefs.save_gen_log,
            default_value=False,
            on_select=on_select
        )

    @staticmethod
    def save_debug_files_menu(state: State) -> None:

        def on_select(value: bool) -> None:
            if state.prefs.save_debug_files != value:
                state.prefs.save_debug_files = value
                state.prefs.save()
            print_feedback(f"Set to:", str(state.prefs.save_debug_files))

        segments_dir = text_util.make_terminal_hyperlink(
            state.project.sound_segments_path, PROJECT_SOUND_SEGMENTS_SUBDIR, is_file=True
        )
        subheading = (
            f"Saves intermediate sound files alongside finalized sound segment\n"
            f"FLAC files in the project {segments_dir} directory."
        )

        MenuUtil.options_menu(
            state=state,
            heading_text="Save debug files",
            subheading=subheading,
            labels=["True", "False"],
            values=[True, False],
            current_value=state.prefs.save_debug_files,
            default_value=False,
            on_select=on_select
        )

    @staticmethod
    def aac_bitrate_menu(state: State) -> None:

        def on_select(value: str) -> None:
            if state.prefs.aac_bitrate != value:
                state.prefs.aac_bitrate = value
                state.prefs.save()
            print_feedback(f"Set AAC/M4B bitrate to:", state.prefs.aac_bitrate)

        MenuUtil.options_menu(
            state=state,
            heading_text="AAC/M4B bitrate",
            subheading="Bitrate when the audiobook file type is set to AAC/M4B",
            labels=AAC_BITRATES,
            values=AAC_BITRATES,
            current_value=state.prefs.aac_bitrate,
            default_value=AAC_BITRATE_DEFAULT,
            on_select=on_select
        )

    @staticmethod
    def make_import_limit_silence_label(state: State) -> str:
        label = "Voice sample silence gaps"
        if not state.prefs.import_limit_silence_enabled:
            return f"{label} {COL_DIM}(optional)"
        value = format_seconds(state.prefs.import_limit_silence_duration)
        return f"{label} {make_currently_string(value)}"

    @staticmethod
    def import_limit_silence_menu(state: State) -> None:

        def on_enabled_select(value: bool) -> None:
            state.prefs.import_limit_silence_enabled = value
            state.prefs.save()
            print_feedback(f"{IMPORT_LIMIT_SILENCE_TITLE} set to: {'enabled' if value else 'disabled'}")

        def make_duration_label(_: State) -> str:
            duration = state.prefs.import_limit_silence_duration
            s = f"Max duration: {COL_ACCENT}{format_seconds(duration)}"
            if duration == PREFS_DEFAULT_IMPORT_LIMIT_SILENCE_DURATION:
                s += f" {COL_DIM}(default)"
            return s

        def on_duration(_: State, __: MenuItem) -> None:
            ask.ask_number_and_save(
                state.prefs,
                "import_limit_silence_duration",
                "Enter maximum silence gap duration (seconds):",
                IMPORT_LIMIT_SILENCE_DURATION_MIN,
                IMPORT_LIMIT_SILENCE_DURATION_MAX,
                PREFS_DEFAULT_IMPORT_LIMIT_SILENCE_DURATION,
                "Maximum silence gap set to:",
            )

        def make_items(_: State) -> list[MenuItem]:
            items = [
                MenuUtil.make_cycle_item(
                    label="",
                    values=[False, True],
                    value_labels=["Disabled", "Enabled"],
                    get_value=lambda: state.prefs.import_limit_silence_enabled,
                    default_value=PREFS_DEFAULT_IMPORT_LIMIT_SILENCE_ENABLED,
                    on_select=on_enabled_select,
                )
            ]
            # Duration only applies when enabled
            if state.prefs.import_limit_silence_enabled:
                items.append(MenuItem(make_duration_label, on_duration))
            return items

        MenuUtil.menu(
            state=state,
            heading=IMPORT_LIMIT_SILENCE_TITLE,
            items=make_items,
            subheading=IMPORT_LIMIT_SILENCE_SUBHEADING,
            breadcrumb=IMPORT_LIMIT_SILENCE_TITLE,
        )

    @staticmethod
    def make_remote_tts_section_header() -> str:
        backend = RemoteTtsDiscovery.get_snapshot().backend_kind
        backend_name = {
            TtsBackendKind.AUDIO_CPP: "audio.cpp",
            TtsBackendKind.SGL_OMNI: "SGL-Omni",
        }.get(backend) if backend is not None else None
        return f"Remote TTS server ({backend_name})" if backend_name else "Remote TTS server"

    @staticmethod
    def make_refresh_remote_tts_label() -> str:
        label = "Refresh server info"
        snapshot = RemoteTtsDiscovery.get_snapshot()
        if snapshot.backend_kind is TtsBackendKind.AUDIO_CPP:
            count = len(snapshot.candidates)
            noun = "model" if count == 1 else "models"
            return make_menu_label(label, f"{count} supported {noun} available")
        return label

    @staticmethod
    def unload_audio_cpp_models() -> None:
        print_feedback("Unloading...", skip_pause=True)
        error = AudioCppUtil.unload_all_models(RemoteTtsDiscovery.get_base_url())
        if error is not None:
            ask.ask_error(error)
            return
        RemoteTtsDiscovery.refresh(force=True)
        print_feedback("Successfully unloaded models")

    @staticmethod
    def refresh_remote_tts(state: State) -> None:
        snapshot = RemoteTtsDiscovery.refresh(force=True)
        Tts.bind_project(state.project)
        if snapshot.issue is not None:
            ask.ask_error(f"Remote TTS server:\n{snapshot.issue.message}")
        else:
            count = len(snapshot.candidates)
            noun = make_noun("model", "models", count)
            value = f"{snapshot.backend_kind.value if snapshot.backend_kind else 'unknown'}, {count} supported {noun}"
            print_feedback("Remote TTS server refreshed:", value, long_pause=True)

    @staticmethod
    def ask_remote_tts_url(state: State) -> None:
        printt(f"Enter Remote TTS server URL:\n{COL_DIM}(Eg, http://localhost:8080)")
        current = state.prefs.remote_tts_url
        value = AskAdvanced.ask(prefill=current).strip()
        printt()
        # An unmodified enter (value equal to the prefill) means "ignore", matching
        # the convention used by the other prefilled ask prompts.
        if not value or value == current:
            return
        if "://" not in value:
            value = f"http://{value}"
        issue = RemoteTtsDiscovery.validate_url(value)
        if issue is not None:
            ask.ask_error(issue.message)
            return
        state.prefs.remote_tts_url = value.rstrip("/")
        state.prefs.save()
        Tts.bind_project(state.project)
        print_feedback("Set Remote TTS URL to:", state.prefs.remote_tts_url)

# ---

def print_about_model(state: State) -> None:

    from tts_audiobook_tool import ask
    from tts_audiobook_tool.menus.menu_util import MenuUtil

    ui = state.project.get_tts_model_type().value.ui
    model_name = ui["proper_name"]
    MenuUtil.print_screen_heading(state, f"About {model_name}")

    for link in ui.get("project_links", []):
        printt(text_util.make_terminal_hyperlink(link))
    printt()
    printt(f"{COL_DIM}Use of this model is governed by the model's own license.")
    printt()
    ask.ask_enter_to_continue()



def format_seconds(value: float) -> str:
    """ Eg, 0.5 -> "0.5s", 0.25 -> "0.25s", 1.0 -> "1.0s" """
    s = f"{value:.2f}"
    if s.endswith("0"):
        s = s[:-1]
    return f"{s}s"

IMPORT_LIMIT_SILENCE_TITLE = "Voice sample - limit silence gaps"

IMPORT_LIMIT_SILENCE_SUBHEADING = \
"""When importing samples for voice cloning, this will limit internal silence gaps.
Can be useful for dramatic lines with long pauses between phrases, etc."""

DEBUG_SUBHEADING = \
"""Saves intermediate sound segment files and diagnostic json data
alongside the regular sound segment FLAC files, and
preserves intermediate sound files after concatenation."""
