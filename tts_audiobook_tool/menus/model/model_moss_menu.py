from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool import ask
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.menus.menu_util import MenuItem
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.menus.model.model_moss_shared import ModelMossShared
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.moss_base_model import MossConfigs, MossBaseModel
from tts_audiobook_tool.util import *
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared, TargetPromptSpec

class ModelMossMenu:
    """
    MOSS model settings menu
    Is used for both MOSS and SERVER_MOSS
    """

    @staticmethod
    def menu(state: State) -> None:

        def make_target_label(_) -> str:
            return ModelMenuShared.make_target_label(
                label_prefix="MOSS-TTS model",
                target=state.project.get_model_target('moss_local'),
                default_target=MossConfigs.get_default_target(),
                remove_prefixes=["OpenMOSS-Team/"],
            )

        def make_items(_: State) -> list[MenuItem]:

            high_level = [
                MenuItem(
                    make_target_label, 
                    lambda _, __: target_submenu(state), 
                )
            ]

            advanced = []

            item = MenuItem(
                ModelMenuShared.make_rolling_continuation_label(state.project.get_model_setting('moss_local', 'rolling_cont')),
                lambda _, __: ModelMenuShared.ask_rolling_continuation(
                    state=state,
                    target=SettingRef("moss_local", "rolling_cont"),
                    max_value=MossBaseModel.ROLLING_CONTINUATION_MAX_LENGTH,
                    qualifier_line="MOSS-TTS rolling continuation requires batch size 1."
                )
            )
            advanced.append(item)

            config = MossConfigs.get_by_target(state.project.get_model_target('moss_local'))

            advanced.append(ModelMossShared.make_temperature_item(state, config))

            advanced.append(ModelMossShared.make_audio_top_p_item(state, config))

            advanced.append(ModelMossShared.make_audio_top_k_item(state, config))

            item = ModelMenuShared.make_seed_item(state, ModelMossShared.get_seed_ref(config), add_batch_warning=True)
            advanced.append(item)

            return ModelMenuShared.make_grouped_items(high_level, advanced)

        ModelMenuShared.menu_wrapper(state, make_items)

# ---

def get_preset_targets() -> list[ModelTarget]:
    return [config.value.target for config in MossConfigs]

def target_submenu(state: State) -> None:
    configs = list(MossConfigs)
    ModelMenuShared.target_submenu(
        state=state,
        heading="MOSS-TTS model",
        preset_targets=get_preset_targets(),
        current_target=state.project.get_model_target('moss_local'),
        default_target=MossConfigs.get_default_target(),
        ask_custom_target=lambda: ask_target(state),
        apply_target=lambda target: apply_model_and_validate(state, target),
        sublabels=[config.preset_description for config in configs],
    )

def ask_target(state: State) -> None:
    project = state.project

    model_name = project.get_tts_model_type().value.ui["short_name"]
    ModelMenuShared.ask_target(
        project=project,
        dialog_type=state.prefs.file_dialog_type,
        spec=TargetPromptSpec(subject=f"{model_name} model", hf_example="OpenMOSS-Team/MOSS-TTS-v1.5"),
        current_target=project.get_model_target('moss_local'),
        callback=lambda _, target: apply_model_and_validate(state, target),
        on_clear=lambda: on_clear_model_target(state),
        preset_targets=get_preset_targets(),
        # The "MOSS-TTS model" item just above already names it
        show_subject=False,
    )

def apply_model_and_validate(state: State, target: ModelTarget) -> None:
    project = state.project

    previous_target = project.get_model_target('moss_local')

    def revert() -> None:
        project.set_model_target('moss_local', previous_target)
        _ = ModelWorker.clear_models_if_running_blocking()

    project.set_model_target('moss_local', target)
    _ = ModelWorker.clear_models_if_running_blocking()

    # Preset targets are pinned, known-good repos whose runtime properties
    # (arch, sample rate, sampling defaults) are fully described by
    # MossConfigs, so there is nothing to learn from loading the model here.
    # Custom targets run arbitrary remote code, so validate those by loading.
    if MossConfigs.get_preset_by_target(target) is not None:
        project.save()
        print_feedback("Model set:", target.value)
        return

    printt(f"{COL_DIM_ITALICS}Initializing model...")
    printt()

    inspection, error = ModelWorker.inspect_tts_blocking(state)
    if error or inspection is None:
        revert()
        ask.ask_error(f"\nContents at {target.value} appear to be invalid:\n{error}")
        return

    project.save()
    print_feedback("Model set:", target.value)
    ask.ask_enter_to_continue()

def on_clear_model_target(state: State) -> None:
    state.project.set_model_target('moss_local', None)
    state.project.save()
    _ = ModelWorker.clear_models_if_running_blocking()
    print_feedback("Cleared, will use default model")
