from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool import ask
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.menus.menu_util import MenuItem
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.vibevoice_base_model import VibeVoiceBaseModel
from tts_audiobook_tool.util import *
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.menus.model.model_catalog_menu import ModelCatalogMenu
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared, TargetPromptSpec

class ModelVibeVoiceMenu:

    @staticmethod
    def menu(state: State) -> None:

        project = state.project

        def make_model_target_label(_) -> str:
            return ModelMenuShared.make_target_label(
                label_prefix="VibeVoice model",
                target=project.get_model_target('vibevoice_local'),
                default_target=VibeVoiceBaseModel.DEFAULT_TARGET,
            )

        def make_items(_: State) -> list[MenuItem]:

            # Model
            high_level = [
                MenuItem(
                    make_model_target_label,
                    lambda _, __: target_submenu(state),
                )
            ]

            # Other config
            advanced = []
            advanced.append(ModelCatalogMenu.make_local_parameter_item(state, "vibevoice_local", "cfg", "CFG"))
            advanced.append(ModelCatalogMenu.make_local_parameter_item(state, "vibevoice_local", "steps", "Steps"))

            advanced.append(
                ModelMenuShared.make_seed_item(state, SettingRef("vibevoice_local", "seed"))
            )
            return ModelMenuShared.make_grouped_items(high_level, advanced)

        ModelMenuShared.menu_wrapper(state, make_items)

# ---

def target_submenu(state: State) -> None:
    ModelMenuShared.target_submenu(
        state=state,
        heading="VibeVoice model",
        preset_targets=VibeVoiceBaseModel.PRESET_TARGETS,
        current_target=state.project.get_model_target('vibevoice_local'),
        default_target=VibeVoiceBaseModel.DEFAULT_TARGET,
        ask_custom_target=lambda: ask_model_target(state),
        apply_target=lambda target: apply_model_and_validate(state, target),
    )

def ask_model_target(state: State) -> None:
    project = state.project

    model_name = project.get_tts_model_type().value.ui["short_name"]
    ModelMenuShared.ask_target(
        project=project,
        dialog_type=state.prefs.file_dialog_type,
        spec=TargetPromptSpec(subject=f"{model_name} model", hf_example="vibevoice/VibeVoice-7B"),
        current_target=project.get_model_target('vibevoice_local'),
        callback=lambda _, target: apply_model_and_validate(state, target),
        on_clear=lambda: clear_custom_model(state),
        preset_targets=VibeVoiceBaseModel.PRESET_TARGETS,
        # The "VibeVoice model" item just above already names it
        show_subject=False,
    )

def apply_model_and_validate(state: State, target: ModelTarget) -> None:
    project = state.project

    previous_target = project.get_model_target('vibevoice_local')
    project.set_model_target('vibevoice_local', target)
    _ = ModelWorker.clear_models_if_running_blocking()

    # Preset targets are known-good repos with a single fixed architecture,
    # so there is nothing to learn from loading the model here. Custom
    # targets are arbitrary repos/paths, so validate those by loading.
    if target in VibeVoiceBaseModel.PRESET_TARGETS:
        project.save()
        print_feedback("\nModel set:", target.value)
        return

    printt(f"{COL_DIM_ITALICS}Initializing model...")
    printt()

    inspection, error = ModelWorker.inspect_tts_blocking(state)
    if error or inspection is None:
        project.set_model_target('vibevoice_local', previous_target)
        _ = ModelWorker.clear_models_if_running_blocking()
        ask.ask_error(f"\n{error}")
        return

    project.save()
    print_feedback("\nModel set:", target.value)

def clear_custom_model(state: State) -> None:
    project = state.project
    project.set_model_target('vibevoice_local', None)
    project.save()
    _ = ModelWorker.clear_models_if_running_blocking()
    print_feedback("Cleared, will use default model")
