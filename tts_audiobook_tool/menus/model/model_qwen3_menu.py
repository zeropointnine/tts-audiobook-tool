from collections.abc import Callable
from typing import Any

from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool import ask
from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.menus.menu_util import MenuItem
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.model_worker_protocol import TtsInspected
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.qwen3_base_model import Qwen3BaseModel
from tts_audiobook_tool.util import *
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared, TargetPromptSpec

class ModelQwen3Menu:
    """
    Note, menu requires knowing qwen3 model type,
    which requires model being instantiated
    (unlike the other static model menus, which do not require this)
    """

    SAMPLING_PROMPT_SUFFIX = "(applies to both talker and subtalker)"

    @staticmethod
    def menu(state: State, inspection: TtsInspected) -> None:
        metadata = inspection.metadata or {}

        def get_model_type() -> str:
            return str(metadata.get("model_type", state.project.get_model_setting('qwen3tts_local', 'model_type')))

        def get_generate_defaults() -> dict[str, Any]:
            value = metadata.get("generate_defaults", {})
            return value if isinstance(value, dict) else {}

        def apply_target_and_refresh(target: ModelTarget) -> None:
            def refresh(updated_inspection: TtsInspected) -> None:
                nonlocal metadata
                metadata = updated_inspection.metadata or {}

            apply_model_and_validate(state, target, on_applied=refresh)

        def clear_target_and_refresh() -> None:
            nonlocal metadata
            on_clear_model_target(state)
            # The built-in default is a Base model. Discard metadata from the
            # previously inspected custom target before this menu rerenders.
            metadata = {"model_type": "base"}

        def make_target_label(_) -> str:
            model_type = get_model_type()
            extra_suffix = f" {COL_DIM}(model type: {COL_ACCENT}{model_type}{COL_DIM})"
            return ModelMenuShared.make_target_label(
                label_prefix="Qwen3-TTS model",
                target=state.project.get_model_target('qwen3tts_local'),
                default_target=Qwen3BaseModel.DEFAULT_TARGET,
                remove_prefixes=["Qwen/"],
                extra_suffix=extra_suffix,
            )

        def make_items(_: State) -> list[MenuItem]:
            generate_defaults = get_generate_defaults()

            # Model
            high_level = [
                MenuItem(
                    make_target_label,
                    lambda _, __: model_target_submenu(
                        state, apply_target_and_refresh, clear_target_and_refresh
                    ),
                )
            ]

            advanced = []
            # Always show rolling cont setting even though requires type 'base' and batch 1
            item = MenuItem(
                ModelMenuShared.make_rolling_continuation_label(state.project.get_model_setting('qwen3tts_local', 'rolling_cont')),
                lambda _, __: ModelMenuShared.ask_rolling_continuation(
                    state=state,
                    target=SettingRef("qwen3tts_local", "rolling_cont"),
                    max_value=Qwen3BaseModel.ROLLING_CONTINUATION_MAX_LENGTH,
                    qualifier_line="Qwen3-TTS model must be of type \"base\", and batch size must be 1."
                )
            )
            advanced.append(item)

            default_temp = generate_defaults.get(
                "temperature", Qwen3BaseModel.TEMPERATURE_FALLBACK_DEFAULT
            )
            item = ModelMenuShared.make_temperature_item(
                state=state,
                target=SettingRef("qwen3tts_local", "temperature"),
                default_value=default_temp,
                min_value=Qwen3BaseModel.TEMPERATURE_MIN,
                max_value=Qwen3BaseModel.TEMPERATURE_MAX,
                prompt_suffix=ModelQwen3Menu.SAMPLING_PROMPT_SUFFIX
            )
            advanced.append(item)

            default_top_p = generate_defaults.get(
                "top_p", Qwen3BaseModel.TOP_P_DEFAULT
            )
            item = ModelMenuShared.make_top_p_item(
                state=state,
                target=SettingRef("qwen3tts_local", "top_p"),
                default_value=default_top_p,
                prompt_suffix=ModelQwen3Menu.SAMPLING_PROMPT_SUFFIX
            )
            advanced.append(item)

            default_top_k = generate_defaults.get(
                "top_k", Qwen3BaseModel.TOP_K_DEFAULT
            )
            item = ModelMenuShared.make_top_k_item(
                state=state,
                target=SettingRef("qwen3tts_local", "top_k"),
                default_value=default_top_k,
                prompt_suffix=ModelQwen3Menu.SAMPLING_PROMPT_SUFFIX
            )
            advanced.append(item)

            default_rp = generate_defaults.get(
                "repetition_penalty", Qwen3BaseModel.REPETITION_PENALTY_DEFAULT
            )
            item = ModelMenuShared.make_repetition_penalty_item(
                state=state,
                target=SettingRef("qwen3tts_local", "repetition_penalty"),
                default_value=default_rp
            )
            advanced.append(item)

            advanced.append(ModelMenuShared.make_seed_item(state, SettingRef("qwen3tts_local", "seed"), add_batch_warning=True))
            return ModelMenuShared.make_grouped_items(high_level, advanced)

        ModelMenuShared.menu_wrapper(state, make_items)

# ---

def model_target_submenu(
    state: State,
    apply_target: Callable[[ModelTarget], None] | None = None,
    on_clear: Callable[[], None] | None = None,
) -> None:
    resolved_apply_target = apply_target
    if resolved_apply_target is None:
        resolved_apply_target = lambda target: apply_model_and_validate(state, target)

    ModelMenuShared.target_submenu(
        state=state,
        heading="Qwen3-TTS model",
        preset_targets=Qwen3BaseModel.PRESET_TARGETS,
        current_target=state.project.get_model_target('qwen3tts_local'),
        default_target=Qwen3BaseModel.DEFAULT_TARGET,
        ask_custom_target=lambda: ask_target(state, resolved_apply_target, on_clear),
        apply_target=resolved_apply_target,
    )

def ask_target(
    state: State,
    apply_target: Callable[[ModelTarget], None] | None = None,
    on_clear: Callable[[], None] | None = None,
) -> None:
    project = state.project
    resolved_apply_target = apply_target
    if resolved_apply_target is None:
        resolved_apply_target = lambda target: apply_model_and_validate(state, target)

    model_name = project.get_tts_model_type().value.ui["short_name"]
    ModelMenuShared.ask_target(
        project=project,
        dialog_type=state.prefs.file_dialog_type,
        spec=TargetPromptSpec(
            subject=f"{model_name} model", hf_example="zeropointnine/Darwin-TTS-1.7B-Cross-Qwen3Tokenizer"),
        current_target=project.get_model_target('qwen3tts_local'),
        callback=lambda _, target: resolved_apply_target(target),
        on_clear=on_clear if on_clear is not None else lambda: on_clear_model_target(state),
        preset_targets=Qwen3BaseModel.PRESET_TARGETS,
        # The "Qwen3-TTS model" item just above already names it
        show_subject=False,
    )

def apply_model_and_validate(
    state: State,
    target: ModelTarget,
    on_applied: Callable[[TtsInspected], None] | None = None,
) -> None:
    project = state.project

    previous_target = project.get_model_target('qwen3tts_local')
    previous_model_type = project.get_model_setting('qwen3tts_local', 'model_type')

    def revert() -> None:
        project.set_model_target('qwen3tts_local', previous_target)
        project.set_model_setting('qwen3tts_local', 'model_type', previous_model_type)
        _ = ModelWorker.clear_models_if_running_blocking()

    project.set_model_target('qwen3tts_local', target)
    _ = ModelWorker.clear_models_if_running_blocking()

    printt(f"{COL_DIM_ITALICS}Initializing model...")
    printt()

    inspection, error = ModelWorker.inspect_tts_blocking(state)
    if error or inspection is None:
        revert()
        ask.ask_error(f"\nContents at {target.value} appear to be invalid:\n{error}")
        return

    metadata = inspection.metadata or {}
    inspected_type = str(metadata.get("model_type", ""))
    if not bool(metadata.get("is_model_type_supported", True)):
        ask.ask_error(f"Unsupported type: {inspected_type}")
        revert()
        ask.ask_enter_to_continue()
        return
    # Voices keep their speakers (`Voice.presets`); readiness flags any the
    # new checkpoint doesn't have.
    project.set_model_setting('qwen3tts_local', 'model_type', inspected_type)
    project.save()
    if on_applied is not None:
        on_applied(inspection)
    print_feedback("Model set:", target.value)
    ask.ask_enter_to_continue()

def on_clear_model_target(state: State) -> None:
    state.project.set_model_target('qwen3tts_local', None)
    state.project.set_model_setting('qwen3tts_local', 'model_type', "")
    state.project.save()
    _ = ModelWorker.clear_models_if_running_blocking()
    print_feedback("Cleared, will use default model")
