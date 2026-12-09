from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool import ask
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.pocket_base_model import PocketBaseModel
from tts_audiobook_tool.util import *
from tts_audiobook_tool.menus.model.model_catalog_menu import ModelCatalogMenu
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared

class ModelPocketMenu:

    @staticmethod
    def menu(state: State) -> None:

        def make_language_label(_) -> str:
            lang = state.project.get_model_setting('pocket_local', 'model_code')
            # No default: a selection is required (see PocketBaseModel.get_blocking_issues)
            label = make_currently_string(lang, required_predicate=lambda: not lang)
            return f"Pocket model {label}"

        def make_items(_: State) -> list[MenuItem]:

            high_level = [
                MenuItem(
                    make_language_label, 
                    lambda _, __: ask_language(state),
                )
            ]

            advanced = []
            advanced.append(ModelCatalogMenu.make_local_parameter_item(
                state, "pocket_local", "temperature", "Temperature"))

            advanced.append(
                ModelMenuShared.make_seed_item(state, SettingRef("pocket_local", "seed"))
            )

            return ModelMenuShared.make_grouped_items(high_level, advanced)

        ModelMenuShared.menu_wrapper(state, make_items)

# ---

def ask_language(state: State) -> None:

    languages = PocketBaseModel.LANGUAGES
    recommended = PocketBaseModel.get_recommended_language(state.project)

    def on_select(lang: str) -> None:

        previous = state.project.get_model_setting('pocket_local', 'model_code')
        if lang == previous:
            return

        # Validation step arguably non-essential since we're using a controlled, hard-list, but yea
        printt(f"{COL_DIM_ITALICS}Validating... ")
        printt()
        state.project.set_model_setting('pocket_local', 'model_code', lang)
        state.project.save()
        _ = ModelWorker.clear_models_if_running_blocking()
        inspection, error = ModelWorker.inspect_tts_blocking(state)
        if error or inspection is None:
            state.project.set_model_setting('pocket_local', 'model_code', previous)
            state.project.save()
            _ = ModelWorker.clear_models_if_running_blocking()
            ask.ask_error(f"\n{error}")
            return
        printt(f"{COL_DIM_ITALICS}OK ")
        printt()

    MenuUtil.options_menu(
        state=state,
        heading_text="Pocket model",
        labels=[PocketBaseModel.make_language_label(code, recommended) for code in languages],
        values=languages,
        current_value=state.project.get_model_setting('pocket_local', 'model_code') or None,
        default_value=None,
        on_select=on_select,
    )

