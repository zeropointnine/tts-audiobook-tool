from tts_audiobook_tool.app_types.model_target import ModelTarget
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil
from tts_audiobook_tool.menus.model.model_catalog_menu import ModelCatalogMenu
from tts_audiobook_tool.menus.model.model_menu_shared import ModelMenuShared
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts_models.dots_base_model import (
    DotsBaseModel,
    DotsCompileMode,
)
from tts_audiobook_tool.util import make_menu_label, print_feedback

class ModelDotsMenu:
    @staticmethod
    def menu(state: State) -> None:
        def make_target_label(_: State) -> str:
            return ModelMenuShared.make_target_label(
                label_prefix="dots.tts model",
                target=state.project.get_model_target('dots_local'),
                default_target=DotsBaseModel.DEFAULT_TARGET,
                remove_prefixes=["dots-studio/"],
            )

        def make_compile_label(_: State) -> str:
            mode = DotsCompileMode.get_by_enabled(state.project.get_model_setting('dots_local', 'compile'))
            default = DotsCompileMode.default()
            return make_menu_label("Compile", mode.label, default.label)

        def item(name: str, label: str) -> MenuItem:
            return ModelCatalogMenu.make_local_parameter_item(state, "dots_local", name, label)

        def make_items(_: State) -> list[MenuItem]:
            high_level = [
                MenuItem(
                    make_target_label,
                    lambda _, __: ModelDotsMenu.target_submenu(state),
                )
            ]
            advanced = [
                MenuItem(
                    make_compile_label,
                    lambda _, __: ModelDotsMenu.compile_submenu(state),
                )
            ]

            target = state.project.get_model_target('dots_local')
            if not DotsBaseModel.is_sampling_locked_target(target):
                name, variant = DotsBaseModel.get_num_steps_config(target)
                advanced.append(item(name, f"Steps ({variant})"))
            advanced.append(item("speaker_scale", "Speaker scale"))
            if DotsBaseModel.is_cfg_configurable_target(target):
                advanced.append(item("guidance_scale", "CFG"))

            advanced.append(ModelMenuShared.make_seed_item(state, SettingRef("dots_local", "seed")))
            return ModelMenuShared.make_grouped_items(high_level, advanced)

        ModelMenuShared.menu_wrapper(state, make_items)

    @staticmethod
    def target_submenu(state: State) -> None:
        sublabels = [
            "Full flow-matching (post-trained); configurable NFE and CFG 1.2",
            "MeanFlow-distilled student of SOAR; 4 steps, no CFG",
            "Distilled, fixed two-step sCM sampling; 2 steps, no CFG",
            "Distilled, fixed one-step sampling; 1 step, no CFG",
        ]

        def on_select(target: ModelTarget) -> None:
            state.project.set_model_target('dots_local', None if target == DotsBaseModel.DEFAULT_TARGET else target)
            state.project.save()
            _ = ModelWorker.clear_models_if_running_blocking()
            print_feedback("Model set:", target.value)

        MenuUtil.options_menu(
            state=state,
            heading_text="dots.tts model",
            labels=DotsBaseModel.PRESET_REPO_IDS,
            values=DotsBaseModel.PRESET_TARGETS,
            current_value=DotsBaseModel.resolve_target(state.project.get_model_target('dots_local')),
            default_value=DotsBaseModel.DEFAULT_TARGET,
            on_select=on_select,
            sublabels=sublabels,
            breadcrumb="dots.tts model",
        )

    @staticmethod
    def compile_submenu(state: State) -> None:
        modes = list(DotsCompileMode)
        subheading = (
            "Whether dots.tts compiles its inference kernels. Compiling is much\n"
            "faster to generate but slows model load (a one-time warm-up) and\n"
            "uses more working memory. Disabling skips compilation for a faster\n"
            "load and lower memory at the cost of slower generation."
        )

        def on_select(mode: DotsCompileMode) -> None:
            state.project.set_model_setting('dots_local', 'compile', mode.enabled)
            state.project.save()
            _ = ModelWorker.clear_models_if_running_blocking()
            print_feedback("Compile set to:", mode.label)

        current = DotsCompileMode.get_by_enabled(state.project.get_model_setting('dots_local', 'compile'))
        MenuUtil.options_menu(
            state=state,
            heading_text="Compile",
            labels=[mode.label for mode in modes],
            values=modes,
            current_value=current,
            default_value=DotsCompileMode.default(),
            on_select=on_select,
            sublabels=[mode.description for mode in modes],
            subheading=subheading,
            breadcrumb="dots.tts compile",
        )
