from dataclasses import replace
from pathlib import Path

from tts_audiobook_tool.app_types import FileDialogType, Strictness
from tts_audiobook_tool import ask
from tts_audiobook_tool.app_support import hints
from tts_audiobook_tool.constants_config import *
from tts_audiobook_tool.constants_hints import *
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil, MenuSubheader
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.menus.project_new_menu import ProjectNewMenu
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.util import *
from tts_audiobook_tool.state import State
from tts_audiobook_tool.text_ops import language_util
from tts_audiobook_tool.text_ops.whitelist import Whitelist
from tts_audiobook_tool.textual.fspicker import PickerScreen, PickSpec
from tts_audiobook_tool.textual.picker_app import run_picker

class ProjectMenu:

    @staticmethod
    def menu(state:State) -> None:

        def make_heading(_: State) -> str:
            return "Project"

        def on_new_project(_: State, __: MenuItem) -> None:
            ProjectNewMenu.menu(state)

        def on_existing_project(_: State, __: MenuItem) -> None:
            did = ProjectMenu.ask_and_set_existing_project(state)
            if did:
                print_feedback("Project directory set:", state.project.dir_path)
                ask.ask_enter_to_continue()

        def on_clear_language(_: State, __: MenuItem) -> None:
            state.project.language_code = ""
            Whitelist().set_language_code("")
            state.project.save()
            print_feedback("Language code cleared")

        def items_maker(_) -> list[MenuItem]:

            items = []

            items.append(
                MenuItem("New project", on_new_project, data=True)
            )

            items.append(
                MenuItem("Open existing project", on_existing_project, data=False)
            )

            if state.project.dir_path:

                items.append(
                    MenuItem("Close project", on_close_project)
                )

                items.append(MenuSubheader("Options"))
                items.append(
                    MenuItem(
                        lambda _: make_menu_label("Language code", state.project.language_code or "none"),
                        on_language,
                    )
                )

                if state.project.language_code:
                    items.append(
                        MenuItem("Clear language code", on_clear_language)
                    )

            return items

        MenuUtil.menu(
            state,
            make_heading,
            items_maker,
            breadcrumb="Project",
        )

    @staticmethod
    def ask_project_dir_path(
            console_message: str,
            dialog_title: str,
            initialdir: str = "",
            *,
            dialog_type: FileDialogType,
    ) -> str:
        """Return a normalized path to an existing project directory, or empty on cancel."""
        if dialog_type is FileDialogType.CONSOLE:
            return ask.ask_console_path(console_message)
        if dialog_type is FileDialogType.GUI:
            return ask.ask_dir_path(console_message, dialog_title, initialdir=initialdir)

        spec = PickSpec.choose_directory()
        return run_picker(PickerScreen(spec, initialdir, title=dialog_title))

    @staticmethod
    def ask_and_set_existing_project(state: State) -> bool:
        """
        Asks user for directory and if valid, sets state to existing project
        Returns True on success
        """
        s = "Enter existing project directory path:"
        s2 = "Select existing project directory"
        remembered = state.prefs.last_project_dir
        initial_dir = remembered if remembered and Path(remembered).is_dir() else state.project.dir_path
        dir = ProjectMenu.ask_project_dir_path(
            s, s2, initialdir=initial_dir, dialog_type=state.prefs.file_dialog_type,
        )
        if not dir:
            return False
        state.prefs.remember_picker_directory("last_project_dir", Path(dir).parent)
        err = ProjectLoadUtil.is_valid_project_dir(dir)
        if err:
            ask.ask_error(err)
            return False

        state.set_existing_project(dir)

        return True

# ---

def on_close_project(state: State, __: MenuItem) -> None:
    """Close the loaded project: forget its directory and load an empty project."""
    if not ask.ask_confirm("Close the current project? ", echo_yes=True):
        return
    state.reset()
    print_feedback("Project closed")

def on_language(state: State, __: MenuItem) -> None:

    MenuUtil.print_screen_heading(state, "Language code", breadcrumb="Language code")
    printt(LANGUAGE_CODE_DESC)
    printt()

    # TODO: consider making this a property of TtsBaseModel
    required_model_languages = []

    # Chatterbox Multilingual special case
    if state.project.get_tts_model_type().id == "chatterbox_local" and state.project.get_model_setting('chatterbox_local', 'type').is_multilingual:
        inspection, error = ModelWorker.inspect_tts_blocking(state)
        if error or inspection is None:
            ask.ask_error(error or "Couldn't inspect Chatterbox model")
            return
        languages = (inspection.metadata or {}).get("supported_languages_multi", [])
        if isinstance(languages, (list, tuple)):
            required_model_languages = [str(value) for value in languages]
        printt(f"Chatterbox-Multilingual requires one of the following language codes:\n{required_model_languages}")
        printt()

    def validator(code: str) -> str:

        # (1) Super-basic syntax check
        code = code.strip()
        bad = len(code) > 5
        bad = bad or not any(char.isalpha() for char in code)
        if bad:
            return "Bad value"

        # (2) Required model language
        if required_model_languages and language_util.normalize_language_code(code) not in required_model_languages:
            return "Language code not supported by Chatterbox Multilingual"

        # (3) Hint-side-effect re: CJK
        if not language_util.is_validation_supported(code): # (not to be confused with chatterbox multilingual requirement)
            text = HINT_VALIDATION_UNSUPPORTED_LANGUAGE.text.replace("%1", str(sorted(language_util.CJK_LANGUAGES)))
            hint = replace(HINT_VALIDATION_UNSUPPORTED_LANGUAGE, text=text)
            hints.show_hint(hint, and_prompt=True)

        # (4) Hint-side-effect re: strictness non-en
        if not Whitelist.supports_language(code) and state.project.strictness != Strictness.LOW:
            if language_util.is_validation_supported(code):
                state.project.strictness = Strictness.LOW
                state.project.save()
                hints.show_hint(HINT_FORCED_STRICTNESS_LOW, and_prompt=True)

        return ""

    prompt = f"Enter two-letter language code {COL_DIM}(Eg, \"en\", \"es\", \"zh\", \"pt\", etc){COL_DEFAULT}:"
    did_save = ask.ask_string_and_save(
        state.project,
        prompt,
        "language_code",
        "Project language code set to:",
        validator=validator,
        normalizer=lambda value: value.strip().lower(),
    )
    Whitelist().set_language_code(state.project.language_code)
    if did_save and Whitelist.supports_language(state.project.language_code):
        hints.show_hint_if_necessary(
            state.prefs,
            HINT_TOLERANCE_FIRST_CLASS,
            and_prompt=True,
        )

LANGUAGE_CODE_DESC = f"""For best results, set the book's main language before importing text.
The app uses it when splitting text into sentences and phrases and to check
generated audio against the source with Whisper.

Some speech models also use or require this setting.

{COL_DIM}English (en) and Spanish (es) get enhanced checks that help avoid
unnecessary retries when Whisper mishears uncommon words."""
