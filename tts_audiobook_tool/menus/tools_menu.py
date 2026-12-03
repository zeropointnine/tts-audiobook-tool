from tts_audiobook_tool import ask
from tts_audiobook_tool.app_support import hints
from tts_audiobook_tool.constants_hints import *
from tts_audiobook_tool.enhance import enhance_menu
from tts_audiobook_tool.menus.epub_menu_util import EpubMenuUtil, EpubPromptMessages
from tts_audiobook_tool.menus.menu_util import MenuItem, MenuUtil
from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
from tts_audiobook_tool.prefs import Prefs
from tts_audiobook_tool.sound.mp3_concat import SoundConcatTranscodeUtil
from tts_audiobook_tool.sound.play_sound_util import PlaySoundUtil
from tts_audiobook_tool.sound.sound_extra_util import SoundExtraUtil
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.state import State
from tts_audiobook_tool.sound.transcode_util import TranscodeUtil
from tts_audiobook_tool.util import *

class ToolsMenu:

    @staticmethod
    def menu(state: State) -> None:

        def speed_handler(_: State, __: MenuItem):
            hints.show_hint_if_necessary(state.prefs, HINT_SPEED_UP)
            ToolsMenu.ask_save_speed_up_audio(state.prefs)

        def item_maker(_: State) -> list[MenuItem]:

            enhance_item = MenuItem(
                "Enhance a pre-existing audiobook",
                lambda _, __: enhance_menu.menu(state)
            )
            epub_to_text_item = MenuItem(
                "Convert EPUB to text file",
                lambda _, __: ToolsMenu.ask_convert_epub_to_text_file(state)
            )
            mp3s_item = MenuItem(
                "Concatenate a directory of audio files",
                lambda s, _: SoundConcatTranscodeUtil.ask_and_concat_audio_files(
                    dialog_type=s.prefs.file_dialog_type,
                )
            )
            transcode_item = MenuItem(
                "Transcode an app-created FLAC to M4B, preserving custom metadata",
                lambda _, __: TranscodeUtil.ask_transcode_abr_flac_to_aac(state)
            )
            speed_item = MenuItem("Speed up voice sample", speed_handler)

            return [enhance_item, epub_to_text_item, mp3s_item, transcode_item, speed_item]

        MenuUtil.menu(state, "Tools", item_maker, breadcrumb="Tools")

    @staticmethod
    def ask_convert_epub_to_text_file(state: State) -> None:
        epub_path = EpubMenuUtil.ask_epub_path(
            state.prefs,
            EpubPromptMessages(
                console_message="Enter file path to EPUB file",
                dialog_title="Select EPUB file",
            )
        )
        if not epub_path:
            return

        epub_import_result = EpubMenuUtil.import_epub(
            epub_path=epub_path,
            max_words=state.project.max_words,
            segmentation_strategy=state.project.segmentation_strategy,
            language_code=state.project.language_code,
            dialog_segmentation=state.project.dialog_segmentation,
        )
        if epub_import_result is None:
            return
        if not epub_import_result.raw_text.strip():
            ask.ask_enter_to_continue("No text found in EPUB.")
            return

        EpubMenuUtil.print_import_info(epub_import_result)
        text_file_path = EpubMenuUtil.make_text_file_path(epub_path)
        err = EpubMenuUtil.save_text_file(epub_import_result.raw_text, text_file_path)
        if err:
            ask.ask_error(err)
            return

        EpubMenuUtil.print_text_file_created(text_file_path)
        ask.ask_enter_to_continue()

    @staticmethod
    def ask_save_speed_up_audio(prefs: Prefs) -> None:

        def cleanup():
            PlaySoundUtil.stop_sound_async()

        path = VoiceMenuShared.ask_sound_file_path(prefs, "Enter sound clip:", "Select sound clip")
        if not path:
            return
        result = SoundFileUtil.load(path)
        if isinstance(result, str):
            ask.ask_error(result)
            return
        sound = result

        _, playback_error = PlaySoundUtil.play_sound_async(sound)
        if not playback_error:
            printt("Playing audio...")

        printt()
        s ="Enter new speed as a percentage (range: 50-200) (50 = half as fast, 200 = twice as fast):"
        printt(s)
        inp = ask.ask_input()
        if not inp:
            cleanup()
            return
        if not inp.isdigit():
            ask.ask_error("Bad value")
        percent = float(inp)
        if not (50 <= percent <= 200):
            ask.ask_error("Out of range")
        result = SoundExtraUtil.speed_up_audio(sound, percent / 100)
        if isinstance(result, str):
            ask.ask_error(result)
            cleanup()
            return
        new_sound = result

        path_obj = Path(path)
        new_stem = f"{path_obj.stem}_speed_{int(percent)}_percent"
        new_path = str(path_obj.with_stem(new_stem).with_suffix(".flac"))

        err = SoundFileUtil.save_flac(new_sound, new_path)
        if err:
            ask.ask_error(err)
            cleanup()
            return

        _, playback_error = PlaySoundUtil.play_sound_async(new_sound)
        if not playback_error:
            printt("Playing new version...")

        printt()
        printt(f"Saved new file to: {new_path}")
        ask.ask_enter_to_continue()
        cleanup()
