from tts_audiobook_tool import ask
from tts_audiobook_tool.app_support.interrupts import Interrupts
from tts_audiobook_tool.sound.audio_convert import describe_error, transcode_to_aac
from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil
from tts_audiobook_tool.state import State
from tts_audiobook_tool.util import *

class TranscodeUtil:
    """
    Transcodes final FLAC file to AAC/MP4, and transferring over app metadata
    """

    @staticmethod
    def ask_transcode_abr_flac_to_aac(state: State) -> None:

        path = ask.ask_input("Enter FLAC file path or directory of FLAC files: ")
        if not path:
            return
        if not os.path.exists(path):
            ask.ask_enter_to_continue("No such file or directory.")
            return

        if os.path.isfile(path):
            if not path.lower().endswith(".flac"):
                ask.ask_enter_to_continue("Must have \".flac\" file suffix.")
                return
            m4a_path = Path(path).with_suffix(".m4a")
            if m4a_path.exists():
                ask.ask_enter_to_continue("M4A file already exists with that file stem.")
                return
            dir_flac_paths = [path]
        else:
            dir_flac_paths = []
            for file in os.listdir(path):
                file_path = os.path.join(path, file)
                if file_path.lower().endswith(".flac"):
                    dir_flac_paths.append(file_path)
            if not dir_flac_paths:
                ask.ask_enter_to_continue("No FLAC files in directory.")
                return

        warnings = []
        flac_paths = []
        for dir_flac_path in dir_flac_paths:
            m4a_path = Path(dir_flac_path).with_suffix(".m4a")
            if m4a_path.exists():
                warnings.append(f"M4A file already exists for {Path(dir_flac_path).name}")
            else:
                meta_string = AudioMetaUtil.get_flac_metadata_field(dir_flac_path, APP_META_FLAC_FIELD)
                if not meta_string:
                    warnings.append(f"Not a tts-audiobook-tool FLAC file: {Path(dir_flac_path).name}")
                else:
                    flac_paths.append(dir_flac_path)

        if warnings:
            printt("\n".join(warnings))
            printt()

        if not flac_paths:
            ask.ask_enter_to_continue("No files to transcode.")
            return

        printt("Will transcode the following files:")
        printt("\n".join(flac_paths))
        printt()
        if not ask.ask_confirm(echo_yes=True):
            return

        for flac_path in flac_paths:

            printt(f"Transcoding to AAC/M4A: {flac_path}")
            printt()

            new_path, err = TranscodeUtil.transcode_abr_flac_to_aac(flac_path)
            printt()

            if err:
                s = f"{COL_ERROR}{err}"
            else:
                s = f"Saved: {COL_ACCENT}{new_path}"
            printt(s)
            printt()

        ask.ask_input("Press enter to continue: ")


    @staticmethod
    def transcode_abr_flac_to_aac(src_path: str, kbps: int=96) -> tuple[str, str]:
        """
        1) Reads the app metadata from flac file
        2) Encodes the audio to AAC/M4A (PyAV, no FFmpeg executable)
        3) Adds the app metadata (and ABR image blobs) using mutagen

        Control-C cancels. Returns tuple of output file path and error message, mutually exclusive
        """

        m4a_path = Path(src_path).with_suffix(".m4a")
        if m4a_path.exists():
            return "", "M4A file already exists with same file stem"
        m4a_path = str(m4a_path)

        meta_string = AudioMetaUtil.get_flac_metadata_field(src_path, APP_META_FLAC_FIELD)
        if not meta_string:
            return "", "FLAC file has no tts-audiobook-tool metadata"

        Interrupts().set("concatenating")
        try:
            transcode_to_aac(
                src_path, m4a_path, bitrate=f"{kbps}k",
                cancel_check=lambda: Interrupts().did_interrupt,
            )
        except Exception as e:
            return "", describe_error(e)
        finally:
            Interrupts().clear()

        # The JSON is copied verbatim, so its image overlay carries over; the
        # image bytes move from FLAC APPLICATION blocks to MP4 atoms
        images = [
            (image_id, AudioMetaUtil.guess_image_mime(data), data)
            for image_id, data in AudioMetaUtil.get_flac_images(src_path)
        ]
        err = AudioMetaUtil.set_mp4_metadata_tag(
            m4a_path, APP_META_MP4_MEAN, APP_META_MP4_TAG, meta_string, images=images
        )
        if err:
            try:
                os.unlink(m4a_path) # even though encoding itself is success
            except:
                pass # meh
            return "", err

        return m4a_path, "" # success
