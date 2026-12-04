import os
import re

from tts_audiobook_tool.system_support.ansi import Ansi

package_dir = os.path.dirname(os.path.abspath(__file__))

APP_NAME = "tts-audiobook-tool"
APP_URL = "https://github.com/zeropointnine/tts-audiobook-tool"

APP_USER_SUBDIR = "tts_audiobook_tool"
APP_TEMP_SUBDIR = "tts_audiobook_tool"
ASSETS_DIR_NAME = "assets"
CHROME_USER_DATA_DIR_NAME = "chromium-user-data"

PROJECT_SOUND_SEGMENTS_SUBDIR = "segments"
# Pending (not yet accepted) quick-generation outputs; disposable.
PROJECT_SEGMENTS_TEMP_SUBDIR = "segments_temp"
PROJECT_CONCAT_SUBDIR = "combined"
PROJECT_VOICE_SUBDIR = "voice"
# Display-only images extracted at EPUB import (see docs-dev/epub-images.md)
PROJECT_IMAGES_SUBDIR = "images"
PROJECT_REALTIME_OUTPUT_SUBDIR = "realtime"
PROJECT_CHAT_OUTPUT_SUBDIR = "chat"
PROJECT_GEN_LOG_SUBDIR = "gen_logs"
PROJECT_JSON_FILE_NAME = "project.json"
PROJECT_TEXT_FILE_NAME = "project_text.json"
PROJECT_TEXT_SEGMENTS_FILE_NAME = PROJECT_TEXT_FILE_NAME
PROJECT_TEXT_RAW_FILE_NAME = "project_text_raw.txt"
PROJECT_TEXT_EPUB_FILE_NAME = "project_text.epub"

STT_TEMP_TRANSCRIBED_WORDS = "temp_words.pkl"

# Allow declared word/phrase equivalents during word-error alignment.
# Other allowances (homophones and uncommon words) remain independent.
ENABLE_WORD_EQUIVALENCE = True

# Excessive-duration validation threshold: base + per-word, plus a flat allowance
# for internal silence gaps. Saved sound segments are no longer gap-limited at
# generation time (that happens when concatenating), so a segment's duration can
# legitimately include gaps this validation step never sees cut.
EXCESSIVE_DURATION_BASE_SECONDS = 1.5
EXCESSIVE_DURATION_PER_WORD_SECONDS = 0.75
EXCESSIVE_DURATION_GAP_ALLOWANCE_SECONDS = 2.0

# Semantic ("excess audio") trimming skips a start or end trim whose duration is
# shorter than this; such a trim is not worth making or reporting.
MIN_SEMANTIC_TRIM_SECONDS = 0.1

# App's samplerate for final outputs (post-processed sound segments, sound output stream, etc).
APP_SAMPLE_RATE = 48000

# Samplerate required for whisper audio input
WHISPER_SAMPLERATE = 16000

MAX_WORDS_PER_SEGMENT_DEFAULT = 40
MAX_WORDS_PER_SEGMENT_MIN = 20
MAX_WORDS_PER_SEGMENT_MAX = 80
MAX_WORDS_PER_SEGMENT_RECO_RANGE = (40, 80, "")

TOP_P_MIN_DEFAULT = 0.01
TOP_P_MAX_DEFAULT = 1.0

TOP_K_MIN_DEFAULT = 1
TOP_K_MAX_DEFAULT = 100

REPETITION_PENALTY_MIN_DEFAULT = 1.0
REPETITION_PENALTY_MAX_DEFAULT = 2.0

SEED_MAX = 2**32 - 1

CTRANSLATE_REQUIRED_CUDNN_VERSION = 91002

# (file name, label, associated TTS model ids)
CHAT_SYSTEM_PROMPTS: list[tuple[str, str, list[str]]] = [
    ("chat_system_prompt_default.txt", "Default", []),
    ("chat_system_prompt_higgs_v3.txt", "Higgs V3 \"control tokens\"",
        ["higgs_v3_sglomni", "higgs_v3_audiocpp"]),
    ("chat_system_prompt_fish_s2.txt", "Fish S2 \"tags\"",
        ["fish_s2_local", "fish_s2_sglomni", "fish_s2_audiocpp"]),
    ("chat_system_prompt_fish_drama3.txt", "Fish Drama 3 point tags, paired tags",
        ["fish_drama3_audiocpp"]),
    ("chat_system_prompt_breeze_tts2.txt", "Breeze TTS 2 \"audio tags\"",
        ["breeze_tts_2_local", "breeze_tts_2_audiocpp"]),
]

# Value used for normalization after any sound transform post-processing steps (eg, after high-shelf EQ)
NORMALIZATION_HEADROOM_DB = 1.0

AAC_BITRATES = ["64k", "96k", "128k"]
AAC_BITRATE_DEFAULT = "96k"

APP_META_FLAC_FIELD = "TTS_AUDIOBOOK_TOOL"
APP_META_MP4_MEAN = "tts-audiobook-tool"
APP_META_MP4_TAG = "audiobook-data"
# ABR metadata version history:
# - 1: original timed text/bookmark payload; missing version implies 1
# - 2: adds project_snapshot
# - 3: adds structural sections metadata for reader/player navigation
# - 4: preserves phrase subdivisions as nested text_segments lists
# - 5: readers must ignore unrecognized fields (payload, text segment leaves,
#      section descriptors) instead of rejecting the file
# - 6: MP4 display image bytes live in a trailing UUID box, not in moov
#
# Bump this only when a reader must change to handle a file. Producer-side
# changes to 'project_snapshot' contents — such as dropping 'dir_path' in
# favor of the display-only 'source_dir_display' — are not version bumps:
# no reader is required to treat those snapshots any differently.
ABR_VERSION = 6
PROJECT_SPEC_VERSION = 5

AAC_SUFFIXES = [".m4a", ".m4b", ".mp4"]

COL_ACCENT = Ansi.hex("ffaa44")
COL_HIGHLIGHT = COL_ACCENT # used for actionable/highlighted labels
COL_ORANGE = Ansi.hex("ff8800")
COL_ERROR = Ansi.hex("ff0000")
COL_GRAY = Ansi.hex("808080")
COL_DIM = Ansi.hex("888888")
COL_MEDIUM = Ansi.hex("cccccc")
COL_INPUT = Ansi.hex("aaaaaa")
COL_OK = Ansi.hex("00ff00")
COL_DEFAULT = Ansi.RESET # default text color being that of the terminal; we're assuming this is probably a light color
COL_DIM_ITALICS = COL_DIM + Ansi.ITALICS

BULLET_CHAR = "\u25B8" # ▸

PLAYER_URL = "https://zeropointnine.github.io/tts-audiobook-tool/browser_player/"

SPACE_BREAK_SOUND_EFFECT_PATH = os.path.join(package_dir, ASSETS_DIR_NAME, "card_flip.wav")
SECTION_BREAK_SOUND_EFFECT_PATH = os.path.join(package_dir, ASSETS_DIR_NAME, "page_turn.wav")

# Label of the unfiltered file type choice in the file pickers (tkinter and Textual)
ALL_FILES_LABEL = "All files"

# Label of the general-purpose sound file type choice in the file pickers (tkinter and Textual)
SOUND_FILES_LABEL = "Sound files"

# Suffixes listed under SOUND_FILES_LABEL: the typical suffixes of audio files the app can
# decode (`SoundFileUtil.load`) that Mutagen also recognizes (`SoundFileUtil.is_valid_sound_file`).
# Other decodable files are reachable with ALL_FILES_LABEL.
SOUND_FILE_SUFFIXES = (
    ".wav", ".flac", ".mp3", ".aac", ".m4a", ".m4b", ".ogg", ".opus", ".aiff", ".aif", ".wma"
)

# Tk filetypes globs are space-separated, not comma-separated
FILE_REQUESTOR_SOUND_TYPES = [
    (SOUND_FILES_LABEL, " ".join(f"*{suffix}" for suffix in SOUND_FILE_SUFFIXES)), (ALL_FILES_LABEL, '*.*')
]

# App uses this format for file names of audio fragments.
# Example file name: "[00001] [0123456789ABCDEF] [my_voice] [any_other_bracketed_tags] Hello_world.flac"
# Capturing group 1 is segment index - digits enclosed in brackets (eg, "00001")
# Capturing group 2 is hex hash - 16 hex characters enclosed brackets (eg, "0123456789ABCDEF")
# Capturing group 3 is voice label - alphanumeric chars (and underscores) enclosed in brackets
# Rest of string can be anything
pattern = r"\[(\d+)\] \[([0-9A-Fa-f]{16})\] \[(\w+)\] .*"
SOUND_SEGMENT_FILE_NAME_PATTERN = re.compile(pattern)

# Regex for "[h...]", where "h" is 16 hex characters.
# Captures the hex string (w/o the brackets)
# Eg, "[0123456789ABCDEF]"
# App uses this format for including 64-bit hash values in filenames.
pattern = r'\[([0-9a-fA-F]{16})\]'
HASH_PATTERN = re.compile(pattern)

SGL_OMNI_URL_DEFAULT = "http://localhost:8000"

LAVA_SR_PROJECT_URL = "https://github.com/ysharma3501/LavaSR"

OPT_IN_INSTRUCTIONS = (
    "[1] Visit %1\n"
    "    and authorize access using a logged-in Hugging Face account.\n"
    "[2] Run `hf auth login` and enter valid Hugging Face access token.\n"
    "[3] Restart the app"
)

ROLLING_CONTINUATION_DESC = \
"""Within a paragraph, uses up to this many previous
generated segments as context for the next segment.

Larger values may improve continuity;
lower values may allow for more natural variation."""
