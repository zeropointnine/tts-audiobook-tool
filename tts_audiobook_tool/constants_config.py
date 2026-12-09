"""
Constants - config-like values
TODO: consider making this a config file proper
"""

import os
import tempfile

from tts_audiobook_tool.app_types import HighShelfEq, SegmentationStrategy
from tts_audiobook_tool.constants import MAX_WORDS_PER_SEGMENT_MAX
from tts_audiobook_tool.conversation.conversation_types import ChatInputMode

DEV = os.getenv("TTS_AUDIOBOOK_TOOL_DEV", "").lower() in ("true", "1", "yes") and True

# Allows concat "Start" to create the audiobook file even when no sound segments
# have been generated (missing lines are skipped as usual). Dev-only.
ALLOW_CONCAT_WITHOUT_AUDIO = DEV

PROJECT_DEFAULT_LANGUAGE = "en"
PROJECT_DEFAULT_BREAK_EFFECT = False
PROJECT_DEFAULT_REALTIME_SAVE = False
PROJECT_DEFAULT_CHAT_SAVE = False
PROJECT_DEFAULT_CHAT_SAVE_MIC = False
PROJECT_DEFAULT_LIMIT_SILENCE_GAPS = False
PROJECT_DEFAULT_GEN_AUTO_CONCAT = False
PROJECT_DEFAULT_STREAMING_CHAT = True
PROJECT_DEFAULT_SEGMENTATION_STRATEGY = SegmentationStrategy.SENTENCE_PLUS
PROJECT_DEFAULT_GENERATIVE_UPSAMPLING = False
PROJECT_DEFAULT_HIGH_SHELF_EQ = HighShelfEq.DISABLED
PROJECT_MAX_RETRIES_DEFAULT = 2
PROJECT_MAX_RETRIES_MIN = 0
PROJECT_MAX_RETRIES_MAX = 5
PROJECT_BATCH_SIZE_DEFAULT = 1
PROJECT_BATCH_SIZE_MAX = 99
PROJECT_CONCURRENT_REQUESTS_MAX = 16

PREFS_DEFAULT_CHAT_INPUT_MODE = ChatInputMode.MIC_IMMEDIATE
PREFS_DEFAULT_CHAT_ECHO_OVERRIDE = False

# Limiting of internal silence gaps when importing voice clone samples
PREFS_DEFAULT_IMPORT_LIMIT_SILENCE_ENABLED = False
PREFS_DEFAULT_IMPORT_LIMIT_SILENCE_DURATION = 0.5
IMPORT_LIMIT_SILENCE_DURATION_MIN = 0.0
IMPORT_LIMIT_SILENCE_DURATION_MAX = 1.0

# Environment variable read at request time to obtain the LLM API key.
# The prefs file stores only this variable's name, never the key itself.
PREFS_DEFAULT_LLM_API_KEY_ENV_VAR = "OPEN_AI_KEY"

# Max seconds one TTS-inference step ("generate and validate batch") may take
# before the generation loop aborts and the model worker is reset.
GEN_TIMEOUT = 180

# SGL-Omni already has a 300s HTTP read timeout. Keep this outer wall-clock
# watchdog slightly more generous as a last-resort client-worker backstop.
SGL_OMNI_GEN_TIMEOUT = 330

# Worker diagnostics stack log. Appended by the STT watchdog (model_worker) and
# by the TTS generation-timeout watchdog (gen_timeout_util), so a stalled
# inference leaves a Python-stack snapshot behind even when no exception is
# raised. Shared path; entries are tagged ([stt]/[gen]) by their writer.
WORKER_STACK_LOG_PATH = os.path.join(
    tempfile.gettempdir(), "tts-audiobook-tool-worker-stacks.log"
)

# Max words per text chunk, applied to the source text in "STT flow"
MAX_WORDS_PER_SEGMENT_STT = 40

# Enhance-flow source-text segmentation policy. The enhance flow is the
# "opposite" of the TTS flow: segments feed forced alignment, not TTS prompts,
# so it uses its own settings instead of the current project's. Language code
# remains project-owned (it drives language-aware sentence segmentation).
ENHANCE_SEGMENTATION_STRATEGY = SegmentationStrategy.SENTENCE_PLUS
ENHANCE_MAX_WORDS_PER_SEGMENT = 60
ENHANCE_DIALOG_SEGMENTATION = False

# Enhance-flow feature flags; both versions are kept, switchable here, for A/B
# testing. See docs-dev/enhance-audiobook-flow.md ("Forced alignment").
# True: global anchored alignment (enhance_anchored_alignment).
# False: original greedy per-phrase cursor alignment.
ENHANCE_ANCHORED_ALIGNMENT = True
# True: join overlapping transcription windows at a word both share near the
# middle of their overlap. False: original timestamp-threshold join.
# Applies when transcribing; the transcription cache stores stitched words.
ENHANCE_OVERLAP_STITCHING = True

PROJECT_DEFAULT_LIMIT_SILENCE_GAPS_DURATION = 1.0
SILENCE_GAP_DURATION_MIN = 0.0
SILENCE_GAP_DURATION_MAX = 2.0

REAL_TIME_BUFFER_MAX_SECONDS = 60 * 5

PRINT_FEEDBACK_PAUSE = 0.8
PRINT_FEEDBACK_LONG_PAUSE = 1.6

CHAT_SILENCE_THRESHOLD_CHUNKED = 0.66
CHAT_SILENCE_THRESHOLD_IMMEDIATE = 1.0

# Use 0.0 to skip probability filtering
VOICE_CLONE_TRANSCRIBE_MIN_PROBABILITY = 0.75

ROLLING_CONTINUATION_MAX_WORDS = MAX_WORDS_PER_SEGMENT_MAX * 2
