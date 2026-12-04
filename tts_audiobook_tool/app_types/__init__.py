"""
Shared structural data types for the application

Foundational value-like types, lightweight domain structures
used across subsystems.

Intentionally excludes heavier stateful/persistent orchestrators such as
Project, Prefs, and State; those own lifecycle, IO, runtime coordination,
and application behavior rather than acting as lightweight shared structures.
"""

from __future__ import annotations
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cache
from typing import Any, Callable, NamedTuple, Protocol, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray
else:
    ndarray = Any

from tts_audiobook_tool.constants import *
from tts_audiobook_tool.text_ops import language_util

if TYPE_CHECKING:
    from tts_audiobook_tool.app_types.phrase import PhraseGroup

class SingletonBase:
    """
    Base class for singleton classes. Works.
    """
    _instances = {}
    def __new__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__new__(cls)
        return cls._instances[cls]
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

class FileDialogType(tuple[str, str], Enum):
    TUI = "tui", "Terminal UI dialog"
    GUI = "gui", "System dialog"
    CONSOLE = "console", "Text input"

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @staticmethod
    def get_default() -> FileDialogType:
        return FileDialogType.TUI

    @staticmethod
    def from_id(value: object) -> FileDialogType | None:
        return next((item for item in FileDialogType if item.id == value), None)


class Saveable(Protocol):
    """
    An object that can save its own data (`Project`, `Prefs`)
    """
    def save(self) -> str:
        """ Returns error string if any """
        ...

class Sound(NamedTuple):
    data: ndarray
    sr: int

    @property
    def duration(self) -> float:
        return len(self.data) / self.sr


StreamChunkCallback = Callable[[ndarray], None]
StreamEndCallback = Callable[[], None]

class Word(Protocol):
    """
    Duck-typed data structure for use with the `Word` objects returned by faster-whisper `generate()`
    """
    start: float
    end: float
    word: str
    probability: float

class ConcreteWord(Word):
    """
    Instantiatable "Word"-compatible object
    """
    def __init__(self, start: float, end: float, word: str, probability: float):
        self.start = start
        self.end = end
        self.word = word
        self.probability = probability

class Segment(Protocol):
    start: float
    end: float
    text: str
    words: Sequence[Word]

class ConcreteSegment(Segment):
    """
    Instantiatable `Segment`-compatible object for app-owned Whisper adapters.
    """
    def __init__(self, start: float, end: float, text: str, words: Sequence[Word]):
        self.start = start
        self.end = end
        self.text = text
        self.words = words

# ---

class NormalizationSpecs(NamedTuple):
    """
    Loudness target for per-segment loudness leveling (see sound/loudness_leveling.py)
    """
    id: str
    label: str
    description: str
    # Integrated loudness target, LUFS
    i: float
    # Loudness range, LU. Not used by leveling; only by the dev-only whole-file
    # loudnorm in testx/ffmpeg_loudnorm.py
    lra: float
    # Peak ceiling, dBTP
    tp: float

NORMALIZATION_SPECS_DEFAULT = NormalizationSpecs(
    id="default",
    label="Normal",
    description="Based on ACX audiobook guidelines",
    i=-19.0,
    lra=9.0,
    tp=-3.0,
)
NORMALIZATION_SPECS_STRONGER = NormalizationSpecs(
    id="stronger",
    label="Louder",
    description="Useful for mobile speaker output, noisy environments",
    i=-16.0,
    lra=6.0,
    tp=-2.5,
)

# Leveling is always on, so the former "Disabled" (id "none") adopts the
# default loudness preset.
NORMALIZATION_LEGACY_IDS = { "none": "default" }

class NormalizationType(Enum):
    DEFAULT = NORMALIZATION_SPECS_DEFAULT
    STRONGER = NORMALIZATION_SPECS_STRONGER

    @staticmethod
    @cache
    def all_ids() -> set[str]:
         return { item.value.id for item in NormalizationType }

    @staticmethod
    def from_id(s: str) -> NormalizationType | None:
        s = NORMALIZATION_LEGACY_IDS.get(s, s)
        for item in NormalizationType:
            if s == item.value.id:
                return item
        return None

# ---

class HighShelfEq(tuple[str, float, float, float], Enum):
    """
    Preset values for high-shelf EQ settings
    For use with function SoundUtil.high_shelf_eq()
    Value shape: (id, strength, boost_start_hz, q_like)
    """

    DISABLED = ("disabled", 0.0, 2800.0, 0.8)
    MODERATE = ("moderate", 0.6, 4200.0, 1.1)
    STRONGER = ("stronger", 1.1, 3600.0, 1.2)

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def strength(self) -> float:
        return self.value[1]

    @property
    def boost_start_hz(self) -> float:
        return self.value[2]

    @property
    def q_like(self) -> float:
        return self.value[3]

    @staticmethod
    def get_by_id(id: str) -> HighShelfEq | None:
        for item in list(HighShelfEq):
            if id == item.id:
                return item
        return None

# ---

class MinSegmentSentenceSilence(tuple[str, float, str], Enum):
    """
    Whether to enforce a minimum silence duration at sentence boundaries inside
    a sound segment (applied during concatenation; see sound/sentence_gap_util.py).
    Value shape: (id, duration_seconds, label); `id` is the JSON serialization value.
    """

    DISABLED = ("disabled", 0.0, "disabled")
    ENABLED = ("enabled", 0.5, "enabled")

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def duration(self) -> float:
        return self.value[1]

    @property
    def label(self) -> str:
        return self.value[2]

    @staticmethod
    def get_default() -> MinSegmentSentenceSilence:
        return MinSegmentSentenceSilence.DISABLED

    @staticmethod
    def get_by_id(id: str) -> MinSegmentSentenceSilence | None:
        for item in list(MinSegmentSentenceSilence):
            if id == item.id:
                return item
        return None

# ---

# WebP quality of the reduced-size image presets. Currently the same; kept
# separate so the presets can diverge later.
EPUB_IMAGE_MEDIUM_WEBP_QUALITY = 80
EPUB_IMAGE_SMALL_WEBP_QUALITY = 70


class EpubImageSize(tuple[str, str, int, int], Enum):
    """ABR image export presets: (stored id, label, pixel limit, WebP quality)."""

    ORIGINAL = ("original", "Original size", 0, 0)
    MEDIUM = ("medium", "Medium size", 2_000_000, EPUB_IMAGE_MEDIUM_WEBP_QUALITY)
    SMALL = ("small", "Small size", 1_000_000, EPUB_IMAGE_SMALL_WEBP_QUALITY)

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @property
    def max_pixels(self) -> int:
        return self.value[2]

    @property
    def webp_quality(self) -> int:
        return self.value[3]

    @staticmethod
    def get_default() -> EpubImageSize:
        return EpubImageSize.ORIGINAL

    @staticmethod
    def get_by_id(id: str | EpubImageSize) -> EpubImageSize | None:
        if isinstance(id, EpubImageSize):
            return id
        return next((item for item in EpubImageSize if item.id == id), None)


# ---

class RoomTone(tuple[str, float | None, str], Enum):
    """
    Constant low-level noise bed added under the whole output (concat and
    realtime playback; see sound/noise_bed.py).
    Value shape: (id, level_dbfs or None when off, label); `id` is the JSON
    serialization value. Levels are noise RMS relative to un-leveled speech
    (shifted by LoudnessLeveling.reference_offset_db when rendered).
    """

    OFF = ("off", None, "Off")
    LOW = ("low", -75.0, "Low")
    MEDIUM = ("medium", -70.0, "Medium")
    HIGH = ("high", -65.0, "High")

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def level_db(self) -> float | None:
        return self.value[1]

    @property
    def label(self) -> str:
        return self.value[2]

    @staticmethod
    def get_default() -> RoomTone:
        return RoomTone.OFF

    @staticmethod
    def get_by_id(id: str) -> RoomTone | None:
        for item in list(RoomTone):
            if id == item.id:
                return item
        return None

# ---

class RoomReverb(tuple[str, str | None, float | None, str], Enum):
    """
    Room reverb presets (concat, realtime playback and voice chat; see
    sound/room_reverb.py).
    Value shape: (id, room design key or None when off, DRR dB, label).
    `id` is the JSON serialization value. It names the room design and the
    direct-to-reverberant ratio (higher = drier), so labels can change freely.
    A saved id must always sound the same: retuning a preset means a new
    member (mapping the old id to it on load), not an edited one.
    """

    OFF = ("off", None, None, "Off")
    SMALL_DRR22 = ("small_drr22", "small", 22.0, "Small room, light")
    SMALL_DRR17 = ("small_drr17", "small", 17.0, "Small room, moderate")
    MEDIUM_DRR21 = ("medium_drr21", "medium", 21.0, "Larger room")

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def design(self) -> str | None:
        return self.value[1]

    @property
    def drr_db(self) -> float | None:
        return self.value[2]

    @property
    def label(self) -> str:
        return self.value[3]

    @staticmethod
    def get_default() -> RoomReverb:
        return RoomReverb.OFF

    @staticmethod
    def get_by_id(id: str) -> RoomReverb | None:
        for item in list(RoomReverb):
            if id == item.id:
                return item
        return None

# ---

class RoomReverbStereo(tuple[str, float, bool, str], Enum):
    """
    Stereo spread of the room reverb (concat, realtime playback and voice
    chat). Controls room reflections only, independently of voice positioning.
    No effect while `RoomReverb` is off; otherwise anything but
    MONO makes the export and the realtime and chat output streams stereo.
    Value shape: (id, width, spread_early, label). `id` is the JSON
    serialization value and, like `RoomReverb`'s, names the processing:
    width 0..1 (1 = the spread part fully decorrelated), and whether the early
    reflections are spread as well as the late tail.
    """

    MONO = ("mono", 0.0, False, "None")
    LATE_W100 = ("late_w100", 1.0, False, "Wide")
    ALL_W100 = ("all_w100", 1.0, True, "Wider")

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def width(self) -> float:
        return self.value[1]

    @property
    def spread_early(self) -> bool:
        return self.value[2]

    @property
    def label(self) -> str:
        return self.value[3]

    @property
    def is_stereo(self) -> bool:
        return self.width > 0

    @staticmethod
    def get_default() -> RoomReverbStereo:
        return RoomReverbStereo.MONO

    @staticmethod
    def get_by_id(id: str) -> RoomReverbStereo | None:
        for item in list(RoomReverbStereo):
            if id == item.id:
                return item
        return None

# ---

class SttVariant(tuple[str, str], Enum):
    """ Applies to both whisper implementations (faster-whisper and mlx-whisper) """

    LARGE_V3 = ("large-v3", "Reference accuracy")
    LARGE_V3_TURBO = ("large-v3-turbo", "Less memory, faster") # default
    DISABLED = ("disabled", "Skips validation step when generating audio, adds no extra memory")

    @staticmethod
    def get_default() -> SttVariant:
        return SttVariant.LARGE_V3_TURBO

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def description(self) -> str:
        return self.value[1]

    @staticmethod
    def get_by_id(id: str) -> SttVariant | None:
        for item in list(SttVariant):
            if id == item.id:
                return item
        return None

# ---

class SttConfig(tuple[str, str, str], Enum):
    """
    Preferred runtime configuration for STT backends that expose
    device/precision-style execution controls.

    Currently this is used by faster-whisper and ignored when mlx-whisper
    is active on Apple Silicon.
    """

    # Descriptions name int8 configs by their weight precision only; the
    # activation half of the compute type (_float32/_float16) shows in load logs.
    # Declaration order is the menu order (CPU, then CUDA by increasing precision).
    # Default preference (see `get_default`): CUDA int8, then CUDA float16, then CPU.

    # FYI: No CUDA int8_float32 config: it is the only CUDA type CTranslate2 supports on
    # compute capability 6.1 (Pascal, eg GTX 10xx), so those GPUs fall back to CPU.
    # Both offered CUDA types need compute capability >= 7.0.
    CPU_INT8FLOAT32 = ("cpu", "int8_float32", "CPU, int8")

    # int8 weights: ~1.3 GB VRAM vs >2.3 GB float16 for large-v3-turbo, with near-identical accuracy
    CUDA_INT8FLOAT16 = ("cuda", "int8_float16", "CUDA, int8")

    CUDA_FLOAT16 = ("cuda", "float16", "CUDA, float16 (full precision)")

    @property
    def device(self) -> str:
        return self.value[0]

    @property
    def status_label(self) -> str:
        """Short device label for status text; both CUDA precisions are spelled out."""
        if self == SttConfig.CUDA_INT8FLOAT16:
            return "cuda int8"
        if self == SttConfig.CUDA_FLOAT16:
            return "cuda float16"
        return self.device

    def is_available(self) -> bool:
        """Whether this config can run here; CUDA configs need CTranslate2 GPU support for their compute type."""
        if self.device != "cuda":
            return True
        from tts_audiobook_tool.system_support.gpu_caps_util import GpuCapsUtil
        return GpuCapsUtil.has_ctranslate2_gpu_compute_type(self.compute_type)

    def resolve_runtime(self) -> SttConfig:
        """The config faster-whisper actually runs: an unavailable CUDA config falls back to CPU."""
        return self if self.is_available() else SttConfig.CPU_INT8FLOAT32

    @property
    def compute_type(self) -> str:
        return self.value[1]

    @property
    def description(self) -> str:
        return self.value[2]

    @property
    def id(self) -> str:
        return self.device + "_" + self.compute_type

    @staticmethod
    def from_id(id: str) -> SttConfig | None:
        for item in list(SttConfig):
            if id == item.id:
                return item
        return None

    @staticmethod
    def get_default() -> SttConfig:
        """The best available config: int8 CUDA saves VRAM for the concurrently
        running TTS model, float16 CUDA covers GPUs without int8 support."""
        for config in (SttConfig.CUDA_INT8FLOAT16, SttConfig.CUDA_FLOAT16):
            if config.is_available():
                return config
        return SttConfig.CPU_INT8FLOAT32

class Strictness(tuple[str, int, str], Enum):

    LOW = ("low", 1, "Loose")
    MODERATE = ("moderate", 2, "Moderate")
    HIGH = ("high", 3, "Strict")
    INTOLERANT = ("intolerant", 4, "Intolerant")

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def level(self) -> int:
        return self.value[1]

    @property
    def label(self) -> str:
        return self.value[2]

    @staticmethod
    def get_by_id(id: str) -> Strictness | None:
        for item in list(Strictness):
            if id == item.id:
                return item
        return None

    @staticmethod
    def get_recommended_default(language_code: str) -> Strictness:
        if language_util.is_english(language_code):
            return Strictness.MODERATE
        else:
            return Strictness.LOW

# ---

@dataclass
class ReadinessIssue:
    """
    User-facing issue found while checking whether an action is ready to run.

    Convention:
    - Blockers are readiness issues that prevent a desired action from starting.
    - Warnings are non-blocking readiness issues or messages that may be shown
      before/around an action but do not prevent it.

    The same structure can represent either category. API names communicate the
    category, eg `get_generate_blockers()` versus `get_warning_issues()`.
    """

    # Very short noun phrase naming what is missing or invalid.
    # Eg, "voice clone", "microphone", "valid speaker id".
    short: str

    # Complete user-facing sentence explaining the issue.
    # Eg, "A voice clone sample is required".
    verbose: str

# ---

FILES_DESC = "Section markers define the start of new files."
METADATA_DESC = (
    "Section markers are used for M4B chapter metadata and player bookmark metadata.\n"
    "      Always outputs to a single file."
)

class SectionMarkerMode(tuple[str, str, str], Enum):

    FILES = ("files", "Split into files", FILES_DESC)
    BOOKMARKS = ("metadata", "Add metadata", METADATA_DESC)

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @property
    def description(self) -> str:
        return self.value[2]

    @staticmethod
    def get_by_id(id: str) -> SectionMarkerMode | None:
        for item in list(SectionMarkerMode):
            if id == item.id:
                return item
        return None

# ---

SS_SENTENCE_DESC = \
"""    Text is segmented by sentence. Produces predictable caesuras between sentences.
      Relatively short resulting word length may help some models maintain
      a more natural speaking pace."""

SS_SENTENCE_PLUS_DESC = \
"""    Text is segmented by sentence, but short sentences are joined to
      neighboring sentences within a paragraph. This is done to avoid very
      short prompts, which many TTS models tend to struggle with."""

SS_MULTI_DESC = \
"""    Within a paragraph, text is grouped by sentences up to \"max words per segment.\"
      May preserve better continuity of timbre between those sentences compared to
      single-sentence segmentation."""

SS_MAX_LEN_DESC = \
"""    Text is segmented by paragraph, and within each paragraph, segmented by
      \"max words per segment\" to the nearest sentence or phrase boundary.
      This maximizes text length per TTS generation."""

class SegmentationStrategy(tuple[str, str, str], Enum):

    SENTENCE = "sentence", "Sentence", SS_SENTENCE_DESC
    SENTENCE_PLUS = "normal", "Sentence+", SS_SENTENCE_PLUS_DESC
    MULTI_SENTENCE = "multi", "Multiple sentences", SS_MULTI_DESC
    MAX_LEN = "max_len", "Maximized word count", SS_MAX_LEN_DESC

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @property
    def description(self) -> str:
        return self.value[2]

    @staticmethod
    def from_id(s: str) -> SegmentationStrategy | None:
        for item in list(SegmentationStrategy):
            if s == item.id:
                return item
        return None

# ---

@dataclass
class BookSection:
    """
    Structural subdivision of a Book, such as an imported EPUB chapter or a plain-text
    section. Owns the phrase groups for that section plus an optional display title.
    """
    phrase_groups: list[PhraseGroup]
    title: str = ""


class BookSegmentationSettings(NamedTuple):
    """
    Records the segmentation-time inputs used to produce a Book's current phrase groups.
    Replaces the applied segmentation fields that previously lived directly on Project.
    """
    language_code: str = ""
    max_words_per_segment: int = 0
    strategy: SegmentationStrategy = SegmentationStrategy.SENTENCE_PLUS
    # Dialog was detected and isolated into groups of its own, which are
    # flagged with PhraseGroup.is_dialog
    dialog_segmentation: bool = False


@dataclass
class Book:
    """
    Canonical segmented text model for an audiobook. Used as TTS generation input,
    forced-alignment reference text, and ABR/player reader text source.
    """
    sections: list[BookSection]
    title: str = ""
    text_source_kind: str = ""
    audio_source_kind: str = ""
    segmentation_settings: BookSegmentationSettings = BookSegmentationSettings()
    flat_phrase_groups: list[PhraseGroup] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rebuild_flat_phrase_groups()

    def rebuild_flat_phrase_groups(self) -> None:
        result: list[PhraseGroup] = []
        for section in self.sections:
            result.extend(section.phrase_groups)
        self.flat_phrase_groups = result

    @property
    def phrase_groups(self) -> list[PhraseGroup]:
        return self.flat_phrase_groups

    def dialog_line_indices(self) -> list[int]:
        """Book-wide indices of the phrase groups flagged as dialog."""
        return [index for index, group in enumerate(self.flat_phrase_groups) if group.is_dialog]

    def section_start_indices(self) -> list[int]:
        result: list[int] = []
        index = 0
        for section in self.sections:
            result.append(index)
            index += len(section.phrase_groups)
        return result

    def section_ranges(self) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        index = 0
        for section in self.sections:
            end = index + len(section.phrase_groups)
            result.append((index, end))
            index = end
        return result

@dataclass
class ModelWarmUpResult:
    did_interrupt: bool = False
    error: str = ""

    @property
    def should_stop(self) -> bool:
        return self.did_interrupt or bool(self.error)

# ---

class ExportType(tuple[str, str, str], Enum):

    AAC = ("m4a", "AAC/M4B", ".m4b") # default
    FLAC = ("flac", "FLAC", ".flac")

    @property
    def id(self) -> str:
        return self.value[0]

    @property
    def label(self) -> str:
        return self.value[1]

    @property
    def suffix(self) -> str:
        return self.value[2]

    @staticmethod
    def get_by_id(id: str) -> ExportType | None:
        for item in list(ExportType):
            if id == item.id:
                return item
        return None

# ---

@dataclass
class Hint:

    # TODO: move Hint to app_types.py and rename rest as "hint_util.py" non-class module

    key: str
    heading: str
    text: str

    @staticmethod
    def make_using(source: Hint, value1: str, value2: str="") -> Hint:
        """ Does a string replace on the source Hint text using '%1' and optionally '%2' """
        text = source.text
        text = text.replace("%1", value1)
        text = text.replace("%2", value2)
        new_hint = replace(source, text=text)
        return new_hint

# ---

class SoundSegment(NamedTuple):
    """
    Contains the extracted data from the tags from a sound segment filename
    """

    # The pre-existing file_name from which the SoundSegment fields were extracted
    file_name: str

    # Zero-based index
    idx: int
    # Hash of the source text used to generate the sound file
    hash: str
    num_errors: int
    model: str
    voice: str

class DeviceType(Enum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"
