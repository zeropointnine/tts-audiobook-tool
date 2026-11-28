from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from tts_audiobook_tool.app_types import SegmentationStrategy


CHAT_NON_STREAMING_MAX_WORDS_PER_SEGMENT = 20
CHAT_STREAMING_MAX_WORDS_PER_SEGMENT = 40


class ChatInputMode(Enum):
    MIC_IMMEDIATE = "mic_immediate"
    MIC_ENTER = "mic_enter"
    TEXT = "text"

    @property
    def id(self) -> str:
        return self.value

    @staticmethod
    def from_id(s: str) -> ChatInputMode | None:
        for item in ChatInputMode:
            if s == item.id:
                return item
        return None


@dataclass(frozen=True)
class ChunkingConfig:
    language_code: str
    streaming_tts: bool = False
    strategy: SegmentationStrategy = SegmentationStrategy.SENTENCE_PLUS

    @property
    def max_words(self) -> int:
        return (
            CHAT_STREAMING_MAX_WORDS_PER_SEGMENT
            if self.streaming_tts
            else CHAT_NON_STREAMING_MAX_WORDS_PER_SEGMENT
        )


@dataclass(frozen=True)
class ResponseSnapshot:
    spoken_segments: tuple[tuple[str, int, int], ...] = ()
    # Index into spoken_segments of the segment whose audio is still being
    # generated (streaming TTS only: its audio plays while it's inferenced).
    # Its range grows as audio arrives, so its end is the tip of queued audio.
    inferencing_segment: int | None = None
    pending_sentences: tuple[str, ...] = ()
    render_buffer: str = "..."
    play_position_samples: int = 0
    # False before the first audio, during underruns, and while paused; the
    # position is then where playback stopped, not something being heard.
    playback_audible: bool = False
    playback_done: bool = False
    llm_content_received: bool = False
    interrupted: bool = False

    @property
    def text(self) -> str:
        parts = [text for text, _start, _end in self.spoken_segments]
        parts.extend(self.pending_sentences)
        if self.render_buffer and self.render_buffer not in ("...", "(thinking...)"):
            parts.append(self.render_buffer)
        return "".join(parts)


@dataclass(frozen=True)
class ResponseResult:
    text: str
    interrupted: bool = False
    error: str = ""

    @property
    def has_content(self) -> bool:
        return bool(self.text)
