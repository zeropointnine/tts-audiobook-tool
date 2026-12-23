from __future__ import annotations
from enum import Enum
from functools import total_ordering

from tts_audiobook_tool.app_support import app_text
from tts_audiobook_tool.text_ops import text_format
from tts_audiobook_tool.util import *
from tts_audiobook_tool.constants import *

""" Phrase, PhraseGroup, and Reason classes"""

class Phrase:
    def __init__(self, text: str, reason: Reason, fmt: str | None = None):
        self._text = text
        self.reason = reason
        # Optional display-formatting markup of `text` (see text_ops/text_format.py
        # and docs-dev/text-formatting-layer.md). Opaque to the app: only carried
        # along into ABR metadata for the browser player. Never affects TTS.
        self.fmt = fmt
        self._words = app_text.get_words(self._text, vocalizable_only=False)
        self._presentable_text_memo: str | None = None

    def __eq__(self, other: Any):
        # `fmt` is display-only and deliberately excluded
        if not isinstance(other, Phrase):
            return NotImplemented
        return self._text == other._text and self.reason == other.reason

    def __str__(self):
        s = f"[Phrase] reason: {str(self.reason.json_value)}, text: {repr(self._text)}"
        return s

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            # Business rule: changing the text drops its formatting
            self.fmt = None
        self._text = value
        self._words = app_text.get_words(self._text, vocalizable_only=False)
        self._presentable_text_memo = None

    @property
    def presentable_text(self) -> str:
        """ Text in 'presentable' format for UI-related purposes """
        if self._presentable_text_memo is None:
            text = self.text.replace("\n", " ").replace("\r", " ")
            self._presentable_text_memo = app_text.massage_post_normalize(text)
        return self._presentable_text_memo

    @property
    def words(self) -> list[str]:
        """ Returns the words in the phrase (with all characters preserved) """
        return self._words

    @property
    def num_words(self) -> int:
        return len(self._words)

    def to_json_dict(self) -> dict:
        result = {
            "text": self.text,
            "reason": self.reason.json_value # Not currently used by reader
        }
        if self.fmt is not None:
            # Written only when set
            result["fmt"] = self.fmt
        return result

    @staticmethod
    def phrases_from_json_dicts(list_of_dicts: list[dict]) -> list[Phrase] | str:

        if not isinstance(list_of_dicts, list):
            return f"Expected phrase list. Value: {list_of_dicts}"
        if not list_of_dicts:
            return "Phrase list contains no phrases"

        result = []

        for item in list_of_dicts:

            if not isinstance(item, dict):
                return f"bad type: {item}"
            if not "text" in item:
                return f"missing required property: {item}"

            reason = Reason.from_json_value(item.get("reason"))
            text = item["text"]
            # Older imports merged ornamental separator lines (for example ◇)
            # into the preceding paragraph without promoting its reason. Repair
            # that boundary while loading so existing projects append the same
            # space-break effect as newly imported text. Text and group indices
            # remain unchanged, so generated segment identity is preserved.
            if (
                reason == Reason.PARAGRAPH
                and app_text.has_trailing_ornamental_line(text)
            ):
                reason = Reason.SPACE_BREAK
            # Stale or malformed formatting (eg, a hand-edited file) is dropped
            # silently rather than treated as a load error.
            fmt = item.get("fmt")
            if not text_format.is_valid_for(fmt, text):
                fmt = None
            phrase = Phrase(text=text, reason=reason, fmt=fmt)
            result.append(phrase)

        return result

class PhraseGroup:
    """
    Wraps a list of `Phrase` instances.
    This is the app's atomic unit of TTS text inference.

    Reason for this higher-level wrapper is that after TTS+STT,
    we can force-align the transcript with the PhraseGroup's constituent phrases.
    Ie, add 'phrase-level granularity' to the timing metadata.
    """

    def __init__(
            self,
            phrases: list[Phrase] | None = None,
            voice_index: int = 0,
            is_dialog: bool = False,
            images_before: list[str] | None = None,
            images_after: list[str] | None = None,
            images_before_pages: list[int] | None = None,
            images_after_pages: list[int] | None = None,
    ):
        self._presentable_text_memo: str | None = None
        self._presentable_text_lf_ansi_memo: str | None = None
        # Route through the property so memos are cleared on assignment
        self.phrases = phrases or []
        self.voice_index = voice_index
        # Whether the group is detected dialog (set by import-time dialog
        # segmentation, which isolates dialog into groups of its own).
        # Independent of voice_index. See docs-dev/dialog-segmentation.md
        self.is_dialog = is_dialog
        # Display-only image references (file names in the project's images
        # subdirectory), shown before/after the group's text in the browser
        # player. Never affect TTS or audio identity.
        # See docs-dev/epub-images.md
        self.images_before: list[str] = list(images_before or [])
        self.images_after: list[str] = list(images_after or [])
        # Image page ordinal of each images_before / images_after entry
        # (parallel lists): 0 = an image among the text; n >= 1 = an image of
        # image page n (a text-less EPUB document), which the browser player
        # shows outside the section's text, in one card per run of pages.
        # Entries with equal adjacent ordinals are one page. Empty = all 0.
        # Read through `image_pages()`, which treats a list that doesn't match
        # its image list as empty.
        self.images_before_pages: list[int] = list(images_before_pages or [])
        self.images_after_pages: list[int] = list(images_after_pages or [])

    def image_pages(self, position: str) -> list[int]:
        """
        The image page ordinal of each image of `position` ("before" or
        "after"), 0 for images among the text. See `images_before_pages`.
        """
        images, pages = (
            (self.images_before, self.images_before_pages)
            if position == "before"
            else (self.images_after, self.images_after_pages)
        )
        if len(pages) != len(images) or not all(PhraseGroup._is_page_ordinal(page) for page in pages):
            return [0] * len(images)
        return list(pages)

    @staticmethod
    def _is_page_ordinal(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    @property
    def phrases(self) -> list[Phrase]:
        return self._phrases

    @phrases.setter
    def phrases(self, value: list[Phrase]) -> None:
        self._phrases = value
        self.invalidate_presentable_memos()

    def invalidate_presentable_memos(self) -> None:
        """Clear memoized presentable-text results. Call after mutating the
        phrases list in place, or after mutating a member Phrase's text."""
        self._presentable_text_memo = None
        self._presentable_text_lf_ansi_memo = None

    @property
    def voice_index(self) -> int:
        return self.voice_index_value

    @voice_index.setter
    def voice_index(self, value: int) -> None:
        self.voice_index_value = value

    @property
    def num_words(self) -> int:
        count = 0
        for phrase in self.phrases:
            count += phrase.num_words
        return count

    @property
    def text(self) -> str:
        """
        Concatenated phrases text. Does not modify whitespace."""
        s = ""
        for phrase in self.phrases:
            s += phrase.text
        return s

    def spoken_text(self, language_code: str) -> str:
        """
        The text that is actually spoken by the TTS model, and so the text the
        spoken audio is validated against. This is `text` except where a
        content rule rewrites it for speech. The stored project text is never
        modified.

        Current rule: a group that is a single phrase of a bare Roman numeral
        (eg, a chapter heading line "XI") with a reason of PARAGRAPH or higher
        is spelled out ("Eleven"). Such a phrase is a standalone line, so it
        cannot be a numeral embedded in a sentence (eg, "Henry VIII").
        See docs-dev/roman-numeral-headings.md
        """
        text = self.text
        if len(self.phrases) != 1 or self.last_reason < Reason.PARAGRAPH:
            return text
        # Lazy: roman_heading pulls in num2words, which nothing else here needs.
        from tts_audiobook_tool.text_ops import roman_heading

        expanded = roman_heading.expand_bare_roman_numeral(text, language_code)
        return text if expanded is None else expanded

    @property
    def presentable_text(self) -> str:
        """ Text in 'presentable' format for UI-related purposes """
        if self._presentable_text_memo is None:
            text = ""
            for phrase in self.phrases:
                text += phrase.text + " "
            text = text.replace("\n", " ").replace("\r", " ")
            self._presentable_text_memo = app_text.massage_post_normalize(text)
        return self._presentable_text_memo

    @property
    def presentable_text_lf_ansi(self) -> str:
        """Return presentable text with line feeds shown as dim literal tokens."""
        if self._presentable_text_lf_ansi_memo is None:
            text = "".join(f"{phrase.text} " for phrase in self.phrases)
            text = text.replace("\r", " ")
            presentable_lines = [
                app_text.massage_post_normalize(line) for line in text.split("\n")
            ]
            newline_token = f"{COL_DIM}↵\N{NO-BREAK SPACE}{COL_DEFAULT}"
            self._presentable_text_lf_ansi_memo = newline_token.join(presentable_lines)
        return self._presentable_text_lf_ansi_memo

    @property
    def last_reason(self) -> Reason:
        return self.phrases[-1].reason if self.phrases else Reason.UNDEFINED

    @staticmethod
    def flatten_groups(groups: list[PhraseGroup]) -> list[Phrase]:
        phrases = []
        for group in groups:
            if group:
                phrases.extend(group.phrases)
        return phrases

    def as_flattened_phrase(self) -> Phrase:
        reason = self.phrases[-1].reason if self.phrases else Reason.UNDEFINED
        fmt = text_format.join([(phrase.text, phrase.fmt) for phrase in self.phrases])
        return Phrase(self.text, reason, fmt=fmt)

    def to_json_dict_list(self) -> list[dict]:
        return [phrase.to_json_dict() for phrase in self.phrases]

    def to_json_dict(self) -> dict:
        result: dict[str, Any] = {"voice_index": self.voice_index}
        if self.is_dialog:
            # Written only when set
            result["is_dialog"] = True
        # Written only when set
        if self.images_before:
            result["images_before"] = list(self.images_before)
        if self.images_after:
            result["images_after"] = list(self.images_after)
        for key, position in (("images_before_pages", "before"), ("images_after_pages", "after")):
            pages = self.image_pages(position)
            if any(pages):
                result[key] = pages
        result["phrases"] = self.to_json_dict_list()
        return result

    @staticmethod
    def phrase_groups_from_json_list(values: list[Any]) -> list[PhraseGroup] | str:
        if not isinstance(values, list):
            return f"Expected list of phrase groups. Value: {str(values)}"

        text_groups = []

        for group_index, value in enumerate(values):
            if isinstance(value, dict):
                if "phrases" not in value:
                    return f"Phrase group missing 'phrases': {value}"
                phrase_dicts = value["phrases"]
                raw_voice_index = value.get("voice_index", 0)
                # Earlier versions defaulted to -1 ("unassigned"), which always
                # meant the first voice; it and any other invalid value load as 0
                voice_index = (
                    raw_voice_index
                    if isinstance(raw_voice_index, int)
                    and not isinstance(raw_voice_index, bool)
                    and raw_voice_index >= 0
                    else 0
                )
                is_dialog = value.get("is_dialog", False) is True
                images_before = PhraseGroup._image_list_from_json(value.get("images_before"))
                images_after = PhraseGroup._image_list_from_json(value.get("images_after"))
                images_before_pages = PhraseGroup._image_pages_from_json(
                    value.get("images_before_pages"), value.get("images_before"), images_before
                )
                images_after_pages = PhraseGroup._image_pages_from_json(
                    value.get("images_after_pages"), value.get("images_after"), images_after
                )
            else:
                phrase_dicts = value
                voice_index = 0
                is_dialog = False
                images_before = []
                images_after = []
                images_before_pages = []
                images_after_pages = []

            if not isinstance(phrase_dicts, list):
                return f"Expected phrase list: {phrase_dicts}"
            if not phrase_dicts:
                # INTERNAL:
                # From November 2025 through August 2026, the phrase grouper could
                # emit an empty group when its first phrase already exceeded max_words.
                # One trigger was post-split merging of ornamental/non-vocalizable
                # lines, which could grow a phrase beyond the limit after splitting.
                #
                # An empty phrase group is fatal because project line indices are tied to
                # generated audio and metadata. Do not drop, merge, or synthesize content
                # here; those remediations can silently alter index identity or book text.
                return f"Phrase group {group_index + 1} contains no phrases"

            result = Phrase.phrases_from_json_dicts(phrase_dicts)
            if isinstance(result, str):
                err = result
                return err

            phrases = result
            group = PhraseGroup(
                phrases,
                voice_index=voice_index,
                is_dialog=is_dialog,
                images_before=images_before,
                images_after=images_after,
                images_before_pages=images_before_pages,
                images_after_pages=images_after_pages,
            )
            text_groups.append(group)

        return text_groups

    @staticmethod
    def _image_list_from_json(value: Any) -> list[str]:
        # Display-only data: malformed values are dropped rather than treated
        # as a load error
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, str) and item]

    @staticmethod
    def _image_pages_from_json(value: Any, raw_images: Any, images: list[str]) -> list[int]:
        # Display-only data: a malformed value, or one that no longer lines up
        # with its image list (malformed image entries were dropped), means
        # "all images among the text"
        if not isinstance(value, list) or not isinstance(raw_images, list) or len(raw_images) != len(images):
            return []
        if len(value) != len(images) or not all(PhraseGroup._is_page_ordinal(item) for item in value):
            return []
        return list(value)

    @staticmethod
    def phrase_groups_to_json_list(groups: list[PhraseGroup]) -> list[dict]:
        if not groups:
            return []
        result = []
        for group in groups:
            if group:
                result.append(group.to_json_dict())
        return result

    @staticmethod
    def get_max_num_words(groups: list[PhraseGroup]) -> int:
        value = 0
        for group in groups:
            for phrase in group.phrases:
                value = max(value, phrase.num_words)
        return value


@total_ordering
class Reason(tuple[int, str], Enum):
    """
    Describes the "semantic reason" why a piece of text has been segmented (at the end of the text).

    Value comparisons can be made between members directly or using the level property
    (eg, "reason1 < reason2" or "reason1.level < reason2.level")

    Values associated with reasons such as pause durations are defined separately.
    """

    # For back-compat and as fallback
    UNDEFINED = 0, "undefined"
    # The string has been split after an arbitrary word
    WORD = 1, "w"
    # The string ends at a close-quote and an attribution follows
    # (ie, "Hello," she said. - or "Some dialog," John said. for language
    # code "en") - almost no pause
    PHRASE_QUOTE_END = 2, "isqe"
    # The string has been split at a phrase (not to be confused with the class named "Phrase")
    PHRASE = 3, "is" # "is" - think "intra-sentence"
    # The string has been split at a sentence (which does not end in a paragraph break)
    SENTENCE = 4, "s"
    # The string has been split at a paragraph break (line feed)
    PARAGRAPH = 5, "p"
    # The string ends the section's opening paragraph, dynamically recognized
    # as a heading by comparison with that section's title.
    HEADING_END = 6, "h"
    # The string has been split at a paragraph break *plus* one or more blank lines.
    # Related publishing/typography terms for what this represents: "space break"; "scene break"; "dinkus"
    SPACE_BREAK = 7, "x"
    # The segment was the last text at the end of a section (eg, the end of an html section of an epub).
    # Think "page break" almost.
    SECTION_BREAK = 8, "xx"

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            return self.value[0] < other.value[0]
        return NotImplemented

    @property
    def level(self) -> int:
        return self.value[0]

    @property
    def json_value(self) -> str:
        return self.value[1]

    @classmethod
    def from_json_value(cls, value: str | None) -> Reason:
        if value is None:
            return Reason.UNDEFINED
        for member in cls:
            if member.json_value == value:
                return member
        return Reason.UNDEFINED
