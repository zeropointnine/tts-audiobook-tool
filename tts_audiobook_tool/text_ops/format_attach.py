"""
Attaches display formatting (`Phrase.fmt`) to already-segmented phrases.

Formatting is attached *after* segmentation instead of being threaded through
the segmenter, grouper and dialog segmenter: those stages only rearrange
whitespace, so the styles of a source text can be projected onto the
concatenated phrase text by aligning words. See docs-dev/text-formatting-layer.md
"""

from __future__ import annotations

import re

from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup
from tts_audiobook_tool.text_ops import text_format
from tts_audiobook_tool.text_ops.heading_end_detector import title_equals
from tts_audiobook_tool.text_ops.text_format import MaskAlignment, StyledText

_PARAGRAPH_BREAK_RE = re.compile(r"\n[^\S\n]*\n")
_WORD_RE = re.compile(r"\S+")


def mark_title_heading(text: str, styled: StyledText | None, title: str) -> StyledText | None:
    """
    Heading-styles a section's opening paragraph when it is the section's title
    (ignoring case and whitespace), for books that style headings as plain
    paragraphs (eg `<p class="chapter-title">`). The whole paragraph must match,
    so prose that merely begins with the title is unaffected. Line breaks
    within the paragraph (eg "Chapter 1:<br/>The Title") are allowed.

    `styled` is the section's source styles (None when unstyled), whose words
    match `text`. Returns the updated styles, or `styled` itself when nothing
    changes.
    """
    opening = _PARAGRAPH_BREAK_RE.split(text.lstrip(), maxsplit=1)[0]
    if not title_equals(opening, title):
        return styled
    words = opening.split()
    source = styled if styled is not None else StyledText.plain(text)
    matches = []
    for match in _WORD_RE.finditer(source.text):
        if len(matches) == len(words):
            break
        matches.append(match)
    if [match.group() for match in matches] != words:
        return styled
    masks = list(source.masks)
    for match in matches:
        for index in range(match.start(), match.end()):
            masks[index] |= text_format.HEADING
    return StyledText(source.text, masks)


def attach_formatting(phrases: list[Phrase], source: StyledText) -> MaskAlignment:
    """
    Sets `fmt` on every phrase from the styles of `source`, replacing any
    existing value (None where a phrase ends up unstyled). `phrases` should be
    one contiguous run of text, such as a section, whose words match `source`.
    """
    target = "".join(phrase.text for phrase in phrases)
    alignment = text_format.align_masks(source, target)
    offset = 0
    for phrase in phrases:
        length = len(phrase.text)
        phrase.fmt = text_format.render(phrase.text, alignment.masks[offset:offset + length])
        offset += length
    return alignment


def attach_formatting_to_groups(groups: list[PhraseGroup], source: StyledText) -> MaskAlignment:
    return attach_formatting(PhraseGroup.flatten_groups(groups), source)
