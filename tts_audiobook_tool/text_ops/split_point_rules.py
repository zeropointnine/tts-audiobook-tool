"""
Language heuristics for choosing where to split a phrase that exceeds the
word limit and has no punctuation to split at (see
PhraseSegmenter.long_phrase_to_phrases).

A split falls between a left word and a right word. It's better before a word
that starts a clause or a noun/prepositional phrase, and worse after a word
that needs the word following it (an article, a preposition, an auxiliary
verb, a conjunction...). Each supported language provides a SplitPointRules
of common, mostly unambiguous function words (split_points_en.py,
split_points_es.py). A word misread by its rules only makes a split slightly
worse; it never changes the text.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CLAUSE_STARTER_SCORE = 2.0
PHRASE_STARTER_SCORE = 1.0
BINDING_WORD_SCORE = -2.0

_EDGE_PUNCTUATION = "\"'“”‘’()[]{}«»—–-…*_.,;:!?¿¡"
_LEADING_NON_WORD = re.compile(r"\W*")


@dataclass(frozen=True)
class SplitPointRules:
    """
    One language's split-point heuristics. Words are lowercase, without edge
    punctuation, NFC normalized (see bare_word).
    """

    # A split right before one of these starts a clause: natural. These also
    # count as binding words, since a split right after one is awkward.
    clause_starters: frozenset[str]
    # A split right before one of these starts a noun or prepositional phrase: fine
    phrase_starters: frozenset[str]
    # A split right after one of these is awkward: it needs the next word
    binding_words: frozenset[str]
    # Characters that open a clause where they start a word (eg Spanish ¿ ¡)
    clause_marks: str = ""

    def score(self, left_word: str, right_word: str) -> float:
        """How natural a split between these adjacent words is; 0 is neutral."""
        left, right = bare_word(left_word), bare_word(right_word)
        score = 0.0
        if right in self.clause_starters or self._opens_clause(right_word):
            score += CLAUSE_STARTER_SCORE
        elif right in self.phrase_starters:
            score += PHRASE_STARTER_SCORE
        if left in self.binding_words or left in self.clause_starters:
            score += BINDING_WORD_SCORE
        return score

    def _opens_clause(self, word: str) -> bool:
        if not self.clause_marks:
            return False
        lead = _LEADING_NON_WORD.match(word.strip())
        return lead is not None and any(char in self.clause_marks for char in lead.group())


def bare_word(word: str) -> str:
    """Lowercase word without whitespace or edge punctuation; inner apostrophes stay."""
    word = unicodedata.normalize("NFC", word.strip().strip(_EDGE_PUNCTUATION))
    return word.replace("’", "'").lower()


def words(text: str) -> frozenset[str]:
    """Word set from whitespace-separated text, for the language modules."""
    return frozenset(text.split())
