import pytest

from tts_audiobook_tool.app_types.phrase import Phrase, Reason
from tts_audiobook_tool.text_ops.phrase_segmenter import PhraseSegmenter


def test_text_to_phrases_keeps_immediate_consecutive_sections() -> None:
    # Consecutive SPACE_BREAK reasons are preserved at segmentation time;
    # suppressing their break sound effects is handled at render time by
    # BreakEffectTracker, not by rewriting reasons.
    text = "Chapter 1\n\n\nThe Beginning\n\n\nProse starts here."

    result = PhraseSegmenter.text_to_phrases(text, 40, "en")

    assert result == [
        Phrase("Chapter 1\n\n\n", Reason.SPACE_BREAK),
        Phrase("The Beginning\n\n\n", Reason.SPACE_BREAK),
        Phrase("Prose starts here.", Reason.SENTENCE),
    ]


def test_text_to_phrases_keeps_non_consecutive_sections() -> None:
    text = "Chapter 1\n\n\nProse starts here.\n\nNext section\n\n\nMore prose."

    result = PhraseSegmenter.text_to_phrases(text, 40, "en")

    assert result == [
        Phrase("Chapter 1\n\n\n", Reason.SPACE_BREAK),
        Phrase("Prose starts here.\n\n", Reason.PARAGRAPH),
        Phrase("Next section\n\n\n", Reason.SPACE_BREAK),
        Phrase("More prose.", Reason.SENTENCE),
    ]


def test_text_to_phrases_promotes_merged_ornament_to_space_break() -> None:
    text = (
        "Take good care of Traitre in my absence.\n\n◇\n\n"
        "We discussed a few other topics."
    )

    result = PhraseSegmenter.text_to_phrases(text, 40, "en")

    assert result == [
        Phrase(
            "Take good care of Traitre in my absence.\n\n◇\n\n",
            Reason.SPACE_BREAK,
        ),
        Phrase("We discussed a few other topics.", Reason.SENTENCE),
    ]


@pytest.mark.parametrize("ornament", ["* * *", "***", "---", ". . .", "~", "◇", "•••"])
def test_text_to_phrases_promotes_punctuation_only_ornament(ornament: str) -> None:
    # ASCII-punctuation ornaments are folded into the preceding sentence string
    # during sentence segmentation (unlike symbols such as ◇, which survive as
    # their own phrase). Both kinds must yield a space break on fresh import,
    # matching the reason recovered when a saved project is loaded.
    text = f"He stared at her.\n\n{ornament}\n\nMorning came."

    result = PhraseSegmenter.text_to_phrases(text, 40, "en")

    assert result == [
        Phrase(f"He stared at her.\n\n{ornament}\n\n", Reason.SPACE_BREAK),
        Phrase("Morning came.", Reason.SENTENCE),
    ]


def test_text_to_phrases_keeps_paragraph_for_quoted_beat() -> None:
    # A quoted silent beat is folded the same way but is not an ornament.
    text = 'He stared at her.\n\n"..."\n\nShe said nothing.'

    result = PhraseSegmenter.text_to_phrases(text, 40, "en")

    assert result == [
        Phrase('He stared at her.\n\n"..."\n\n', Reason.PARAGRAPH),
        Phrase("She said nothing.", Reason.SENTENCE),
    ]


def test_merge_ornamental_lines_does_not_promote_quoted_beat() -> None:
    # A quoted silent beat (`"..."`) still folds backward, since it can't be a
    # TTS prompt by itself, but it is dialog rather than a scene break: the
    # merged phrase takes the beat's own paragraph boundary.
    phrases = [
        Phrase('"Well?"\n\n', Reason.PARAGRAPH),
        Phrase('"..."\n\n', Reason.PARAGRAPH),
        Phrase("He shrugged.\n\n", Reason.PARAGRAPH),
    ]

    result = PhraseSegmenter.merge_ornamental_lines(phrases)

    assert result == [
        Phrase('"Well?"\n\n"..."\n\n', Reason.PARAGRAPH),
        Phrase("He shrugged.\n\n", Reason.PARAGRAPH),
    ]


def test_text_to_phrases_merges_leading_ornament_into_first_content_phrase() -> None:
    # Regression: a leading ornamental line used to survive as its own
    # ornament-only phrase (and therefore an ornament-only first PhraseGroup
    # of a section). It must ride with the first content phrase instead.
    text = "✦\n\nThe chapter begins in earnest."

    result = PhraseSegmenter.text_to_phrases(text, 40, "en")

    assert result == [
        Phrase("✦\n\nThe chapter begins in earnest.", Reason.SENTENCE),
    ]


def test_merge_ornamental_lines_prepends_leading_ornaments_to_first_content_phrase() -> None:
    phrases = [
        Phrase("◇\n\n", Reason.PARAGRAPH),
        Phrase("* * *\n\n\n", Reason.SPACE_BREAK),
        Phrase("Content phrase.\n\n", Reason.PARAGRAPH),
    ]

    result = PhraseSegmenter.merge_ornamental_lines(phrases)

    assert result == [
        Phrase("◇\n\n* * *\n\n\nContent phrase.\n\n", Reason.PARAGRAPH),
    ]


def test_merge_ornamental_lines_keeps_phrases_when_no_content_exists() -> None:
    phrases = [
        Phrase("◇\n\n", Reason.PARAGRAPH),
        Phrase("◆ ◆ ◆\n\n", Reason.PARAGRAPH),
    ]

    result = PhraseSegmenter.merge_ornamental_lines(phrases)

    assert result == phrases


def test_text_to_phrases_smoke_tricky_inputs() -> None:
    # Robustness smoke test: ornamental separators, dangling punctuation, and
    # whitespace-only lines must segment without crashing or emitting blank
    # phrases. (Expected boundaries here are pysbd-version sensitive, so this
    # asserts shape, not exact output; the dedicated tests above pin behavior.)
    result = PhraseSegmenter.text_to_phrases(
        "And you can . . .\nWell?", 40, "en"
    )
    assert len(result) >= 1
    assert all(phrase.text.strip() for phrase in result)

    result = PhraseSegmenter.text_to_phrases(SAMPLE1, 40, "en")

    assert len(result) >= 1
    assert all(phrase.text.strip() for phrase in result)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Hello", ["Hello"]),
        ("An item. Another item. Third",
         ["An item. ", "Another item. ", "Third"]),
        ("A paragraph\nAnother paragraph\nThird item",
         ["A paragraph\n", "Another paragraph\n", "Third item"]),
        ("Simple example. Hello. Ends with ellipsis... Item",
         ["Simple example. ", "Hello. ", "Ends with ellipsis... ", "Item"]),
        ("Dangling word test ... Hello.",
         ["Dangling word test ... ", "Hello."]),
        ("Non-vocalizable word after paragraph.\n* * *\nHello.",
         ["Non-vocalizable word after paragraph.\n* * *\n", "Hello."]),
        ("Non-vocalizable word after paragraph ...\n* * *\nHello.",
         ["Non-vocalizable word after paragraph ...\n* * *\n", "Hello."]),
    ],
)
def test_string_to_sentence_strings(source: str, expected: list[str]) -> None:
    assert PhraseSegmenter.string_to_sentence_strings(source, "en") == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('"One. Two."', ['"One. ', 'Two."']),
        (
            'He said, "One. Two." Then left.',
            ['He said, "One. ', 'Two." ', 'Then left.'],
        ),
        (
            '"One? Two!" she said.',
            ['"One? ', 'Two!" she said.'],
        ),
        ('"One." "Two."', ['"One." ', '"Two."']),
        (
            '“Outer one. ‘Inner one. Inner two.’ Outer two.”',
            ['“Outer one. ', '‘Inner one. ', 'Inner two.’ ', 'Outer two.”'],
        ),
        ('«One. Two.» Next.', ['«One. ', 'Two.» ', 'Next.']),
        ('「One。 Two。」 Next.', ['「One。 ', 'Two。」 ', 'Next.']),
        ("'One. Two.' Next.", ["'One. ", "Two.' ", 'Next.']),
        ("It's Bob's book. Next.", ["It's Bob's book. ", 'Next.']),
        (
            'He typed " without closing, then "Hello." Afterwards.',
            ['He typed " without closing, then "Hello." ', 'Afterwards.'],
        ),
        ('  "One. Two."  ', ['  "One. ', 'Two."  ']),
        ('And you can . . .\nYes?', ['And you can . . .\n', 'Yes?']),
    ],
)
def test_quote_aware_sentence_segmentation_preserves_source(
    source: str,
    expected: list[str],
) -> None:
    result = PhraseSegmenter.string_to_sentence_strings(source, "en")

    assert result == expected
    assert "".join(result) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("If this, then that.", ["If this, ", "then that."]),
        ("The reason: Because", ["The reason: ", "Because"]),
        ("The reason: Because... \n", ["The reason: ", "Because... \n"]),
        ("They liked it; I didn't", ["They liked it; ", "I didn't"]),
        ('I was like, "Yo"', ['I was like, ', '"Yo"']),
        ('"Alright then," she said.', ['"Alright then," ', "she said."]),
        ("“Alright then,” she said.", ["“Alright then,” ", "she said."]),
        ("Is it Steins;Gate or Re:Zero?", ["Is it Steins;Gate or Re:Zero?"]),
        ("Malformed,,,:::;;; text", ["Malformed,,,:::;;; ", "text"]),
        ("Malformed,,,:::;;;text", ["Malformed,,,:::;;;text"]),
        ("", []),
        ("   ", ["   "]),
        ("Wait, ", ["Wait, "]),
        ("Alpha, ; Beta", ["Alpha, ; ", "Beta"]),
        ('He answered "yes" and left.', ['He answered "yes" ', "and left."]),
        ("He answered ”yes” and left.", ["He answered ”yes” ", "and left."]),
        ("First–second", ["First–", "second"]),
        ("First – second", ["First – ", "second"]),
        ("First—second", ["First—", "second"]),
        ("First — second", ["First — ", "second"]),
        # Double normal dash is a phrase break when bounded by
        # vocalizable ("content") characters, with optional
        # whitespace on either side of the dash pair
        ("Hello--what are you doing?", ["Hello--", "what are you doing?"]),
        ("Hello -- what are you doing?", ["Hello -- ", "what are you doing?"]),
        ("Hello-- what are you doing?", ["Hello-- ", "what are you doing?"]),
        ("Hello --what are you doing?", ["Hello --", "what are you doing?"]),
        ("Numbers 3--4 work", ["Numbers 3--", "4 work"]),
        # Not breaks: single dash, longer dash run, missing content bounds
        ("A well-known fact", ["A well-known fact"]),
        ("Wait---triple stays whole", ["Wait---triple stays whole"]),
        ("Ends with--", ["Ends with--"]),
        ("--Starts with", ["--Starts with"]),
        # The double dash is not a break here, but the ellipsis is.
        ("Punct...--;;bounded", ["Punct...", "--;;bounded"]),
        # Ellipses become phrase breaks when vocalizable content exists on
        # both sides. Literal spaces, but not other whitespace, may separate
        # three or more dots.
        ("One... two", ["One... ", "two"]),
        ("One..... two", ["One..... ", "two"]),
        ("One… two", ["One… ", "two"]),
        ("One…… two", ["One…… ", "two"]),
        ("One. . . two", ["One. . . ", "two"]),
        ("One.  .   .    . two", ["One.  .   .    . ", "two"]),
        ("... One", ["... One"]),
        ("One...", ["One..."]),
        ("...", ["..."]),
        ("One.\t.\t. two", ["One.\t.\t. two"]),
        ("One.\n.\n. two", ["One.\n.\n. two"]),
        ("One... “Two”", ["One... ", "“Two”"]),
    ],
)
def test_sentence_to_phrases(source: str, expected: list[str]) -> None:
    result = PhraseSegmenter.sentence_string_to_phrase_strings(source, "en")

    assert result == expected
    assert "".join(result) == source


def test_text_to_phrases_double_dash_break() -> None:
    result = PhraseSegmenter.text_to_phrases("Hello--what are you doing?", 40, "en")

    assert result == [
        Phrase("Hello--", Reason.PHRASE),
        Phrase("what are you doing?", Reason.SENTENCE),
    ]


def test_text_to_phrases_ellipsis_break() -> None:
    result = PhraseSegmenter.text_to_phrases("One... two", 40, "en")

    assert result == [
        Phrase("One... ", Reason.PHRASE),
        Phrase("two", Reason.SENTENCE),
    ]


SAMPLE1 = """
Paragraph followed by multiple empty lines.


Paragraph followed by multiple whitespace-only lines.
  
  
Paragraph followed by empty lines plus ornamental separator line a.

•••

Paragraph followed by empty lines plus ornamental separator line b.

◆ ◆ ◆

Paragraph followed by single ornamental separator line.
~
End

Phrase, followed by multiple ornamental separator lines, sanity check
============
◆◆◆
End
"""

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "because I have to keep the rhythm steady and the breath natural while the words"
            " keep piling up one after another without a place to stop. ",
            [
                "because I have to keep the rhythm steady and the breath natural ",
                "while the words keep piling up one after another without a place to stop. ",
            ],
            id="before-conjunction",
        ),
        pytest.param(
            "The first thing I would say is that long sentences are actually a bit of a workout"
            " for a voice like mine, ",
            [
                "The first thing I would say is that long sentences are actually ",
                "a bit of a workout for a voice like mine, ",
            ],
            id="not-after-auxiliary",
        ),
    ],
)
def test_english_long_phrase_split_moves_to_a_natural_point(text, expected) -> None:
    # The even word-count split (after "while", after "are") moves one word
    # to a better place: before a conjunction, or before an article instead
    # of after an auxiliary verb.
    result = PhraseSegmenter.text_to_phrases(text, 20, "en")

    assert [phrase.text for phrase in result] == expected
    assert [phrase.reason for phrase in result[:-1]] == [Reason.WORD] * (len(expected) - 1)


def test_long_phrase_split_shift_never_exceeds_word_limit() -> None:
    # 40 words at a 20-word limit can only split 20/20, so the clause
    # starters one word either side of the middle can't be used.
    words = [f"word{i}" for i in range(40)]
    words[19] = words[21] = "and"
    text = " ".join(words) + "."

    result = PhraseSegmenter.text_to_phrases(text, 20, "en")

    assert [phrase.num_words for phrase in result] == [20, 20]


def test_long_phrase_split_is_even_for_other_languages() -> None:
    # The word lists are English; other languages keep the even split.
    text = ("because I have to keep the rhythm steady and the breath natural while the words"
            " keep piling up one after another without a place to stop.")

    result = PhraseSegmenter.text_to_phrases(text, 20, "de")

    assert [phrase.num_words for phrase in result] == [13, 13]


@pytest.mark.parametrize("max_words", [5, 7, 10, 20])
def test_shifted_long_phrase_splits_preserve_text_and_limits(max_words) -> None:
    # Whatever the shifts, slices cover the text exactly, in the fewest
    # slices, each within the limit.
    text = ("and so the old man walked to the edge of the water because he had always"
            " wanted to see the boats come in while the light was going down over the hills")
    words = text.split()

    result = PhraseSegmenter.text_to_phrases(text, max_words, "en")

    assert "".join(phrase.text for phrase in result) == text
    assert len(result) == -(-len(words) // max_words)
    assert all(1 <= phrase.num_words <= max_words for phrase in result)


def test_english_split_score_normalizes_words() -> None:
    from tts_audiobook_tool.text_ops.split_points_en import RULES

    # Case, surrounding punctuation, and curly apostrophes don't matter
    assert RULES.score("The ", "word ") == RULES.score("“the ", "word ") < 0
    assert RULES.score("don’t ", "know ") < 0
    assert RULES.score("natural ", "While ") > 0
    assert RULES.score("natural ", "word ") == 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "Siempre pensé que la vida en el campo sería más tranquila que en la ciudad"
            " pero me equivoqué porque aquí nunca falta trabajo.",
            [
                "Siempre pensé que la vida en el campo sería más tranquila ",
                "que en la ciudad pero me equivoqué porque aquí nunca falta trabajo.",
            ],
            id="before-que",
        ),
        pytest.param(
            "Mi abuela me contaba historias de cuando era niña y vivía en un pueblo pequeño"
            " al lado del río donde todos se conocían.",
            [
                "Mi abuela me contaba historias de cuando era niña y vivía ",
                "en un pueblo pequeño al lado del río donde todos se conocían.",
            ],
            id="not-after-preposition",
        ),
        pytest.param(
            "Me pregunto muchas veces qué habría pasado si hubiera aceptado de verdad aquel"
            " trabajo ¿te acuerdas de lo que me dijiste aquella noche en la playa?",
            [
                "Me pregunto muchas veces qué habría pasado si hubiera aceptado de verdad aquel trabajo ",
                "¿te acuerdas de lo que me dijiste aquella noche en la playa?",
            ],
            id="before-inverted-question-mark",
        ),
    ],
)
def test_spanish_long_phrase_split_moves_to_a_natural_point(text, expected) -> None:
    # Spanish has its own rules: "que" and prepositions start phrases, a split
    # after a preposition or determiner is awkward, and ¿ opens a clause.
    for language_code in ("es", "es-MX"):
        result = PhraseSegmenter.text_to_phrases(text, 20, language_code)

        assert [phrase.text for phrase in result] == expected


def test_spanish_split_score_tells_accented_function_words_apart() -> None:
    # "el" (the) needs its noun; "él" (he, him) often ends a phrase ("para él")
    from tts_audiobook_tool.text_ops.split_points_es import RULES

    assert RULES.score("el ", "camino ") < 0
    assert RULES.score("él ", "camino ") == 0
    assert RULES.score("trabajo ", "“¡Vamos ") > 0  # ¡ opens a clause, even after a quote
    assert RULES.score("trabajo ", "vamos ") == 0

