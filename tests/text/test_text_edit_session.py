from tts_audiobook_tool.app_types import Book, BookSection
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.text_ops.text_edit_session import (
    PhraseGroupSplitPoint,
    TextEditSession,
)


def make_phrase_group(*texts: str, voice_index: int = 0) -> PhraseGroup:
    return PhraseGroup(
        [Phrase(text, Reason.SENTENCE) for text in texts],
        voice_index=voice_index,
    )


def make_book() -> Book:
    return Book(
        sections=[
            BookSection(
                title="One",
                phrase_groups=[make_phrase_group("A."), make_phrase_group("B.")],
            ),
            BookSection(
                title="Two",
                phrase_groups=[make_phrase_group("C."), make_phrase_group("D.")],
            ),
        ],
        title="Book title",
        text_source_kind="epub",
        audio_source_kind="generated",
    )


def test_session_is_detached_and_preserves_book_metadata() -> None:
    book = make_book()
    session = TextEditSession(book)

    session.sections[0].title = "Changed"
    session.phrase_groups[0].phrase_group.phrases[0].text = "Changed."

    assert book.sections[0].title == "One"
    assert book.phrase_groups[0].text == "A."
    staged_book = session.to_book()
    assert staged_book.title == book.title
    assert staged_book.text_source_kind == book.text_source_kind
    assert staged_book.audio_source_kind == book.audio_source_kind
    assert session.has_changes is True


def test_delete_ignores_unknown_ids_and_prunes_empty_sections() -> None:
    session = TextEditSession(make_book())
    ids = {item.item_id for item in session.sections[0].phrase_groups}

    result = session.delete_phrase_groups(ids | {999_999})

    assert result.changed is True
    assert result.earliest_affected_original_index == 0
    assert result.deleted_count == 2
    assert [section.title for section in session.sections] == ["Two"]
    assert [item.phrase_group.text for item in session.phrase_groups] == ["C.", "D."]


def test_delete_preserves_an_unrelated_preexisting_empty_section() -> None:
    book = make_book()
    book.sections.append(BookSection(title="Already empty", phrase_groups=[]))
    session = TextEditSession(book)

    result = session.delete_phrase_groups({session.phrase_groups[0].item_id})

    assert result.changed is True
    assert [section.title for section in session.sections] == [
        "One",
        "Two",
        "Already empty",
    ]


def test_delete_only_phrase_group_deletes_it_and_its_section() -> None:
    session = TextEditSession(
        Book(sections=[BookSection(phrase_groups=[make_phrase_group("Only.")])])
    )
    only_item = session.phrase_groups[0]

    result = session.delete_phrase_groups({only_item.item_id})

    assert result.changed is True
    assert result.deleted_count == 1
    assert result.focus_item_id is None
    assert session.sections == []
    assert session.phrase_groups == []
    assert session.has_changes is True


def test_delete_all_phrase_groups_deletes_all_owning_sections() -> None:
    session = TextEditSession(make_book())

    result = session.delete_phrase_groups(
        {phrase_group.item_id for phrase_group in session.phrase_groups}
    )

    assert result.changed is True
    assert result.earliest_affected_original_index == 0
    assert result.deleted_count == 4
    assert result.focus_item_id is None
    assert session.sections == []
    assert session.phrase_groups == []


def test_delete_section_deletes_its_phrase_groups_and_the_section() -> None:
    session = TextEditSession(make_book())
    section_item_id = session.sections[0].item_id

    result = session.delete_section(section_item_id)

    assert result.changed is True
    assert result.deleted_count == 2
    assert result.earliest_affected_original_index == 0
    assert [section.title for section in session.sections] == ["Two"]
    assert [item.phrase_group.text for item in session.phrase_groups] == ["C.", "D."]


def test_delete_section_can_delete_all_remaining_phrase_groups() -> None:
    session = TextEditSession(
        Book(
            sections=[
                BookSection(
                    title="Only text",
                    phrase_groups=[make_phrase_group("A."), make_phrase_group("B.")],
                ),
                BookSection(title="Empty", phrase_groups=[]),
            ]
        )
    )

    result = session.delete_section(session.sections[0].item_id)

    assert result.changed is True
    assert result.deleted_count == 2
    assert result.focus_item_id is None
    assert [section.title for section in session.sections] == ["Empty"]
    assert session.phrase_groups == []


def test_delete_empty_section_removes_it_without_a_deleted_line_count() -> None:
    session = TextEditSession(
        Book(
            sections=[
                BookSection(title="Text", phrase_groups=[make_phrase_group("A.")]),
                BookSection(title="Empty", phrase_groups=[]),
            ]
        )
    )

    result = session.delete_section(session.sections[1].item_id)

    assert result.changed is True
    assert result.deleted_count == 0
    assert [section.title for section in session.sections] == ["Text"]
    assert result.focus_item_id == session.phrase_groups[0].item_id


def test_split_at_phrase_boundary_preserves_voice_reason_and_lineage() -> None:
    source = make_phrase_group("First. ", "Second.", voice_index=3)
    session = TextEditSession(
        Book(sections=[BookSection(title="One", phrase_groups=[source])])
    )
    source_item = session.phrase_groups[0]

    result = session.split_phrase_group(
        source_item.item_id,
        PhraseGroupSplitPoint(phrase_boundary=1),
    )

    assert result.changed is True
    assert result.earliest_affected_original_index == 0
    assert [item.phrase_group.text for item in session.phrase_groups] == [
        "First. ",
        "Second.",
    ]
    assert [item.phrase_group.voice_index for item in session.phrase_groups] == [3, 3]
    assert [item.original_index for item in session.phrase_groups] == [0, 0]
    assert session.phrase_groups[0].phrase_group.last_reason == Reason.SENTENCE
    assert session.phrase_groups[1].phrase_group.last_reason == Reason.SENTENCE
    assert result.focus_item_id == session.phrase_groups[1].item_id


def test_split_rejects_endpoints_and_tracks_earliest_mutation() -> None:
    session = TextEditSession(
        Book(
            sections=[
                BookSection(
                    phrase_groups=[
                        make_phrase_group("A."),
                        make_phrase_group("B. ", "C."),
                        make_phrase_group("D. ", "E."),
                    ]
                )
            ]
        )
    )
    second, third = session.phrase_groups[1:]

    invalid = session.split_phrase_group(
        second.item_id,
        PhraseGroupSplitPoint(phrase_boundary=0),
    )
    assert invalid.changed is False

    session.split_phrase_group(third.item_id, PhraseGroupSplitPoint(1))
    session.split_phrase_group(second.item_id, PhraseGroupSplitPoint(1))

    assert session.earliest_affected_original_index == 1


def make_single_group_session(text: str = "Original.", voice_index: int = 0) -> TextEditSession:
    return TextEditSession(
        Book(
            sections=[
                BookSection(
                    phrase_groups=[make_phrase_group(text, voice_index=voice_index)]
                )
            ]
        )
    )


def test_update_recreates_phrases_canonically() -> None:
    session = make_single_group_session("Original.")
    item = session.phrase_groups[0]

    result = session.update_phrase_group_text(
        item.item_id, "Hello, world.", max_words=10, pysbd_lang="en"
    )

    assert result.changed is True
    group = session.phrase_groups[0].phrase_group
    assert [phrase.text for phrase in group.phrases] == ["Hello, ", "world."]
    assert [phrase.reason for phrase in group.phrases] == [
        Reason.PHRASE,
        Reason.SENTENCE,
    ]


def test_update_preserves_trailing_whitespace() -> None:
    session = make_single_group_session("Chapter one.\n\n")
    item = session.phrase_groups[0]

    result = session.update_phrase_group_text(
        item.item_id, "New text.", max_words=10, pysbd_lang="en"
    )

    assert result.changed is True
    assert session.phrase_groups[0].phrase_group.text == "New text.\n\n"


def test_update_strips_user_trailing_whitespace() -> None:
    session = make_single_group_session("Chapter one.\n\n")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "New text.\n\n\n", max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.text == "New text.\n\n"


def test_update_preserves_paragraph_reason() -> None:
    session = make_single_group_session("One.\n\n")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "Two.", max_words=10, pysbd_lang="en"
    )

    group = session.phrase_groups[0].phrase_group
    assert group.text == "Two.\n\n"
    assert group.last_reason == Reason.PARAGRAPH


def test_update_preserves_space_break_reason() -> None:
    session = make_single_group_session("One.\n\n\n")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "Two.", max_words=10, pysbd_lang="en"
    )

    group = session.phrase_groups[0].phrase_group
    assert group.text == "Two.\n\n\n"
    assert group.last_reason == Reason.SPACE_BREAK


def test_update_preserves_section_break_reason() -> None:
    session = TextEditSession(
        Book(
            sections=[
                BookSection(
                    phrase_groups=[
                        PhraseGroup([Phrase("End of chapter.", Reason.SECTION_BREAK)])
                    ]
                )
            ]
        )
    )
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "A revised ending", max_words=10, pysbd_lang="en"
    )

    group = session.phrase_groups[0].phrase_group
    assert group.text == "A revised ending"
    assert group.last_reason == Reason.SECTION_BREAK


def test_update_preserves_phrase_quote_end_reason() -> None:
    session = TextEditSession(
        Book(
            sections=[
                BookSection(
                    phrase_groups=[
                        PhraseGroup(
                            [Phrase('"Hello," ', Reason.PHRASE_QUOTE_END)],
                            voice_index=1,
                        )
                    ]
                )
            ]
        )
    )
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, '"Goodbye,"', max_words=10, pysbd_lang="en"
    )

    group = session.phrase_groups[0].phrase_group
    assert group.text == '"Goodbye," '
    assert group.last_reason == Reason.PHRASE_QUOTE_END


def test_update_recomputes_sentence_reason_when_terminal_punct_present() -> None:
    session = make_single_group_session("One.")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "Two!", max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.last_reason == Reason.SENTENCE


def test_update_uses_canonical_reason_when_ending_plain() -> None:
    session = make_single_group_session("One.")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "Two", max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.last_reason == Reason.SENTENCE


def test_update_uses_canonical_reason_at_terminal_comma() -> None:
    session = make_single_group_session("One.")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "Two,", max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.last_reason == Reason.SENTENCE


def test_update_sentence_reason_ignores_trailing_closing_quote() -> None:
    session = make_single_group_session("One.")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, 'He said "Two."', max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.last_reason == Reason.SENTENCE


def test_update_uses_canonical_multilingual_sentence_reasons() -> None:
    for text, language_code in [("هل هذا صحيح؟", "ar"), ("यह सही है।", "hi")]:
        session = make_single_group_session("Original.")
        item = session.phrase_groups[0]

        session.update_phrase_group_text(
            item.item_id, text, max_words=10, pysbd_lang=language_code
        )

        assert session.phrase_groups[0].phrase_group.last_reason == Reason.SENTENCE


def test_update_normalizes_whitespace_before_line_breaks() -> None:
    session = make_single_group_session("Original.")
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "First. \t\nSecond.", max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.text == "First.\nSecond."


def test_update_preserves_voice_index() -> None:
    session = make_single_group_session("Original.", voice_index=42)
    item = session.phrase_groups[0]

    session.update_phrase_group_text(
        item.item_id, "Modified", max_words=10, pysbd_lang="en"
    )

    assert session.phrase_groups[0].phrase_group.voice_index == 42


def test_split_and_update_preserve_dialog_flag() -> None:
    # A dialog line stays dialog when split or when its text is edited.
    source = PhraseGroup(
        [Phrase("“First. ", Reason.SENTENCE), Phrase("Second.”", Reason.SENTENCE)],
        is_dialog=True,
    )
    session = TextEditSession(Book(sections=[BookSection(phrase_groups=[source])]))
    session.split_phrase_group(session.phrase_groups[0].item_id, PhraseGroupSplitPoint(1))
    session.update_phrase_group_text(
        session.phrase_groups[1].item_id, "Changed.”", max_words=10, pysbd_lang="en"
    )

    assert [item.phrase_group.is_dialog for item in session.phrase_groups] == [True, True]


def test_split_keeps_images_at_their_text_position() -> None:
    # Images before the group lead the left part; images after it trail the
    # right part. Their image page ordinals go with them.
    source = make_phrase_group("First. ", "Second.")
    source.images_before = ["img-0001.jpg"]
    source.images_before_pages = [1]
    source.images_after = ["img-0002.jpg", "img-0003.jpg"]
    source.images_after_pages = [0, 1]
    session = TextEditSession(Book(sections=[BookSection(phrase_groups=[source])]))

    session.split_phrase_group(session.phrase_groups[0].item_id, PhraseGroupSplitPoint(1))

    left, right = (item.phrase_group for item in session.phrase_groups)
    assert (left.images_before, left.images_after) == (["img-0001.jpg"], [])
    assert (right.images_before, right.images_after) == ([], ["img-0002.jpg", "img-0003.jpg"])
    assert (left.image_pages("before"), right.image_pages("after")) == ([1], [0, 1])


def test_update_preserves_images() -> None:
    # Editing a line's text (eg fixing a typo) must not drop its illustrations.
    session = make_single_group_session("Original.")
    group = session.phrase_groups[0].phrase_group
    group.images_before = ["img-0001.jpg"]
    group.images_before_pages = [1]
    group.images_after = ["img-0002.jpg"]

    session.update_phrase_group_text(
        session.phrase_groups[0].item_id, "Modified.", max_words=10, pysbd_lang="en"
    )

    edited = session.phrase_groups[0].phrase_group
    assert edited.text == "Modified."
    assert edited.images_before == ["img-0001.jpg"]
    assert edited.images_after == ["img-0002.jpg"]
    assert (edited.image_pages("before"), edited.image_pages("after")) == ([1], [0])


def test_update_trailing_whitespace_only_change_is_noop() -> None:
    session = make_single_group_session("Hello.")
    item = session.phrase_groups[0]

    result = session.update_phrase_group_text(
        item.item_id, "Hello. ", max_words=10, pysbd_lang="en"
    )

    assert result.changed is False
    assert session.has_changes is False
    assert session.edited_original_indices == set()


def test_update_records_edit_indices_but_not_structural() -> None:
    session = TextEditSession(make_book())
    item = session.phrase_groups[1]

    session.update_phrase_group_text(
        item.item_id, "B changed.", max_words=10, pysbd_lang="en"
    )

    assert session.did_structural_change is False
    assert session.edited_original_indices == {item.original_index}
    assert session.earliest_affected_original_index == item.original_index


def test_update_ignores_unknown_item_id() -> None:
    session = make_single_group_session("Original.")

    result = session.update_phrase_group_text(
        999_999, "X", max_words=10, pysbd_lang="en"
    )

    assert result.changed is False
    assert session.has_changes is False


def test_delete_and_split_mark_structural_change() -> None:
    session = TextEditSession(make_book())
    assert session.did_structural_change is False

    session.delete_phrase_groups({session.phrase_groups[0].item_id})
    assert session.did_structural_change is True
