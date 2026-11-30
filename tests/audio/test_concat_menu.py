import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest

from tts_audiobook_tool.app_types import Book, BookSection, EpubImageSize
from tts_audiobook_tool.app_types import (
    ExportType,
    HighShelfEq,
    MinSegmentSentenceSilence,
    NormalizationType,
    RoomReverb,
    RoomReverbStereo,
    RoomTone,
    SectionMarkerMode,
)
from tts_audiobook_tool.constants import COL_ACCENT, PROJECT_IMAGES_SUBDIR, PROJECT_JSON_FILE_NAME, PROJECT_TEXT_EPUB_FILE_NAME
from tts_audiobook_tool.app_types.phrase import Phrase, PhraseGroup, Reason
from tts_audiobook_tool.app_types.voice import Voice
from tts_audiobook_tool.menus import concat_menu
from tts_audiobook_tool.menus.concat_menu import ConcatMenu
from tts_audiobook_tool.menus.menu_util import get_string_from
from tts_audiobook_tool.text_util import strip_ansi_codes
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.reason_pauses import ReasonPauseTypes
from tts_audiobook_tool.sound.lava_sr_util import LavaSrUtil
from tts_audiobook_tool.state import State


def make_phrase_group(text: str) -> PhraseGroup:
    return PhraseGroup([Phrase(text, Reason.SENTENCE)])


# ---------------------------------------------------------------------------
# Output indices dialog
# ---------------------------------------------------------------------------


def test_ask_output_indices_empty_input_cancels() -> None:
    infos = [
        SimpleNamespace(output_index=0, num_files_exist=1),
        SimpleNamespace(output_index=1, num_files_exist=0),
    ]

    with patch.object(concat_menu.ask, "ask_input", return_value=""), patch.object(
        concat_menu, "printt"
    ), patch.object(concat_menu, "print_feedback") as print_feedback:
        result = concat_menu.ask_output_indices(infos)  # type: ignore[arg-type]

    assert result is None
    print_feedback.assert_not_called()


@pytest.mark.parametrize(
    ("inp", "expected"),
    [
        # Input is returned post-processed as a canonical range string
        ("4,1, 3", ([0, 2, 3], "1, 3-4")),
        ("2-4", ([1, 2, 3], "2-4")),
        # Files without audio (file 2) are skipped, but kept in the saved range string
        ("1-3", ([0, 2], "1-3")),
        ("all", ([0, 2, 3], "all")),
        # Out-of-range values are dropped (and range ends clamped) rather than rejected
        ("1, 9", ([0], "1")),
        ("3-99", ([2, 3], "3-4")),
    ],
)
def test_ask_output_indices_returns_normalized_range_string(inp, expected) -> None:
    infos = [
        SimpleNamespace(output_index=0, num_files_exist=1),
        SimpleNamespace(output_index=1, num_files_exist=1 if inp == "2-4" else 0),
        SimpleNamespace(output_index=2, num_files_exist=1),
        SimpleNamespace(output_index=3, num_files_exist=1),
    ]

    # Pin the dev-only bypass off; otherwise TTS_AUDIOBOOK_TOOL_DEV would keep audio-less files.
    with patch.object(concat_menu.ask, "ask_input", return_value=inp) as ask_input, \
            patch.object(concat_menu, "printt"), \
            patch.object(concat_menu, "ALLOW_CONCAT_WITHOUT_AUDIO", False):
        result = concat_menu.ask_output_indices(infos, prefill="2")  # type: ignore[arg-type]

    assert result == expected
    ask_input.assert_called_once_with(prefill="2")


@pytest.mark.parametrize("inp", ["2", "9", "bad", "1, x"])
def test_ask_output_indices_errors_when_nothing_usable_selected(inp) -> None:
    # Syntax errors block, as does a selection with no audio at all
    # (including one made up only of out-of-range values)
    infos = [
        SimpleNamespace(output_index=0, num_files_exist=1),
        SimpleNamespace(output_index=1, num_files_exist=0),
    ]

    with patch.object(concat_menu.ask, "ask_input", return_value=inp), \
            patch.object(concat_menu.ask, "ask_error") as ask_error, \
            patch.object(concat_menu, "printt"), \
            patch.object(concat_menu, "ALLOW_CONCAT_WITHOUT_AUDIO", False):
        result = concat_menu.ask_output_indices(infos)  # type: ignore[arg-type]

    assert result is None
    ask_error.assert_called_once()


def make_files_mode_project(num_lines: int, markers: set[int]) -> Project:
    return Project.model_validate({
        "phrase_groups": [make_phrase_group(f"Line {i}.") for i in range(num_lines)],
        "markers": sorted(markers),
        "chapter_mode": SectionMarkerMode.FILES.id,
    })


def test_concat_files_range_string_invalidates_when_marker_count_changes() -> None:
    # Moving boundaries preserves file numbering; adding one clears it for good.
    project = make_files_mode_project(6, {2, 4})
    with patch.object(Project, "save", return_value="") as save:
        concat_menu.ProjectUtil.persist_concat_files_range_string(project, "1, 3")
        concat_menu.ProjectUtil.persist_concat_files_range_string(project, "1, 3")
    save.assert_called_once()
    assert concat_menu.ProjectUtil.get_concat_files_range_string(project) == "1, 3"

    project.markers = {2, 5}
    assert concat_menu.ProjectUtil.get_concat_files_range_string(project) == "1, 3"
    project.phrase_groups = project.phrase_groups[:5]
    assert concat_menu.ProjectUtil.get_concat_files_range_string(project) == "1, 3"

    project.markers = {1, 2, 4}
    assert project.create_files == ""
    project.markers = {2, 4}
    assert concat_menu.ProjectUtil.get_concat_files_range_string(project) == ""


@pytest.mark.parametrize("confirmed", [False, True])
def test_ask_output_indices_and_make_prefills_and_persists_file_numbers(confirmed: bool) -> None:
    # Only a confirmed selection replaces the previously saved prefill.
    project = make_files_mode_project(6, {2, 4})
    project.create_files = "2"
    project._sound_segments = SimpleNamespace(num_generated=lambda: 6)
    state = cast(State, SimpleNamespace(project=project, prefs=SimpleNamespace(project_dir="/tmp")))
    infos = [concat_menu.OutputRangeInfo(i, i * 2, i * 2 + 1, {i * 2: "a.wav"}) for i in range(3)]

    with patch.object(concat_menu.OutputRangeInfo, "make_output_range_infos", return_value=infos), \
            patch.object(concat_menu.MenuUtil, "print_screen_heading"), \
            patch.object(concat_menu, "printt"), \
            patch.object(concat_menu, "print_accent_separator"), \
            patch.object(concat_menu.ask, "ask_input", return_value="3, 1") as ask_input, \
            patch.object(concat_menu.ask, "ask_confirm", return_value=confirmed), \
            patch.object(concat_menu.ConcatUtil, "make_files") as make_files, \
            patch.object(Project, "save", return_value="") as save:
        concat_menu.ask_output_indices_and_make(state)

    ask_input.assert_called_once_with(prefill="2")
    assert save.call_count == int(confirmed)
    assert make_files.call_count == int(confirmed)
    expected = "1, 3" if confirmed else "2"
    assert project.create_files == expected
    assert concat_menu.ProjectUtil.get_concat_files_range_string(project) == expected


def test_start_shows_split_file_list_before_file_number_prompt() -> None:
    # Start renders the same range/progress description as Create, before input.
    state = cast(State, SimpleNamespace(
        project=SimpleNamespace(
            export_type=ExportType.AAC,
            chapter_mode=SectionMarkerMode.FILES,
            markers=[9],
            phrase_groups=[None] * 6947,
            create_files="",
            sound_segments=SimpleNamespace(num_generated=lambda: 1021),
        ),
        prefs=SimpleNamespace(project_dir="/tmp"),
    ))
    infos = [
        concat_menu.OutputRangeInfo(0, 0, 8, {}),
        concat_menu.OutputRangeInfo(1, 9, 6946, dict.fromkeys(range(9, 1030), "audio.wav")),
    ]
    events: list[str] = []

    def record_print(value: str = "") -> None:
        events.append(strip_ansi_codes(value))

    with patch.object(
        concat_menu.OutputRangeInfo, "make_output_range_infos", return_value=infos
    ), patch.object(
        concat_menu.MenuUtil, "print_heading",
        side_effect=lambda *_args, **_kwargs: events.append("Start"),
    ), patch(
        "tts_audiobook_tool.menus.menu_util.printt", side_effect=record_print
    ), patch.object(
        concat_menu, "printt", side_effect=record_print
    ), patch.object(
        concat_menu.ask, "ask_input", return_value=""
    ), patch.object(concat_menu.ConcatUtil, "make_files") as make_files:
        expected_description = strip_ansi_codes(concat_menu.make_full_output_files_subheading(state))
        concat_menu.ask_output_indices_and_make(state)

    assert expected_description == (
        "▸ File 1: lines 1 to 9 (0/9 generated)\n"
        "▸ File 2: lines 10 to 6947 (1021/6938 generated)"
    )
    assert events == [
        "Start",
        expected_description,
        "",
        "Enter file numbers to create:",
        '(For example: "1, 2, 4" or  "2-5", or "all")',
    ]
    make_files.assert_not_called()


def plain_option_lines(state: State) -> list[str]:
    return [strip_ansi_codes(line) for line in concat_menu.make_enabled_option_confirmation_lines(state)]


def test_enabled_option_confirmation_lines_only_include_enabled_options() -> None:
    project = Project.model_validate({})
    project.normalization_type = NormalizationType.STRONGER
    project.use_upsampler = True
    project.use_break_sound_effect = True
    project.high_shelf = HighShelfEq.MODERATE.id
    state = cast(State, SimpleNamespace(project=project))

    assert plain_option_lines(state) == [
        "  - Section break sound effects: True",
        f"  - Loudness: {NormalizationType.STRONGER.value.label}",
        "  - Generative upsampling: True",
        "  - Treble EQ: Moderate",
        "  - Channel output: Mono",
    ]

    project.room_tone = RoomTone.MEDIUM
    # Room reverb is per voice; voice 0's is the one applied
    project.voice_references = [Voice("v.flac", room_reverb=RoomReverb.MEDIUM_DRR21)]
    project.room_reverb_stereo = RoomReverbStereo.LATE_W100
    project.limit_silence_gaps = True
    project.limit_silence_gaps_duration = 1.0
    project.min_segment_sentence_silence = MinSegmentSentenceSilence.ENABLED
    project.high_shelf = HighShelfEq.DISABLED.id
    project.normalization_type = NormalizationType.DEFAULT
    project.reason_pauses = ReasonPauseTypes.SHORTER.value
    # Same order as the menu: options, then post-processing
    assert plain_option_lines(state) == [
        "  - Pauses between segments: shorter",
        "  - Maximum silence inside segments: True 1.00s",
        "  - Minimum sentence silence inside segments: True",
        "  - Section break sound effects: True",
        f"  - Loudness: {NormalizationType.DEFAULT.value.label}",
        "  - Generative upsampling: True",
        "  - Room reverb: Larger room",
        "  - Room reverb stereo effect: Wide",
        "  - Room tone: Medium",
        "  - Channel output: Stereo",
    ]
    project.room_tone = RoomTone.OFF
    project.voice_references = []
    project.reason_pauses = ReasonPauseTypes.NORMAL.value
    project.min_segment_sentence_silence = MinSegmentSentenceSilence.DISABLED
    project.limit_silence_gaps = False
    project.high_shelf = HighShelfEq.MODERATE.id

    assert plain_option_lines(state)[1] == (
        f"  - Loudness: {NormalizationType.DEFAULT.value.label}"
    )

    project.high_shelf = HighShelfEq.STRONGER.id
    assert plain_option_lines(state)[-2:] == [
        "  - Treble EQ: Stronger", "  - Channel output: Mono",
    ]

    project.limit_silence_gaps = True
    project.limit_silence_gaps_duration = 0.35
    assert plain_option_lines(state)[0] == (
        "  - Maximum silence inside segments: True 0.35s"
    )

    project.use_upsampler = False
    project.use_break_sound_effect = False
    project.high_shelf = HighShelfEq.DISABLED.id
    project.limit_silence_gaps = False

    # Loudness leveling is always applied, so it is always listed
    assert plain_option_lines(state) == [
        f"  - Loudness: {NormalizationType.DEFAULT.value.label}", "  - Channel output: Mono",
    ]
    loudness_line = f"  - Loudness: {NormalizationType.DEFAULT.value.label}"

    # The confirmation reflects the shared channel policy, not voice counts.
    with patch.object(concat_menu.VoiceSpatialPolicy, "from_project", return_value=SimpleNamespace(
        requested_channels=2, room_reverb_summary=RoomReverb.OFF, stereo_position_summary=0.0,
        volume_summary=100,
    )):
        assert plain_option_lines(state) == [loudness_line, "  - Channel output: Stereo"]

    # Stereo position, listed before room reverb (same order as the voice sample submenu)
    # Volume between them, also as in the submenu
    project.voice_references = [Voice("a.flac", pan=-0.3, room_reverb=RoomReverb.SMALL_DRR22, volume=70)]
    assert plain_option_lines(state) == [
        loudness_line,
        "  - Stereo position: Left 30",
        "  - Volume: 70%",
        "  - Room reverb: Small room, light",
        "  - Room reverb stereo effect: Wide",
        "  - Channel output: Stereo",
    ]
    project.voice_references = [Voice("a.flac", pan=-0.3), Voice("b.flac")]
    assert plain_option_lines(state) == [
        loudness_line, "  - Stereo position: Varies by voice", "  - Channel output: Stereo",
    ]

    # Each voice's own room is applied; differing voices are summarized
    project.voice_references = [Voice("a.flac", room_reverb=RoomReverb.SMALL_DRR22), Voice("b.flac")]
    assert plain_option_lines(state) == [
        loudness_line, "  - Room reverb: Varies by voice", "  - Room reverb stereo effect: Wide", "  - Channel output: Stereo",
    ]
    project.voice_references = [Voice("a.flac"), Voice("b.flac")]
    assert plain_option_lines(state) == [loudness_line, "  - Channel output: Mono"]
    project.voice_references = [Voice("a.flac", volume=70), Voice("b.flac")]
    assert plain_option_lines(state) == [
        loudness_line, "  - Volume: Varies by voice", "  - Channel output: Mono",
    ]


def test_ask_output_indices_and_make_single_file_uses_markers_as_bookmarks_for_single_book_section() -> None:
    project = Project.model_validate({
        "phrase_groups": [
            make_phrase_group("One."),
            make_phrase_group("Two."),
            make_phrase_group("Three."),
        ],
        "markers": [1, 2],
        "book": Book(sections=[BookSection(title="Chapter 1", phrase_groups=[
            make_phrase_group("One."),
            make_phrase_group("Two."),
            make_phrase_group("Three."),
        ])]),
    })
    state = SimpleNamespace(
        project=project,
        prefs=SimpleNamespace(project_dir="/tmp"),
    )
    state.project.markers = [1, 2]
    state.project.export_type = ExportType.AAC
    state.project.chapter_mode = SectionMarkerMode.BOOKMARKS
    state.project._sound_segments = SimpleNamespace(num_generated=lambda: 1)
    events: list[str] = []

    with patch.object(
        concat_menu.ask,
        "ask_confirm",
        side_effect=lambda **_: events.append("confirm") or True,
    ) as confirm_mock, patch.object(
        concat_menu.OutputRangeInfo,
        "make_single_info",
        return_value=SimpleNamespace(num_files_exist=1, num_segments=3),
    ), patch.object(
        concat_menu.MenuUtil,
        "print_screen_heading",
        side_effect=lambda *_args, **_kwargs: events.append("heading"),
    ) as print_screen_heading, patch.object(
        concat_menu.ConcatUtil,
        "make_files",
    ) as make_files_mock, patch.object(
        concat_menu,
        "printt",
        side_effect=lambda value="": events.append(value),
    ), patch.object(
        concat_menu,
        "print_accent_separator",
        side_effect=lambda message, **_kwargs: events.append(message),
    ):
        concat_menu.ask_output_indices_and_make(cast(State, state))

    print_screen_heading.assert_called_once_with(
        state, "Start", subheading=concat_menu.make_full_output_files_subheading
    )
    assert events.index("heading") < events.index("Will create a single AAC/M4B file:")
    assert events.index("Will create a single AAC/M4B file:") < events.index("confirm")
    confirm_mock.assert_called_once_with(echo_yes=True)
    make_files_mock.assert_called_once_with(
        state=state,
        file_cut_indices=[],
        bookmark_indices=[1, 2],
    )


def test_ask_output_indices_and_make_single_file_ignores_markers_as_bookmarks_for_multiple_book_sections() -> None:
    project = Project.model_validate({
        "phrase_groups": [
            make_phrase_group("One."),
            make_phrase_group("Two."),
            make_phrase_group("Three."),
        ],
        "markers": [1, 2],
        "book": Book(sections=[
            BookSection(title="Chapter 1", phrase_groups=[make_phrase_group("One.")]),
            BookSection(title="Chapter 2", phrase_groups=[make_phrase_group("Two."), make_phrase_group("Three.")]),
        ]),
    })
    state = SimpleNamespace(
        project=project,
        prefs=SimpleNamespace(project_dir="/tmp"),
    )
    state.project.markers = [1, 2]
    state.project.export_type = ExportType.AAC
    state.project.chapter_mode = SectionMarkerMode.BOOKMARKS
    state.project._sound_segments = SimpleNamespace(num_generated=lambda: 1)

    with patch.object(concat_menu.ask, "ask_confirm", return_value=True), \
        patch.object(concat_menu.OutputRangeInfo, "make_single_info", return_value=SimpleNamespace(num_files_exist=1, num_segments=3)), \
            patch.object(concat_menu.MenuUtil, "print_screen_heading") as print_screen_heading, \
            patch.object(concat_menu.ConcatUtil, "make_files") as make_files_mock, \
            patch.object(concat_menu, "printt"):
        concat_menu.ask_output_indices_and_make(cast(State, state))

    print_screen_heading.assert_called_once_with(
        state, "Start", subheading=concat_menu.make_full_output_files_subheading
    )
    make_files_mock.assert_called_once_with(
        state=state,
        file_cut_indices=[],
        bookmark_indices=[],
    )


# ---------------------------------------------------------------------------
# Generative upsampling (LavaSR) menu items
# ---------------------------------------------------------------------------


def test_concat_menu_always_shows_generative_upsampling() -> None:
    project = Project.model_validate({})
    prefs = SimpleNamespace(aac_bitrate="128k")
    state = cast(State, SimpleNamespace(project=project, prefs=prefs))

    with patch(
        "tts_audiobook_tool.menus.concat_menu.MenuUtil.menu"
    ) as menu, patch(
        "tts_audiobook_tool.menus.concat_menu.ProjectUtil.get_latest_concat_files",
        return_value=[],
    ), patch.object(LavaSrUtil, "has_lava_sr", return_value=False):
        ConcatMenu.menu(state)
        assert get_string_from(state, menu.call_args.args[1]) == "Create audiobook file"
        assert menu.call_args.kwargs.get("breadcrumb") is None
        make_items = menu.call_args.args[2]
        items = make_items(state)

    labels = [get_string_from(state, item.label) for item in items]
    assert any(label.startswith("Generative upsampling") for label in labels)


@pytest.mark.parametrize(
    ("chapter_mode", "markers", "expected"),
    [
        (SectionMarkerMode.FILES, [], "Create audiobook file"),
        (SectionMarkerMode.FILES, [1], "Create audiobook files"),
        # Bookmark-mode markers still produce a single file
        (SectionMarkerMode.BOOKMARKS, [1], "Create audiobook file"),
    ],
)
def test_concat_menu_heading_pluralizes_by_output_file_count(chapter_mode, markers, expected) -> None:
    project = SimpleNamespace(
        chapter_mode=chapter_mode,
        markers=markers,
        phrase_groups=[make_phrase_group("One."), make_phrase_group("Two.")],
    )
    state = cast(State, SimpleNamespace(project=project))

    assert concat_menu.make_concat_menu_heading(state) == expected


def test_pause_timing_rules_menu_offers_limit_silence_gaps() -> None:
    # The setting lives in the "Pause modulation" submenu; its label reflects the current value
    project = Project.model_validate({"limit_silence_gaps": True, "limit_silence_gaps_duration": 0.4})
    state = cast(State, SimpleNamespace(project=project))

    with patch("tts_audiobook_tool.menus.concat_menu.MenuUtil.menu") as menu:
        ConcatMenu.prosody_modulation_menu(state)
        items = menu.call_args.kwargs["items"](state)

    labels = [strip_ansi_codes(get_string_from(state, item.label)) for item in items]
    assert "Maximum silence inside segments (currently: enabled 0.40s)" in labels

    project.limit_silence_gaps = False
    labels = [strip_ansi_codes(get_string_from(state, item.label)) for item in items]
    assert "Maximum silence inside segments (currently: disabled)" in labels


def test_limit_silence_gaps_menu_writes_project_setting() -> None:
    project = Project.model_validate({"limit_silence_gaps": False})
    state = cast(State, SimpleNamespace(project=project))

    # The first item cycles disabled/enabled; the Duration item (shown with a
    # trailing "s" unit) only exists while the setting is enabled
    with patch.object(concat_menu.MenuUtil, "menu") as menu, patch.object(
        Project, "save"
    ) as save, patch.object(concat_menu, "print_feedback"):
        ConcatMenu.limit_silence_gaps_menu(state)
        subheading = menu.call_args.kwargs["subheading"]
        make_items = menu.call_args.kwargs["items"]

        items = make_items(state)
        assert len(items) == 1
        label = strip_ansi_codes(get_string_from(state, items[0].label))
        assert label == "Value: disabled (default)"

        items[0].handler(state, items[0])
        assert project.limit_silence_gaps
        save.assert_called_once()

        items = make_items(state)
        assert len(items) == 2
        assert strip_ansi_codes(get_string_from(state, items[0].label)) == "Value: enabled"
        assert strip_ansi_codes(get_string_from(state, items[1].label)).startswith(
            "Duration (currently: 1.00s default)"
        )

        items[0].handler(state, items[0])
        assert not project.limit_silence_gaps
        assert len(make_items(state)) == 1

    assert "realtime playback" in subheading


@pytest.mark.parametrize("sample_rate", [24000, 48000])
def test_upsampling_subheading_has_no_terminal_newline_and_preserves_warning_gap(monkeypatch, sample_rate):
    state = cast(State, SimpleNamespace(project=Project(tts_model_type="chatterbox_local")))
    support = SimpleNamespace(get_output_sample_rate=lambda _: sample_rate)
    captured = {}
    monkeypatch.setattr(ModelWorker, "probe_lava_sr_blocking", lambda: (True, ""))
    monkeypatch.setattr(concat_menu.Tts, "get_model_support", lambda _: support)
    monkeypatch.setattr(concat_menu.MenuUtil, "options_menu", lambda **kwargs: captured.update(kwargs))

    ConcatMenu.upsample_menu(state)

    text = strip_ansi_codes(captured["subheading"])
    assert not text.endswith("\n")
    if sample_rate >= 44100:
        assert "\n\n* " in text
        assert f"samplerate of {sample_rate}." in text
    else:
        assert "already outputs" not in text


def test_concat_menu_prevents_enabling_unavailable_lava_sr() -> None:
    project = Project.model_validate({"use_upsampler": False})
    state = cast(State, SimpleNamespace(project=project))

    with patch.object(ModelWorker, "probe_lava_sr_blocking", return_value=(False, "")), patch(
        "tts_audiobook_tool.menus.concat_menu.MenuUtil.options_menu"
    ) as options_menu, patch(
        "tts_audiobook_tool.menus.concat_menu.ask.ask_error"
    ) as ask_error, patch.object(Project, "save") as save:
        ConcatMenu.upsample_menu(state)
        kwargs = options_menu.call_args.kwargs
        kwargs["on_select"](True)

    assert "LavaSR v2 upsampler not installed" in kwargs["subheading"]
    assert not kwargs["subheading"].endswith("\n")
    assert not project.use_upsampler
    save.assert_not_called()
    ask_error.assert_called_once_with(
        "LavaSR v2 is not installed; generative upsampling cannot be enabled"
    )


def test_min_segment_sentence_silence_menu_cycles_and_saves() -> None:
    # The submenu has one cycling item; selecting it toggles the project value and saves
    from types import SimpleNamespace
    from typing import cast
    from unittest.mock import patch
    from tts_audiobook_tool.app_types import MinSegmentSentenceSilence
    from tts_audiobook_tool.menus.concat_menu import ConcatMenu
    from tts_audiobook_tool.menus.menu_util import get_string_from
    from tts_audiobook_tool.project import Project
    from tts_audiobook_tool.state import State

    project = Project.model_validate({})
    state = cast(State, SimpleNamespace(project=project))

    with patch.object(Project, "save") as save, \
            patch("tts_audiobook_tool.menus.concat_menu.MenuUtil.menu") as menu, \
            patch("tts_audiobook_tool.menus.concat_menu.print_feedback"):
        ConcatMenu.min_segment_sentence_silence_menu(state)
        kwargs = menu.call_args.kwargs
        assert kwargs["heading"] == "Minimum sentence silence inside segments"
        assert "(0.5s)" in kwargs["subheading"]
        (item,) = kwargs["items"]

        assert "disabled" in get_string_from(state, item.label)
        assert "(default)" in get_string_from(state, item.label)

        item.handler(state, item)
        assert project.min_segment_sentence_silence is MinSegmentSentenceSilence.ENABLED
        assert "(default)" not in get_string_from(state, item.label)
        save.assert_called_once()

        item.handler(state, item)
        assert project.min_segment_sentence_silence is MinSegmentSentenceSilence.DISABLED


@pytest.mark.parametrize(("source_kind", "saved_epub", "visible"), [
    ("epub", False, True),
    ("legacy_flat", True, True),
    ("plain_text", True, False),
    ("", False, False),
])
def test_concat_menu_only_offers_image_embedding_for_epub_sources(
    tmp_path: Path, source_kind: str, saved_epub: bool, visible: bool,
) -> None:
    # A saved EPUB identifies legacy imports but cannot override an explicit plain-text source.
    project = Project(dir_path=str(tmp_path), book=Book(sections=[], text_source_kind=source_kind))
    if saved_epub:
        (tmp_path / PROJECT_TEXT_EPUB_FILE_NAME).touch()
    state = cast(State, SimpleNamespace(project=project, prefs=SimpleNamespace(aac_bitrate="128k")))
    with patch.object(concat_menu.MenuUtil, "menu") as menu, patch.object(
        concat_menu.ProjectUtil, "get_latest_concat_files", return_value=[],
    ), patch.object(LavaSrUtil, "has_lava_sr", return_value=False):
        ConcatMenu.menu(state)
        items = menu.call_args.args[2](state)
        entry = next((
            item for item in items
            if get_string_from(state, item.label).startswith("Embed images ")
        ), None)
        assert (entry is not None) is visible
        if entry is not None:
            entry.handler(state, entry)
            assert menu.call_args.kwargs["heading"] == "Embed images from the source EPUB"


def test_concat_menu_image_embedding_label_shows_enabled_and_size(tmp_path: Path) -> None:
    # The parent label summarizes the submenu: the size appears only when embedding is on.
    project = Project(dir_path=str(tmp_path), book=Book(sections=[], text_source_kind="epub"))
    state = cast(State, SimpleNamespace(project=project, prefs=SimpleNamespace(aac_bitrate="128k")))
    with patch.object(concat_menu.MenuUtil, "menu") as menu, patch.object(
        concat_menu.ProjectUtil, "get_latest_concat_files", return_value=[],
    ), patch.object(LavaSrUtil, "has_lava_sr", return_value=False):
        ConcatMenu.menu(state)
        make_items = menu.call_args.args[2]

        def label() -> str:
            entry = next(
                item for item in make_items(state)
                if get_string_from(state, item.label).startswith("Embed images ")
            )
            return strip_ansi_codes(get_string_from(state, entry.label))

        project.embed_epub_images = True
        project.epub_image_size = EpubImageSize.MEDIUM
        assert label() == "Embed images (currently: True, Medium size)"
        project.embed_epub_images = False
        assert label() == "Embed images (currently: False)"


def test_epub_image_menu_cycles_and_saves_even_without_images(tmp_path: Path) -> None:
    # Older settings omit the flag; the menu stays usable before images are backfilled.
    project = Project(dir_path=str(tmp_path), book=Book(sections=[], text_source_kind="epub"))
    state = cast(State, SimpleNamespace(project=project))
    with patch.object(concat_menu.MenuUtil, "menu") as menu, patch.object(
        concat_menu.MenuUtil, "options_menu",
    ) as options:
        ConcatMenu.embed_epub_images_menu(state)
        kwargs = menu.call_args.kwargs
        assert "No EPUB images" in kwargs["subheading"]
        assert "Re-apply formatting and images from EPUB" in kwargs["subheading"]
        item, size_item = kwargs["items"]
        assert "Original size" in get_string_from(state, size_item.label)
        size_item.handler(state, size_item)
        choices = options.call_args.kwargs
        assert choices["heading_text"] == "Image size"
        assert choices["values"] == list(EpubImageSize)
        assert choices["current_value"] is EpubImageSize.ORIGINAL
        choices["on_select"](EpubImageSize.MEDIUM)
        assert "Medium size" in get_string_from(state, size_item.label)
        saved = json.loads((tmp_path / PROJECT_JSON_FILE_NAME).read_text(encoding="utf-8"))
        assert saved["epub_image_size"] == "medium"
        assert Project.model_validate(saved).epub_image_size is EpubImageSize.MEDIUM

        assert get_string_from(state, item.label) == f"Enabled: {COL_ACCENT}True"
        for value in (False, True):
            item.handler(state, item)
            assert get_string_from(state, item.label) == f"Enabled: {COL_ACCENT}{value}"
            saved = json.loads((tmp_path / PROJECT_JSON_FILE_NAME).read_text(encoding="utf-8"))
            assert Project.model_validate(saved).embed_epub_images is value

        # An anchored file suppresses the empty-state note.
        group = make_phrase_group("Text.")
        group.images_before = ["cover.jpg"]
        project.book.sections.append(BookSection(phrase_groups=[group]))
        project.book.rebuild_flat_phrase_groups()
        (tmp_path / PROJECT_IMAGES_SUBDIR).mkdir()
        (tmp_path / PROJECT_IMAGES_SUBDIR / "cover.jpg").touch()
        ConcatMenu.embed_epub_images_menu(state)
        assert menu.call_args.kwargs["subheading"] is None
        assert strip_ansi_codes(menu.call_args.kwargs["heading"]) == (
            "Embed images from the source EPUB (1 image)"
        )

        # The heading counts distinct existing files; repeats and missing files are ignored.
        group.images_after = ["cover.jpg", "map.png", "missing.png"]
        (tmp_path / PROJECT_IMAGES_SUBDIR / "map.png").touch()
        ConcatMenu.embed_epub_images_menu(state)
        assert strip_ansi_codes(menu.call_args.kwargs["heading"]) == (
            "Embed images from the source EPUB (2 images)"
        )
        # Child menus' breadcrumbs echo the parent item's short label, not the full heading.
        assert menu.call_args.kwargs["breadcrumb"] == "Embed images"


def test_concat_menu_offers_room_tone_after_room_reverb_stereo_effect() -> None:
    project = Project()
    state = cast(State, SimpleNamespace(project=project, prefs=SimpleNamespace(aac_bitrate="128k")))

    with patch("tts_audiobook_tool.menus.concat_menu.MenuUtil.menu") as menu, patch(
        "tts_audiobook_tool.menus.concat_menu.ProjectUtil.get_latest_concat_files",
        return_value=[],
    ), patch.object(LavaSrUtil, "has_lava_sr", return_value=False):
        ConcatMenu.menu(state)
        items = menu.call_args.args[2](state)

    labels = [strip_ansi_codes(get_string_from(state, item.label)) for item in items]
    index = labels.index("Room tone (currently: Off)")
    assert labels[index - 1].startswith("Room reverb stereo effect")


def test_room_tone_menu_writes_project_setting() -> None:
    project = Project()
    state = cast(State, SimpleNamespace(project=project))

    with patch.object(concat_menu.MenuUtil, "options_menu") as options_menu, patch.object(
        Project, "save"
    ) as save, patch.object(concat_menu, "print_feedback"):
        ConcatMenu.room_tone_menu(state)
        kwargs = options_menu.call_args.kwargs
        assert kwargs["heading_text"] == "Room tone"
        assert kwargs["labels"] == ["Off", "Low", "Medium", "High"]
        assert kwargs["values"] == list(RoomTone)
        assert kwargs["sublabels"][1:] == ["-75 dBFS", "-70 dBFS", "-65 dBFS"]
        assert kwargs["current_value"] is RoomTone.OFF
        assert kwargs["default_value"] is RoomTone.OFF
        assert kwargs["subheading"]

        kwargs["on_select"](RoomTone.MEDIUM)

    assert project.room_tone is RoomTone.MEDIUM
    save.assert_called_once()


def test_concat_menu_offers_room_reverb_stereo_after_generative_upsampling() -> None:
    project = Project()
    state = cast(State, SimpleNamespace(project=project, prefs=SimpleNamespace(aac_bitrate="128k")))

    with patch("tts_audiobook_tool.menus.concat_menu.MenuUtil.menu") as menu, patch(
        "tts_audiobook_tool.menus.concat_menu.ProjectUtil.get_latest_concat_files",
        return_value=[],
    ), patch.object(LavaSrUtil, "has_lava_sr", return_value=False):
        ConcatMenu.menu(state)
        items = menu.call_args.args[2](state)

    labels = [strip_ansi_codes(get_string_from(state, item.label)) for item in items]
    index = labels.index("Room reverb stereo effect (currently: None)")
    assert labels[index - 1].startswith("Generative upsampling")
    # Room reverb itself moved to the per-voice settings
    assert not [label for label in labels if label.startswith("Room reverb (")]


def test_room_reverb_stereo_item_always_shows() -> None:
    project = Project()
    state = cast(State, SimpleNamespace(project=project, prefs=SimpleNamespace(aac_bitrate="128k")))

    def labels() -> list[str]:
        with patch("tts_audiobook_tool.menus.concat_menu.MenuUtil.menu") as menu, patch(
            "tts_audiobook_tool.menus.concat_menu.ProjectUtil.get_latest_concat_files",
            return_value=[],
        ), patch.object(LavaSrUtil, "has_lava_sr", return_value=False):
            ConcatMenu.menu(state)
            items = menu.call_args.args[2](state)
        return [strip_ansi_codes(get_string_from(state, item.label)) for item in items]

    # Shown whether or not the voice in use has reverb on
    assert "Room reverb stereo effect (currently: None)" in labels()
    project.voice_references = [Voice("v.flac", room_reverb=RoomReverb.SMALL_DRR22)]
    assert "Room reverb stereo effect (currently: None)" in labels()


def test_room_reverb_stereo_menu_writes_project_setting() -> None:
    project = Project()
    state = cast(State, SimpleNamespace(project=project))

    with patch.object(concat_menu.MenuUtil, "options_menu") as options_menu, patch.object(
        Project, "save"
    ) as save, patch.object(concat_menu, "print_feedback"):
        ConcatMenu.room_reverb_stereo_menu(state)
        kwargs = options_menu.call_args.kwargs
        assert kwargs["heading_text"] == "Room reverb stereo effect"
        assert kwargs["labels"] == ["None", "Wide", "Wider"]
        assert kwargs["default_value"] is RoomReverbStereo.MONO

        kwargs["on_select"](RoomReverbStereo.ALL_W100)

    assert project.room_reverb_stereo is RoomReverbStereo.ALL_W100
    save.assert_called_once()
