import asyncio

from textual.app import App
from textual.widgets import OptionList

from tts_audiobook_tool.textual.voice_selection_dialog import VoiceSelectionDialog


def option_texts(dialog: VoiceSelectionDialog) -> list[str]:
    option_list = dialog.query_one("#multi-select-list", OptionList)
    return [
        str(option_list.get_option_at_index(index).prompt)
        for index in range(option_list.option_count)
    ]


def test_voice_selection_labels_show_names_and_counts() -> None:
    # Voice rows carry their name (only when set) and line count, with no
    # "[n]" hotkey labels; visible counts show as "(visible/total lines)".
    dialog = VoiceSelectionDialog([3, 1, 0], ["Alice", "", "Bob"])
    assert dialog.heading == "Select lines by voice"
    assert [label.plain for label in dialog.labels] == [
        "Voice 1 Alice (3 lines)",
        "Voice 2 (1 line)",
        "Voice 3 Bob (0 lines)",
    ]
    filtered = VoiceSelectionDialog(
        [3, 1], ["Alice", ""], visible_voice_line_counts=[2, 0]
    )
    assert [label.plain for label in filtered.labels] == [
        "Voice 1 Alice (2/3 lines)",
        "Voice 2 (0/1 line)",
    ]


def test_voice_selection_has_no_number_hotkeys() -> None:
    # Arrow keys plus Enter/Space choose a voice; number keys do nothing.
    async def exercise() -> None:
        app = App()
        results = []
        async with app.run_test() as pilot:
            app.push_screen(VoiceSelectionDialog([1, 2, 3], [""] * 3), results.append)
            await pilot.pause()
            await pilot.press("1", "3")
            assert isinstance(app.screen, VoiceSelectionDialog)
            assert results == []
            await pilot.press("down", "enter")
            assert results == [1]

    asyncio.run(exercise())


def test_voice_selection_space_selects_and_escape_cancels() -> None:
    async def exercise() -> None:
        app = App()
        results = []
        async with app.run_test() as pilot:
            app.push_screen(VoiceSelectionDialog([1, 2], ["Alice", "Bob"]), results.append)
            await pilot.pause()
            await pilot.press("space")
            assert results == [0]

            app.push_screen(VoiceSelectionDialog([1, 2], ["Alice", "Bob"]), results.append)
            await pilot.pause()
            await pilot.press("escape")
            assert results == [0, None]

    asyncio.run(exercise())


def test_voice_selection_closes_on_backdrop_click() -> None:
    async def exercise() -> None:
        app = App()
        results = []
        async with app.run_test() as pilot:
            dialog = VoiceSelectionDialog([1], ["Alice"])
            app.push_screen(dialog, results.append)
            await pilot.pause()
            await pilot.click("#multi-select-title")
            assert app.screen is dialog
            await pilot.click(offset=(0, 0))
            assert results == [None]

    asyncio.run(exercise())


def test_voice_selection_fits_content_and_scrolls() -> None:
    # Long names widen the box; tall lists scroll within the available screen.
    async def exercise() -> None:
        app = App()
        results = []
        async with app.run_test(size=(100, 16)) as pilot:
            dialog = VoiceSelectionDialog(
                [1] * 100, ["A very long voice name that exceeds the dialog width"] * 100
            )
            app.push_screen(dialog, results.append)
            await pilot.pause()
            box = dialog.query_one("#multi-select-dialog")
            assert box.region.width > 62
            assert box.region.height <= 16
            options = dialog.query_one(OptionList)
            await pilot.press("end")
            await pilot.pause()
            assert options.scroll_y > 0
            assert options.region.bottom <= box.content_region.bottom

    asyncio.run(exercise())
