from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Callable
from tts_audiobook_tool import text_util
from tts_audiobook_tool.app_support import hints
from tts_audiobook_tool.app_types import Hint
from tts_audiobook_tool.menus.menu_status import MenuStatus

from tts_audiobook_tool import ask
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.model_settings import SettingRef
from tts_audiobook_tool.state import State
from tts_audiobook_tool.system_support.terminal import clear_screen
from tts_audiobook_tool.util import *
from typing import TypeVar, Callable, Any

T = TypeVar("T")


@dataclass
class MenuFrame:
    heading: StringOrMaker
    breadcrumb: StringOrMaker | None = None

class MenuItem:

    def __init__(
            self,
            label: StringOrMaker,
            handler: MenuHandler,
            data: Any = None,
            sublabel: StringOrMaker | None = None,
            hotkey: str = "",
            blank_line_before: bool = False,
    ):
        self.label = label

        # Optional extra text printed on second line
        self.sublabel = sublabel

        # Prints a blank line above this item
        self.blank_line_before = blank_line_before

        # handler/callback passes the State object and `data`, if any
        self.handler = handler

        # Optional callback data
        self.data = data

        # The hotkey that will trigger the handler
        self.hotkey = hotkey


class MenuSubheader(MenuItem):
    """A non-selectable menu entry: a dim menu subheader printed above the items that follow.

    A purely visual divider; it carries no handler, data or hotkey, and is never
    matched as input. `MenuUtil.make_items_list` drops subheaders whose section
    holds no selectable items, and the renderer prints a blank line above the
    subheader unless it is the first entry on screen.
    """

    def __init__(self, label: StringOrMaker):
        super().__init__(label, handler=lambda *_: None)

# ---

# Type aliases:

# A function that returns a string
StringMaker = Callable[[State], str]

# A string or a function that returns a string
StringOrMaker = StringMaker | str

# A list of MenuItems or a function that returns a list of MenuItems
MenuItemListOrMaker = Callable[[State], list[MenuItem]] | list[MenuItem]

# Callback function for when an item is selected; returns True if menu should then exit
MenuHandler = Callable[[State, MenuItem], bool | None]

# ---

class MenuUtil:

    is_first_submenu = True
    menu_frames: list[MenuFrame] = []

    @staticmethod
    def menu(
        state: State,
        heading: StringOrMaker,
        items: MenuItemListOrMaker,
        is_submenu: bool = True,
        subheading: StringOrMaker | None = None,
        hint: Hint | None = None,
        one_shot: bool = False,
        on_exit: Callable | None = None,
        breadcrumb: StringOrMaker | None = None,
        on_shown: Callable[[], None] | None = None,
        initial_hotkey: StringOrMaker = "",
    ):
        """
        Prints a menu of items, waits for input, and executes mapped callback.

        When single-key hotkey input is enabled, it blocks until recognized hotkey is pressed.
        Otherwise, it repeats until unrecognized key is entered or enter is pressed

        param one_shot:
            If True, exits after executing mapped callback function
            (ie, in practice, goes to previous menu)

        param on_exit
            Gets called when menu exits (ie, when app goes *back* to previous menu)

        param on_shown
            Gets called after the menu has been rendered and before input is read.

        param initial_hotkey
            Hotkey (or maker; "" for none) of an item to activate once, on entry, as if
            pressed. It runs before the first render, since the item's own screen would
            immediately clear this one. The menu then continues normally.
        """

        def run_item(selected_item: MenuItem) -> bool:
            """Executes the item's callback; returns True if the menu should exit."""
            should_return = selected_item.handler(state, selected_item)
            if should_return is True or one_shot:
                if on_exit:
                    on_exit()
                return True
            return False

        MenuUtil.menu_frames.append(MenuFrame(heading=heading, breadcrumb=breadcrumb))
        try:
            auto_hotkey = get_string_from(state, initial_hotkey) if initial_hotkey else ""
            while True:

                # MainMenu.on_shown marks startup complete before footer hints run.
                is_first_main_menu = not is_submenu and not getattr(state, "has_shown_main_menu", False)
                MenuStatus.prepare_tts(state)

                if auto_hotkey:
                    hotkey, auto_hotkey = auto_hotkey, ""
                    auto_item = next(
                        (item for item in MenuUtil.make_items_list(state, items)
                         if not isinstance(item, MenuSubheader) and item.hotkey == hotkey),
                        None
                    )
                    if auto_item:
                        if run_item(auto_item):
                            return
                        continue

                # Print heading
                s = get_string_from(state, heading)
                breadcrumb_text = MenuUtil.make_breadcrumb_text(state)
                MenuUtil.print_heading(state, s, breadcrumb_text=breadcrumb_text)

                # Print optional subheading
                if subheading:
                    s = get_string_from(state, subheading).rstrip("\r\n")
                    if s:
                        printt(s)
                        printt()

                # Print optional hint
                if hint:
                    hints.show_hint_if_necessary(state.prefs, hint)

                # The heading's status block also reconciles model selection.
                # Build controls afterward so they target the displayed model.
                items_list = MenuUtil.make_items_list(state, items)

                left_padding = "  "

                # Print items
                printed_any = False
                for item in items_list:
                    if isinstance(item, MenuSubheader):
                        header_text = get_string_from(state, item.label)
                        if not header_text:
                            continue
                        if printed_any:
                            printt()
                        printt(f"{left_padding}{COL_DIM}{header_text}")
                        printed_any = True
                        continue
                    if item.blank_line_before:
                        printt()
                    s = get_string_from(state, item.label)
                    s = left_padding + make_hotkey_string(item.hotkey.upper()) + " " + s
                    if item.sublabel:
                        # Print extra line/s
                        sublabel = get_string_from(state, item.sublabel)
                        space = ("    " + left_padding) if not sublabel.startswith(" ") else left_padding
                        s += "\n" + COL_DIM + space + sublabel
                    printt(s)
                    printed_any = True
                printt()

                # One-time message
                if is_submenu and MenuUtil.is_first_submenu:
                    MenuUtil.is_first_submenu = False
                    printt(
                        f"{left_padding}{COL_DIM}Press {COL_DEFAULT}{make_hotkey_string('Enter')}{COL_DIM} or "
                        f"{COL_DEFAULT}{make_hotkey_string('Esc')}{COL_DIM} to go back one level"
                    )
                    printt()

                if on_shown:
                    on_shown()
                MenuStatus.show_pending_project_hints(state, is_first_main_menu=is_first_main_menu)

                while True:
                    # Prompt
                    hotkey = ask.ask_hotkey()

                    if ask.can_hotkey:
                        # Enter, Backspace (BS or DEL), or Escape.
                        # Some terminals/readchar combos can return double-escape for Esc.
                        should_return = hotkey in ["\r", "\n", "\x08", "\x7f", "\x1b", "\x1b\x1b"] and is_submenu
                    else: # can't readchar
                        should_return = not hotkey
                    if should_return:
                        if on_exit:
                            on_exit()
                        return

                    # Handle hotkey. Menu subheaders are non-selectable and carry a
                    # blank hotkey, so they must never match — otherwise empty raw
                    # input would select a subheader and could exit a one-shot menu.
                    selected_item = None
                    for item in items_list:
                        if isinstance(item, MenuSubheader):
                            continue
                        if item.hotkey == hotkey:
                            selected_item = item
                            break

                    if selected_item:
                        break
                    else:
                        if ask.can_hotkey:
                            continue # wait for next hotkey
                        else:
                            return

                # Execute mapped callback function
                if run_item(selected_item):
                    return
        finally:
            MenuUtil.menu_frames.pop()

    @staticmethod
    def make_items_list(state: State, items: MenuItemListOrMaker) -> list[MenuItem]:
        """Resolves the items, drops empty sections, and validates or auto-assigns hotkeys.

        Menu subheaders are not selectable: they carry no hotkey and are skipped
        when assigning sequential hotkeys.
        """
        items_list = items if isinstance(items, list) else items(state)
        items_list = MenuUtil.drop_empty_sections(items_list)

        selectable = [item for item in items_list if not isinstance(item, MenuSubheader)]

        is_all_hotkeys = all(item.hotkey for item in selectable)
        is_no_hotkeys = all(not item.hotkey for item in selectable)

        if not is_all_hotkeys and not is_no_hotkeys:
            raise ValueError("All MenuItems must have hotkeys or no MenuItems must have hotkeys")

        if is_no_hotkeys:
            # Assign hotkeys to items
            kept = selectable[:MAX_AUTO_HOTKEY_MENU_ITEMS] # Silently clamp
            for i, item in enumerate(kept):
                item.hotkey = HOTKEYS_AUTO[i]
            if len(kept) < len(selectable):
                # Drop clamped (past-cap) items by position, so no section is left
                # with a subheader but no items. Position-based rather than identity-based:
                # a reused item object appearing before and after the cutoff keeps only
                # its in-cap copy instead of surviving twice with a duplicate hotkey.
                result: list[MenuItem] = []
                selectable_count = 0
                for entry in items_list:
                    if isinstance(entry, MenuSubheader):
                        result.append(entry)
                        continue
                    keep = selectable_count < MAX_AUTO_HOTKEY_MENU_ITEMS
                    selectable_count += 1
                    if keep:
                        result.append(entry)
                items_list = result
                items_list = MenuUtil.drop_empty_sections(items_list)
        else:
            # Verify no dupes
            hotkeys = set[str]()
            for item in selectable:
                if item.hotkey in hotkeys:
                    raise ValueError(f"Duplicate hotkey {item.hotkey}")
                hotkeys.add(item.hotkey)

        return items_list

    @staticmethod
    def drop_empty_sections(entries: list[MenuItem]) -> list[MenuItem]:
        """Drops menu subheaders whose section holds no selectable items.

        A subheader's section is everything after it, up to the next subheader or
        the end of the list; a subheader with no selectable items in it renders nothing.
        """
        result: list[MenuItem] = []
        section_has_items = False
        for entry in reversed(entries):
            if isinstance(entry, MenuSubheader):
                if section_has_items:
                    result.append(entry)
                section_has_items = False
            else:
                section_has_items = True
                result.append(entry)
        result.reverse()
        return result

    @staticmethod
    def make_breadcrumb_text(state: State) -> str:
        ancestor_frames = MenuUtil.menu_frames[:-1]
        if not ancestor_frames:
            return ""

        segments = [
            segment
            for segment in [MenuUtil.make_breadcrumb_segment(state, frame) for frame in ancestor_frames]
            if segment
        ]
        if not segments:
            return ""

        return " > ".join(segments) + " >"

    @staticmethod
    def make_breadcrumb_segment(state: State, frame: MenuFrame) -> str:
        string_or_maker = frame.breadcrumb if frame.breadcrumb is not None else frame.heading
        segment = get_string_from(state, string_or_maker)
        segment = text_util.strip_ansi_codes(segment).strip().rstrip(":")

        if frame.breadcrumb is None:
            segment = re.sub(r"\s*\([^)]*\)\s*$", "", segment).strip()

        return segment

    @staticmethod
    def print_screen_heading(
        state: State,
        heading: StringOrMaker,
        subheading: StringOrMaker | None = None,
        breadcrumb: StringOrMaker | None = None,
    ) -> None:
        """
        Prints a heading for a blocking prompt/screen that is not a full menu,
        but should still participate in the current breadcrumb trail.
        Think "pseudo-menu".

        Temporarily pushes a MenuFrame so existing ancestor-only
        breadcrumb rendering works the same way as MenuUtil.menu(...), while
        keeping direct print_heading(...) calls breadcrumb-free by default.
        """

        MenuUtil.menu_frames.append(MenuFrame(heading=heading, breadcrumb=breadcrumb))
        try:
            heading_text = get_string_from(state, heading)
            breadcrumb_text = MenuUtil.make_breadcrumb_text(state)
            MenuUtil.print_heading(state, heading_text, breadcrumb_text=breadcrumb_text)
            if subheading:
                s = get_string_from(state, subheading).rstrip("\r\n")
                if s:
                    printt(s)
                    printt()

        finally:
            MenuUtil.menu_frames.pop()

    @staticmethod
    def print_heading(
        state: State | None,
        text: str,
        dont_clear: bool=False,
        non_menu: bool=False,
        breadcrumb_text: str="",
    ) -> None:
        """
        :param dont_clear: Suppresses the standard screen clear.

        TODO: Params are a mess at this point
        """

        if not dont_clear:
            clear_screen()
            if state and not non_menu:
                MenuStatus.print_block(state)
                printt()

        color = COL_DEFAULT if non_menu else COL_ACCENT
        if breadcrumb_text:
            printt(f"{COL_DIM}{breadcrumb_text}")
        printt(f"{color}{text}")
        printt()

    @staticmethod
    def options_menu(
        state: State,
        heading_text: str,
        labels: list[str],
        values: list[T],
        current_value: T | None,
        default_value: T | None,
        on_select: Callable[[T], None],
        sublabels: list[str] | None = None,
        hint: Hint | None=None,
        subheading: str="",
        breadcrumb: StringOrMaker | None = None,
    ) -> None:
        """
        Displays a menu with a list of values.
        Think drop-down-list or radio button group.
        If a different item is selected, calls `on_select`.

        `labels`, `values`, and `sublabels` (if exists) are all "parallel lists"
        """
        if len(labels) != len(values):
            raise ValueError("labels and values lists must have same size")
        if sublabels and len(sublabels) != len(labels):
            raise ValueError("labels and sublabels lists must have same size")

        def on_menu_item(_: State, item: MenuItem) -> None:
            if item.data == current_value:
                return
            on_select(item.data) # callback

        items: list[MenuItem] = []
        for i in range(0, len(labels)):
            label = labels[i]
            value = values[i]
            sublabel = sublabels[i] if sublabels else None
            if value == default_value:
                label += f" {COL_DIM}(default)"
            if value == current_value:
                label += f" {COL_ACCENT}(selected)"
            menu_item = MenuItem(label, on_menu_item, value, sublabel=sublabel)
            items.append(menu_item)

        MenuUtil.menu(
            state=state,
            heading=heading_text,
            items=items,
            hint=hint,
            subheading=subheading,
            one_shot=True,
            breadcrumb=breadcrumb,
        )

    @staticmethod
    def make_number_label(
        project: Project,
        target: str | SettingRef,
        base_label: str,
        default_value: int | float | None = None,
        is_minus_one_default: bool = True,
        num_decimals: int = 1,
        value_suffix: str = "",
    ) -> str:

        from tts_audiobook_tool.ask import _get_saveable_attr
        label_value: float | int | None = _get_saveable_attr(project, target)
        if label_value is None:
            raise ValueError(f"Attribute doesn't exist: {target}")
        if is_minus_one_default and label_value == -1:
            if default_value is None:
                raise ValueError("Default value required")
            label_value = default_value
        label = make_menu_label(base_label, label_value, default_value, num_decimals=num_decimals, value_suffix=value_suffix)
        return label

    @staticmethod
    def make_number_item(
        state: State,
        target: str | SettingRef,
        base_label: str,
        default_value: int | float,
        is_minus_one_default: bool,
        num_decimals: int,
        prompt: str | list[str],
        min_value: int | float,
        max_value: int | float,
        value_suffix: str = "",
    ) -> MenuItem:
        """
        Makes "self-contained" MenuItem that displays a number value,
        and does stock "ask_number()" action on select.
        `prompt` is passed through to `ask.ask_number_and_save` (a list prints one line per item).
        `value_suffix` is a unit (eg, "s") shown after the number.
        """

        if isinstance(min_value, int) and isinstance(max_value, int) and (isinstance(default_value, int) or default_value is None):
            is_int = True
        elif isinstance(min_value, float) and isinstance(max_value, float) and (isinstance(default_value, float) or default_value is None):
            is_int = False
        else:
            raise ValueError(f"Ambiguous argument types: {default_value}, {min_value}, {max_value}")

        if is_int and num_decimals > 0:
            num_decimals = 0

        def on_item(_: State, __: MenuItem) -> None:
            ask.ask_number_and_save(
                state.project,
                target,
                prompt,
                min_value, max_value,
                default_value,
                "Value set:",
                is_int=is_int,
                is_minus_one_default=is_minus_one_default,
            )

        label = MenuUtil.make_number_label(
            project=state.project,
            target=target,
            base_label=base_label,
            default_value=default_value,
            is_minus_one_default=is_minus_one_default,
            num_decimals=num_decimals,
            value_suffix=value_suffix,
        )

        return MenuItem(label, on_item)

    @staticmethod
    def make_cycle_item(
        label: str,
        values: list[T],
        value_labels: list[str],
        get_value: Callable[[], T],
        default_value: T | None,
        on_select: Callable[[T], None],
    ) -> MenuItem:
        """
        Makes a self-contained MenuItem that displays the current value of a
        setting (eg, `Value: enabled`) and, on select, advances to the next of
        `values`, wrapping from the last to the first. Use with a menu that
        stays open (not `one_shot`) so repeated selection keeps cycling.

        The "cycle" alternative to `options_menu()` for small enumerations.
        Appends " (default)" when the current value is `default_value`.
        An empty `label` displays the value label alone (eg, `Enabled`).

        `values` and `value_labels` are parallel lists. `get_value` is read each
        time the label is drawn and when selected, so it reflects current state.
        `on_select` receives the new value and should apply and persist it.
        """
        if len(values) != len(value_labels):
            raise ValueError("values and value_labels lists must have same size")
        if not values:
            raise ValueError("values must not be empty")

        def index_of_current() -> int:
            try:
                return values.index(get_value())
            except ValueError:
                return -1

        def make_label(_: State) -> str:
            i = index_of_current()
            value_label = value_labels[i] if i >= 0 else "?"
            s = f"{label}: {COL_ACCENT}{value_label}" if label else f"{COL_ACCENT}{value_label}"
            if i >= 0 and values[i] == default_value:
                s += f" {COL_DIM}(default)"
            return s

        def on_item(_: State, __: MenuItem) -> None:
            # An unrecognized current value (-1) cycles to the first
            on_select(values[(index_of_current() + 1) % len(values)])

        return MenuItem(make_label, on_item)

# ---

def get_string_from(state: State, string_or_maker: StringOrMaker) -> str:
    if isinstance(string_or_maker, str):
        return string_or_maker
    else:
        return string_or_maker(state)

HOTKEYS_AUTO = list('123456789abcdefghijklmnopqrstuvwxyz')

# Maximum number of items a menu with auto-assigned hotkeys can display
MAX_AUTO_HOTKEY_MENU_ITEMS = len(HOTKEYS_AUTO)
