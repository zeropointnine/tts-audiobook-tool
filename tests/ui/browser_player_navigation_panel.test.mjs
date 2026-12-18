import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";

// Minimal document stub so layout-mode-dependent methods can run in the vm;
// tests drive the mode through layoutState.
const layoutState = { mode: "mobile" };
const context = vm.createContext({
    console,
    document: { documentElement: { getAttribute: () => layoutState.mode } },
    ShowUtil: { isShowing: (el) => el.style.display !== "none" },
});
const source = readFileSync(new URL("../../browser_player/navigation-panel.js", import.meta.url), "utf8");
vm.runInContext(`${source}\nglobalThis.NavigationPanel = NavigationPanel;`, context);
// _makeBookmarkItemEl escapes the segment text for its title attribute.
const utilSource = readFileSync(new URL("../../browser_player/util.js", import.meta.url), "utf8");
vm.runInContext(`${utilSource}\nglobalThis.Util = Util;`, context);

function makeItem() {
    const classes = new Set();
    const attributes = new Map();
    const listeners = {};
    return {
        classList: { add: name => classes.add(name), remove: name => classes.delete(name) },
        setAttribute: (name, value) => attributes.set(name, value),
        removeAttribute: name => attributes.delete(name),
        appendChild: () => {},
        addEventListener: (name, fn) => { listeners[name] = fn; },
        listeners,
        classes,
        attributes,
    };
}

function makePanel() {
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.sections = [
        { start_index: 0, end_index: 3 },
        { start_index: 3, end_index: 6 },
    ];
    panel.sectionItemEls = [makeItem(), makeItem()];
    panel.activeSectionIndex = -1;
    return panel;
}

test("section indicator follows enclosing half-open ranges and clears outside them", () => {
    const panel = makePanel();
    const [first, second] = panel.sectionItemEls;
    for (const index of [0, 2]) {
        panel.updateCurrentSection(index);
        assert.equal(first.classes.has("currentSection"), true);
        assert.equal(first.attributes.get("aria-current"), "location");
        assert.equal(second.classes.has("currentSection"), false);
    }
    panel.updateCurrentSection(3);
    assert.equal(first.classes.has("currentSection"), false);
    assert.equal(first.attributes.has("aria-current"), false);
    assert.equal(second.classes.has("currentSection"), true);
    panel.updateCurrentSection(6);
    assert.equal(second.classes.has("currentSection"), false);
    panel.updateCurrentSection(1);
    panel.updateCurrentSection(-1);
    assert.equal(first.classes.has("currentSection"), false);
});

test("rebuilding sections resets the previous file's indicator", () => {
    const panel = makePanel();
    panel.updateCurrentSection(4);
    panel.sectionList = { replaceChildren() {}, appendChild() {} };
    panel._makeSectionItemEl = makeItem;
    panel._updateSectionList();
    assert.equal(panel.activeSectionIndex, -1);
    panel.updateCurrentSection(1);
    assert.equal(panel.sectionItemEls[0].classes.has("currentSection"), true);
    assert.equal(panel.sectionItemEls[1].classes.has("currentSection"), false);
});

test("documents without sections have no indicator", () => {
    const panel = makePanel();
    panel.sections = [];
    panel.sectionItemEls = [];
    panel.updateCurrentSection(0);
    assert.equal(panel.activeSectionIndex, -1);
});

function makeListHolder() {
    return {
        children: [],
        replaceChildren() { this.children = []; },
        appendChild(el) { this.children.push(el); },
    };
}

test("bookmark list renders into every mounted layout container", () => {
    // One state owner feeds both the mobile and the desktop list containers;
    // a panel without a desktop container mounted must still work.
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.listHolder = makeListHolder();
    panel.desktopListHolder = makeListHolder();
    panel.indices = [2, 5];
    panel._makeBookmarkItemEl = () => makeItem();
    panel._makeElement = (html) => ({ html });
    panel._updateList();
    assert.equal(panel.listHolder.children.length, 2);
    assert.equal(panel.desktopListHolder.children.length, 2);

    const alone = Object.create(context.NavigationPanel.prototype);
    alone.listHolder = makeListHolder();
    alone.indices = [1];
    alone._makeBookmarkItemEl = () => makeItem();
    alone._makeElement = (html) => ({ html });
    alone._updateList();
    assert.equal(alone.listHolder.children.length, 1);
});

// Bookmark membership is range-only: a bookmark whose segment currently
// lacks audio stays listed (dimmed, but still clickable to scroll to it)
// instead of being silently dropped -- and the next save would lose it
// outright. Out-of-range and malformed indexes are still rejected.
// Section targets get the same treatment; see the section test below.
test("no-audio bookmarks stay listed, dimmed, and clickable", () => {
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.textSegments = [
        { text: "One.", time_start: 0, time_end: 1, playable: true },
        { text: "Missing.", time_start: 0, time_end: 0, playable: false },
        { text: "Clamped.", time_start: 5, time_end: 5, playable: false },
    ];
    panel.sections = [];
    panel.listHolder = makeListHolder();
    // Class fields don't exist on a prototype-only instance; the real
    // constructor provides this handler for the item click listener.
    panel._onItemClick = () => {};
    const madeEls = [];
    panel._makeElement = (html) => {
        const el = makeItem();
        el.html = html;
        madeEls.push(el);
        return el;
    };

    panel.initIndices([0, 1, 2, 3, NaN]);
    // Spread: panel.indices is vm-realm, and strict equality compares realms.
    assert.deepEqual([...panel.indices], [0, 1, 2]);
    assert.equal(panel.isValidIndex(0), true);
    assert.equal(panel.isValidIndex(1), false);

    // Each item is four _makeElement calls: item, text, location, delete.
    // The playable item (index 0) renders plain; the no-audio items carry
    // navigationItemNoAudio; both stay click-navigable.
    const itemEl = (itemNumber) => madeEls[itemNumber * 4];
    const deleteEl = (itemNumber) => madeEls[itemNumber * 4 + 3];
    assert.equal(itemEl(0).html.includes("navigationItemNoAudio"), false);
    assert.equal(itemEl(1).html.includes("navigationItemNoAudio"), true);
    assert.equal(itemEl(2).html.includes("navigationItemNoAudio"), true);
    for (const itemNumber of [0, 1, 2]) {
        assert.equal(typeof itemEl(itemNumber).listeners.click, "function");
    }

    // Keyboard focusability: item rows and delete buttons are div-based
    // tab stops (value 9 = the nav panel's content group, right after its
    // toggle) with Enter/Space wiring and pointer-focus suppression. The
    // whole row is the control: the target index and button semantics live
    // on the item, not the text label.
    for (const itemNumber of [0, 1, 2]) {
        assert.equal(itemEl(itemNumber).html.includes(`data-index="${itemNumber}"`), true);
        assert.equal(itemEl(itemNumber).html.includes('tabindex="9"'), true);
        assert.equal(itemEl(itemNumber).html.includes('role="button"'), true);
        assert.equal(typeof itemEl(itemNumber).listeners.keydown, "function");
        assert.equal(typeof itemEl(itemNumber).listeners.pointerdown, "function");
        assert.equal(deleteEl(itemNumber).html.includes('tabindex="9"'), true);
        assert.equal(deleteEl(itemNumber).html.includes('aria-label="Delete bookmark"'), true);
        assert.equal(typeof deleteEl(itemNumber).listeners.keydown, "function");
    }
});

// Sections follow the bookmark treatment when their range has no audio:
// the item stays listed dimmed and clickable, targeting the range's first
// in-range segment (selecting it scrolls without playing), while a range
// containing any audio still targets its first playable segment. Only a
// malformed or wholly out-of-range section -- nothing to navigate to --
// stays fully disabled.
test("section items prefer playable targets and fall back to scroll-only", () => {
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.textSegments = [
        { text: "One.", time_start: 0, time_end: 1, playable: true },
        { text: "Silent.", time_start: 0, time_end: 0, playable: false },
        { text: "Also silent.", time_start: 0, time_end: 0, playable: false },
        { text: "Back.", time_start: 4, time_end: 5, playable: true },
    ];
    // Class fields don't exist on a prototype-only instance; the real
    // constructor provides this handler for the item click listener.
    panel._onItemClick = () => {};
    const madeEls = [];
    panel._makeElement = (html) => {
        const el = makeItem();
        el.html = html;
        madeEls.push(el);
        return el;
    };
    // Each item is three _makeElement calls: item, text, location.
    const render = (section) => {
        madeEls.length = 0;
        panel._makeSectionItemEl(section, 0);
        return { item: madeEls[0], text: madeEls[1], location: madeEls[2] };
    };

    // A fully silent range falls back to its first in-range segment:
    // dimmed but clickable, with no aria-disabled.
    const silent = render({ title: "Silent chapter", start_index: 1, end_index: 3 });
    assert.equal(silent.item.html.includes("navigationItemNoAudio"), true);
    assert.equal(silent.item.html.includes("navigationItemDisabled"), false);
    // The whole item is the control: the target index and the click/keyboard
    // wiring live on the item, so the entire row activates it.
    assert.equal(silent.item.html.includes('data-index="1"'), true);
    assert.equal(silent.item.html.includes("aria-disabled"), false);
    assert.equal(typeof silent.item.listeners.click, "function");
    // Navigable sections are tab stops with Enter/Space wiring, even when
    // their target has no audio (scroll-only navigation).
    assert.equal(silent.item.html.includes('tabindex="9"'), true);
    assert.equal(silent.item.html.includes('role="button"'), true);
    assert.equal(typeof silent.item.listeners.keydown, "function");
    assert.equal(silent.location.html.includes(">2</div>"), true);

    // A range containing any audio still targets its first playable
    // segment (index 3 here, not the silent 1 and 2).
    const mixed = render({ title: "Mixed chapter", start_index: 1, end_index: 4 });
    assert.equal(mixed.item.html.includes("navigationItemNoAudio"), false);
    assert.equal(mixed.item.html.includes('data-index="3"'), true);
    assert.equal(typeof mixed.item.listeners.click, "function");

    // A wholly out-of-range section has nothing to navigate to: it stays
    // fully disabled, with no click listener.
    const gone = render({ title: "Gone", start_index: 4, end_index: 6 });
    assert.equal(gone.item.html.includes("navigationItemDisabled"), true);
    assert.equal(gone.location.html.includes(">—</div>"), true);
    assert.equal(gone.item.html.includes("aria-disabled"), true);
    assert.equal(gone.item.listeners.click, undefined);
    // Disabled sections stay out of the tab order — no wiring either.
    assert.equal(gone.item.html.includes('tabindex="-1"'), true);
    assert.equal(gone.item.listeners.keydown, undefined);

    // A malformed range is rejected the same way.
    const malformed = render({ title: "Bad", start_index: 1.5, end_index: 3 });
    assert.equal(malformed.item.html.includes("navigationItemDisabled"), true);
});



test("section indicator updates items in every mounted layout", () => {
    // The mobile and desktop section lists carry separate item elements, but
    // the shared activeSectionIndex must move the indicator in both.
    const panel = makePanel();
    panel.desktopSectionItemEls = [makeItem(), makeItem()];
    const [firstMobile, secondMobile] = panel.sectionItemEls;
    const [firstDesktop, secondDesktop] = panel.desktopSectionItemEls;

    panel.updateCurrentSection(3);
    assert.equal(secondMobile.classes.has("currentSection"), true);
    assert.equal(secondDesktop.classes.has("currentSection"), true);

    panel.updateCurrentSection(0);
    assert.equal(secondMobile.classes.has("currentSection"), false);
    assert.equal(secondDesktop.classes.has("currentSection"), false);
    assert.equal(firstDesktop.classes.has("currentSection"), true);
});

test("desktop sections split follows the mobile tab threshold", () => {
    // The alt layout hides its sections half at <= 1 section, matching the
    // threshold that shows/hides the mobile tab strip.
    const panel = Object.create(context.NavigationPanel.prototype);
    const toggled = [];
    panel.desktopEl = { classList: { toggle: (name, on) => toggled.push([name, on]) } };

    panel.sections = [{ start_index: 0, end_index: 1 }];
    panel._updateDesktopSectionsVisibility();
    assert.deepEqual(toggled, [["desktopNoSections", true]]);

    panel.sections = [{ start_index: 0, end_index: 1 }, { start_index: 1, end_index: 2 }];
    toggled.length = 0;
    panel._updateDesktopSectionsVisibility();
    assert.deepEqual(toggled, [["desktopNoSections", false]]);
});

test("panel padding is zero only for the desktop two-region mode", () => {
    // The flush desktop sections header relies on the panel's top padding
    // being zero, and the zero bottom padding keeps the sidebar equal to the
    // full panel height; mobile (tab-strip bleed) and the desktop collapsed
    // state keep the normal 18px inset on both edges.
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.mainEl = { style: {} };
    const twoSections = [
        { start_index: 0, end_index: 1 },
        { start_index: 1, end_index: 2 },
    ];

    layoutState.mode = "desktop";
    panel.sections = twoSections;
    panel._applyPanelPadding();
    assert.equal(panel.mainEl.style.paddingTop, "0px");
    assert.equal(panel.mainEl.style.paddingBottom, "0px");

    panel.sections = [{ start_index: 0, end_index: 1 }]; // collapsed
    panel._applyPanelPadding();
    assert.equal(panel.mainEl.style.paddingTop, "18px");
    assert.equal(panel.mainEl.style.paddingBottom, "18px");

    layoutState.mode = "mobile";
    panel.sections = twoSections;
    panel._applyPanelPadding();
    assert.equal(panel.mainEl.style.paddingTop, "18px");
    assert.equal(panel.mainEl.style.paddingBottom, "18px");
});

test("region sizing picks fit, half, or pin from the measured heights", () => {
    // The desktopMeasureRegions class brackets a synchronous measurement
    // pass; the mode classes follow from the natural heights: fit when they
    // sum to at most the sidebar height, half when overflow leaves one
    // region under half the sidebar, pin otherwise.
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.mainEl = { style: { display: "flex" } };
    const classes = new Set();
    panel.desktopEl = {
        classList: {
            add: (name) => classes.add(name),
            remove: (name) => classes.delete(name),
            contains: (name) => classes.has(name),
            toggle: (name, on) => { if (on) { classes.add(name); } else { classes.delete(name); } },
        },
        offsetHeight: 800,
    };
    // Region stubs report their natural height only while the measure class
    // is on, mirroring what the measure-pass CSS unpins in the real DOM.
    const setNaturalHeights = (sections, bookmarks) => {
        panel.desktopSectionsRegion = {
            get offsetHeight() { return classes.has("desktopMeasureRegions") ? sections : 382; },
        };
        panel.desktopBookmarksRegion = {
            get offsetHeight() { return classes.has("desktopMeasureRegions") ? bookmarks : 250; },
        };
    };

    setNaturalHeights(300, 450);
    panel._updateDesktopRegionSizing(); // 300 + 450 <= 800
    assert.deepEqual([...classes], ["desktopRegionsFit"]); // measure class cleaned up

    setNaturalHeights(300, 550);
    panel._updateDesktopRegionSizing(); // 850 > 800, sections 300 < 400
    assert.deepEqual([...classes], ["desktopSectionsSmall"]);

    setNaturalHeights(550, 300);
    panel._updateDesktopRegionSizing(); // 850 > 800, bookmarks 300 < 400
    assert.deepEqual([...classes], ["desktopBookmarksSmall"]);

    setNaturalHeights(550, 550);
    panel._updateDesktopRegionSizing(); // 1100 > 800, both >= 400
    assert.deepEqual([...classes], []); // pin keeps no mode class

    classes.add("desktopNoSections");
    panel._updateDesktopRegionSizing();
    // Collapsed state clears every mode class but keeps desktopNoSections,
    // which the visibility updater owns.
    assert.deepEqual([...classes], ["desktopNoSections"]);
});

test("scroll-fade class tracks sections list overflow", () => {
    // desktopSectionsScrollable gates the gradient above the Bookmarks bar
    // (main.css: #desktopBookmarksBar::before): set only while the sections
    // list overflows its box, cleared once it fits again, and never set in
    // the collapsed no-sections state where the bar itself hides.
    const panel = Object.create(context.NavigationPanel.prototype);
    panel.mainEl = { style: { display: "flex" } };
    const classes = new Set();
    panel.desktopEl = {
        classList: {
            add: (name) => classes.add(name),
            remove: (name) => classes.delete(name),
            contains: (name) => classes.has(name),
            toggle: (name, on) => { if (on) { classes.add(name); } else { classes.delete(name); } },
        },
        offsetHeight: 800,
    };
    const list = { scrollHeight: 100, clientHeight: 800 };
    panel.desktopSectionList = list;

    list.scrollHeight = 900; // overflows the 800px list box
    panel._updateDesktopRegionSizing();
    assert.ok(classes.has("desktopSectionsScrollable"));

    list.scrollHeight = 400; // fits again
    panel._updateDesktopRegionSizing();
    assert.ok(!classes.has("desktopSectionsScrollable"));

    classes.add("desktopNoSections");
    list.scrollHeight = 900;
    panel._updateDesktopRegionSizing();
    assert.ok(!classes.has("desktopSectionsScrollable"));
});
