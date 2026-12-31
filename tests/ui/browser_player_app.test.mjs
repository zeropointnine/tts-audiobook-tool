import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test from "node:test";

const context = vm.createContext({
    console,
    // app.js reads this browser global only inside the methods under test.
    MediaError: {
        MEDIA_ERR_ABORTED: 1,
        MEDIA_ERR_NETWORK: 2,
        MEDIA_ERR_DECODE: 3,
        MEDIA_ERR_SRC_NOT_SUPPORTED: 4,
    },
    // onVisibilityChange reads document.visibilityState; tests flip it.
    // onKeyDown reads document.activeElement (Escape-to-baseline tests).
    document: { visibilityState: "visible", activeElement: null },
});
const utilSource = readFileSync(new URL("../../browser_player/util.js", import.meta.url), "utf8");
vm.runInContext(`${utilSource}\nglobalThis.Util = Util;`, context);
const source = readFileSync(new URL("../../browser_player/app.js", import.meta.url), "utf8");
vm.runInContext(`${source}\nglobalThis.App = App;`, context);

function makeApp(highlightChanged = false, selection = {}) {
    const { playable = true, seeked = true } = selection;
    const calls = [];
    const app = Object.create(context.App.prototype);
    app.toast = { isShowingPlayPrompt: () => false };
    app.rootAttributer = { set: () => {} };
    app.audio = { currentTime: 12.5, ended: true };
    app.playerVisibility = { updateVisibility() {} };
    app.playerPlay = () => { calls.push(["play"]); };
    app.overlayManager = { hideAll() { calls.push(["hideAll"]); } };
    app.navigationPanel = {
        updateCurrentSection(index) {
            calls.push(["section", index]);
        },
    };
    app.bookText = {
        currentIndex: 3,
        getCurrentIndex() { return this.currentIndex; },
        updateHighlight(time) {
            calls.push(["highlight", time]);
            return highlightChanged;
        },
        scrollToIndex(index) {
            calls.push(["scroll", index]);
        },
        isPlayableIndex() { return playable; },
        seekBySegmentIndex(index) {
            calls.push(["seek", index]);
            return seeked;
        },
    };
    return { app, calls };
}

test("resuming re-centers the unchanged highlighted segment", () => {
    const { app, calls } = makeApp();
    app.onAudioPlay();
    assert.deepEqual(calls, [["highlight", 12.5], ["scroll", 3], ["section", 3]]);
});

test("playing after a seek lets the highlight update perform the scroll", () => {
    const { app, calls } = makeApp(true);
    app.onAudioPlay();
    assert.deepEqual(calls, [["highlight", 12.5], ["section", 3]]);
});

test("poll synchronizes the section indicator with the highlighted index", () => {
    const { app, calls } = makeApp(true);
    app.poll();
    assert.deepEqual(calls, [["highlight", 12.5], ["section", 3]]);
});

// A selection whose segment has no audio (eg a bookmark whose audio was never
// rendered) only scrolls to the segment: no seek, no playback, and any
// playback continues untouched rather than being paused.
test("no-audio selection scrolls without seeking or playing", () => {
    const { app, calls } = makeApp(false, { playable: false });
    app.onNavigationItemSelected(5);
    assert.deepEqual(calls, [["hideAll"], ["scroll", 5]]);
});

test("playable selection seeks, plays, and scrolls", () => {
    const { app, calls } = makeApp(false, {});
    app.onNavigationItemSelected(5);
    assert.deepEqual(calls, [["hideAll"], ["seek", 5], ["play"], ["scroll", 5]]);
});

// A debounced seek (selections less than 200ms apart) moves nothing, so
// playing or scrolling would act on the pre-selection position: both are
// skipped, but the panel still closes.
test("debounced selection does not play or scroll", () => {
    const { app, calls } = makeApp(false, { seeked: false });
    app.onNavigationItemSelected(5);
    assert.deepEqual(calls, [["hideAll"], ["seek", 5]]);
});

// Minimal harness for the local-file media-error paths: records alerts and
// reset calls instead of touching the DOM.
function makeErrorApp() {
    const alerts = [];
    context.alert = (message) => alerts.push(message);
    const app = Object.create(context.App.prototype);
    app.file = { name: "book.m4a" };
    app.mediaErrorReported = false;
    app.backgroundedSincePlayback = false;
    let resetCount = 0;
    app.reset = () => { resetCount += 1; };
    app.storageController = { clearLastOpened: () => {} };
    return { app, alerts, resetCount: () => resetCount };
}

// Each MediaError code names its own condition; the alert never claims a
// cause the code can't confirm (the raw error goes to the console).
test("local-file media errors map to per-code messages", () => {
    const { MediaError } = context;
    const cases = [
        [MediaError.MEDIA_ERR_NETWORK, "File missing or renamed"],
        [MediaError.MEDIA_ERR_DECODE, "File could not be decoded"],
        [MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED, "File unreadable or in an unsupported format"],
        [99, "File could not be read or played"],
    ];
    for (const [code, message] of cases) {
        const { app, alerts, resetCount } = makeErrorApp();
        app.onAudioError({ target: { error: { code } } });
        assert.deepEqual(alerts, [message]);
        assert.equal(app.mediaErrorReported, true);
        assert.equal(resetCount(), 1);
    }
});

// A null error or an aborted load isn't a failure state worth a dialog.
test("aborted and error-less media events are not reported", () => {
    for (const error of [null, { code: context.MediaError.MEDIA_ERR_ABORTED }]) {
        const { app, alerts, resetCount } = makeErrorApp();
        app.onAudioError({ target: { error } });
        assert.deepEqual(alerts, []);
        assert.equal(resetCount(), 0);
    }
});

// Without a loaded file there is nothing to report on.
test("media errors without a loaded file are ignored", () => {
    const { app, alerts, resetCount } = makeErrorApp();
    app.file = null;
    app.onAudioError({ target: { error: { code: 4 } } });
    assert.deepEqual(alerts, []);
    assert.equal(resetCount(), 0);
});

// When the element already reported the failure, play()'s NotSupportedError
// rejection must not stack a second dialog; teardown still runs either way.
test("play() format alert is suppressed after the element reported", async () => {
    const message = "File could not be played: the browser doesn't support its audio format";
    for (const reported of [true, false]) {
        const { app, alerts, resetCount } = makeErrorApp();
        app.mediaErrorReported = reported;
        app.file = null; // skip pre-playback validation
        app.audio = {
            play: () => Promise.reject(Object.assign(new Error("nope"), { name: "NotSupportedError" })),
        };
        await app.playerPlay();
        assert.deepEqual(alerts, reported ? [] : [message]);
        assert.equal(resetCount(), 1);
    }
});

// Mobile browsers can evict a local audio resource's handle while the tab
// is backgrounded; the generic "missing or renamed" report is then replaced
// by one that names the eviction and its remedy.
const EVICTION_MESSAGE =
    "The browser has dropped the handle to the local audio file.\n\n" +
    "This can occur when the mobile browser tab is put into the background while the audio is paused.\n\n" +
    "Please load the file again to resume.";

test("generic local-file failure after backgrounding reports the eviction", () => {
    const { app, alerts, resetCount } = makeErrorApp();
    app.backgroundedSincePlayback = true;
    app.handleLocalAudioFileUnavailable();
    assert.deepEqual(alerts, [EVICTION_MESSAGE]);
    assert.equal(resetCount(), 1);
});

// The override applies to the whole "missing or renamed" family (the element's
// NETWORK report included), but never over a condition the error code can
// confirm on its own.
test("eviction override applies to NETWORK but not to confirmable codes", () => {
    const { MediaError } = context;

    const network = makeErrorApp();
    network.app.backgroundedSincePlayback = true;
    network.app.onAudioError({ target: { error: { code: MediaError.MEDIA_ERR_NETWORK } } });
    assert.deepEqual(network.alerts, [EVICTION_MESSAGE]);

    const decode = makeErrorApp();
    decode.app.backgroundedSincePlayback = true;
    decode.app.onAudioError({ target: { error: { code: MediaError.MEDIA_ERR_DECODE } } });
    assert.deepEqual(decode.alerts, ["File could not be decoded"]);
});

// The flag means "backgrounded since the last successful playback": set on
// the hidden edge, untouched while visible, cleared by real playback.
test("backgrounding flag lifecycle", () => {
    const { app } = makeApp();

    context.document.visibilityState = "hidden";
    app.onVisibilityChange();
    assert.equal(app.backgroundedSincePlayback, true);

    context.document.visibilityState = "visible";
    app.onVisibilityChange();
    assert.equal(app.backgroundedSincePlayback, true);

    app.onAudioPlay();
    assert.equal(app.backgroundedSincePlayback, false);

    context.document.visibilityState = "visible";
});

// Escape is the keyboard-only route back to the page baseline ("focus is
// nowhere"): it blurs a focused tabbable control so the global hotkeys work
// again, closes an open panel first when one is showing, and — with focus
// already on the page and no panel — stays the play/pause hotkey.
function makeKeyApp(scrimShowing, imageOverlayShowing = false) {
    const calls = [];
    const app = Object.create(context.App.prototype);
    app.overlayManager = {
        isScrimShowing: () => scrimShowing,
        hideAll: () => calls.push(["hideAll"]),
        toggleNavigationPanel: () => calls.push(["toggleNavigationPanel"]),
    };
    // Lightbox stub: hide() records and closes it; isShowing() reflects the
    // state the test set up (or a hide() since then).
    let overlayOpen = imageOverlayShowing;
    app.imageOverlay = {
        isShowing: () => overlayOpen,
        hide: () => { if (overlayOpen) { calls.push(["hideImageOverlay"]); overlayOpen = false; } },
        navigate: (direction) => calls.push(["navigateImageOverlay", direction]),
    };
    app.audio = { paused: true, currentTime: 12.5, pause: () => calls.push(["pause"]) };
    app.playerPlay = () => calls.push(["play"]);
    app.isStarted = true;
    app.header = { doFileButtonClick: () => calls.push(["fileDialog"]) };
    app.bookText = { seekAdjacent: (time, next) => calls.push(["seekAdjacent", time, next]) };
    // Fake player holder: contains() reports whether a (fake) focused
    // element belongs to the player widget.
    const playerHolder = {
        children: [],
        contains(el) { return this.children.includes(el); },
    };
    app.playerHolder = playerHolder;
    return { app, calls, playerHolder, setImageOverlayShowing: (value) => { overlayOpen = value; } };
}

function focusTabbableControl() {
    context.document.activeElement = {
        tagName: "DIV",
        closest: (sel) => (sel === ".tabbableControl" ? {} : null),
        blur: () => { context.document.activeElement = null; },
    };
}

const escapeEvent = { key: "Escape", target: { tagName: "DIV" }, preventDefault: () => {} };

test("Escape blurs a focused tabbable control back to the page baseline", () => {
    const { app, calls } = makeKeyApp(false);
    focusTabbableControl();
    app.onKeyDown(escapeEvent);
    assert.equal(context.document.activeElement, null); // blurred: hotkeys live again
    assert.deepEqual(calls, []); // nothing else consumed
});

test("Escape closes an open panel and blurs the focused control together", () => {
    const { app, calls } = makeKeyApp(true);
    focusTabbableControl();
    app.onKeyDown(escapeEvent);
    assert.equal(context.document.activeElement, null);
    assert.deepEqual(calls, [["hideAll"]]); // closing consumes the key: no play/pause
});

test("Escape with focus on the page and no panel toggles playback", () => {
    const { app, calls } = makeKeyApp(false);
    app.onKeyDown(escapeEvent);
    assert.deepEqual(calls, [["play"]]); // audio.paused → playerPlay
    assert.equal(context.document.activeElement, null);
});

test("Escape with an open panel and no focused control closes it without playing", () => {
    const { app, calls } = makeKeyApp(true);
    app.onKeyDown(escapeEvent);
    assert.deepEqual(calls, [["hideAll"]]);
});

// The player widget's buttons eat Escape too: blur to the baseline instead
// of falling through to the play/pause hotkey.
test("Escape on a focused player button blurs it instead of toggling playback", () => {
    const { app, calls, playerHolder } = makeKeyApp(false);
    const button = { blur: () => calls.push(["blur"]) };
    playerHolder.children.push(button);
    context.document.activeElement = button;
    app.onKeyDown(escapeEvent);
    assert.deepEqual(calls, [["blur"]]); // eaten: no play/pause fall-through
    context.document.activeElement = null;
});

// The bail-out that makes Escape-to-baseline necessary: while a control is
// focused, page hotkeys (here "o") stay muted.
test("hotkeys stay muted while a tabbable control is focused", () => {
    const { app, calls } = makeKeyApp(false);
    focusTabbableControl();
    app.onKeyDown({ key: "o", target: { tagName: "DIV" }, preventDefault: () => {} });
    assert.deepEqual(calls, []);
    assert.notEqual(context.document.activeElement, null); // focus untouched
    context.document.activeElement = null;
});

// The image lightbox takes Escape first: it hides (and, like an open panel,
// the key is consumed — no play/pause), while the focus-baseline cleanup
// still runs for a focused control.
test("Escape with the image lightbox open hides it without playing", () => {
    const { app, calls } = makeKeyApp(false, true);
    app.onKeyDown(escapeEvent);
    assert.deepEqual(calls, [["hideImageOverlay"]]);
});

test("Escape with the lightbox open and a control focused blurs it too", () => {
    const { app, calls } = makeKeyApp(false, true);
    focusTabbableControl();
    app.onKeyDown(escapeEvent);
    assert.equal(context.document.activeElement, null);
    assert.deepEqual(calls, [["hideImageOverlay"]]);
});

// With two overlays open, the first Escape dismisses only the lightbox; the
// next Escape can dismiss the scrim/panel underneath it.
test("Escape dismisses the lightbox before the scrim", () => {
    const { app, calls } = makeKeyApp(true, true);
    context.document.activeElement = null;
    app.onKeyDown(escapeEvent);
    assert.deepEqual(calls, [["hideImageOverlay"]]);
    app.onKeyDown(escapeEvent);
    assert.deepEqual(calls, [["hideImageOverlay"], ["hideAll"]]);
});

// Any other handled key acts normally and dismisses the lightbox.
test("handled keys hide the lightbox and act normally", () => {
    const { app, calls } = makeKeyApp(false, true);
    app.onKeyDown({ key: ",", target: { tagName: "DIV" }, preventDefault: () => {} });
    assert.deepEqual(calls, [["hideImageOverlay"], ["seekAdjacent", 12.5, false]]);

    const nav = makeKeyApp(false, true);
    nav.app.onKeyDown({ key: "b", target: { tagName: "DIV" }, preventDefault: () => {} });
    assert.deepEqual(nav.calls, [["hideImageOverlay"], ["toggleNavigationPanel"]]);

    const load = makeKeyApp(false, true);
    load.app.onKeyDown({ key: "o", target: { tagName: "DIV" }, preventDefault: () => {} });
    assert.deepEqual(load.calls, [["hideImageOverlay"], ["fileDialog"]]);
});

// Unhandled keys leave the lightbox open.
test("unhandled keys do not hide the image lightbox", () => {
    const { app, calls } = makeKeyApp(false, true);
    app.onKeyDown({ key: "x", target: { tagName: "DIV" }, preventDefault: () => {} });
    assert.deepEqual(calls, []);
    assert.equal(app.imageOverlay.isShowing(), true);
});

// Left/right belong to the open lightbox, even when its current index has no
// adjacent image; the overlay itself enforces those boundaries.
test("arrow keys navigate the open image lightbox without falling through", () => {
    const { app, calls } = makeKeyApp(false, true);
    const prevented = [];
    app.onKeyDown({
        key: "ArrowLeft", target: { tagName: "DIV" },
        preventDefault: () => prevented.push("left"),
    });
    app.onKeyDown({
        key: "ArrowRight", target: { tagName: "DIV" },
        preventDefault: () => prevented.push("right"),
    });
    assert.deepEqual(prevented, ["left", "right"]);
    assert.deepEqual(calls, [
        ["navigateImageOverlay", -1],
        ["navigateImageOverlay", 1],
    ]);
});

// Tab is consumed even from an input, and any focused control is blurred so
// focus cannot remain on the page behind the lightbox.
test("Tab is prevented and focus is cleared while the lightbox is open", () => {
    const { app, calls } = makeKeyApp(false, true);
    let prevented = false;
    context.document.activeElement = {
        tagName: "INPUT",
        blur: () => { context.document.activeElement = null; },
    };
    app.onKeyDown({
        key: "Tab",
        target: { tagName: "INPUT" },
        preventDefault: () => { prevented = true; },
    });
    assert.equal(prevented, true);
    assert.equal(context.document.activeElement, null);
    assert.deepEqual(calls, []);
});
