import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

// Minimal element stand-in: just enough for ShowUtil and ImageOverlay.
class FakeEl {
    constructor() {
        this.style = {};
        this.offsetHeight = 0;
        this.listeners = new Map();
        this.attributes = new Set();
        this.classList = {
            names: new Set(),
            add: (name) => this.classList.names.add(name),
            remove: (name) => this.classList.names.delete(name),
            contains: (name) => this.classList.names.has(name),
        };
    }
    addEventListener(type, handler) {
        this.listeners.set(type, [...(this.listeners.get(type) ?? []), handler]);
    }
    removeEventListener(type) {
        this.listeners.delete(type);
    }
    setAttribute(name) {
        this.attributes.add(name);
    }
    removeAttribute(name) {
        this.attributes.delete(name);
    }
    hasAttribute(name) {
        return this.attributes.has(name);
    }
    dispatch(type, event = {}) {
        for (const handler of this.listeners.get(type) ?? []) {
            handler({ target: this, ...event });
        }
    }
}

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));

// The fake DOM cannot calculate replaced-element layout, so pin the CSS that
// scales both small and large lightbox images without distorting them.
test("lightbox images scale to fit the viewport in either direction", () => {
    const css = readFileSync(`${repoRoot}/browser_player/main.css`, "utf8");
    const rule = css.match(/#imageOverlay img\s*\{([^}]*)\}/)?.[1];
    assert.ok(rule);
    assert.match(rule, /(?:^|\s)width:\s*100%/);
    assert.match(rule, /(?:^|\s)height:\s*100%/);
    assert.match(rule, /object-fit:\s*contain/);
});

// window.matchMedia drives Util.isTouchDevice; flipped per test.
const media = { fine: true };
const context = vm.createContext({
    console,
    window: { matchMedia: () => ({ matches: media.fine }) },
    document: { body: new FakeEl() },
    Blob,
    AbortController,
    URL: {
        createObjectURL: () => "blob:test",
        revokeObjectURL: () => {},
    },
    Node: { DOCUMENT_POSITION_FOLLOWING: 4 },
    HTMLInputElement: class {},
});
for (const [file, name] of [
    ["util.js", "Util"],
    ["show-util.js", "ShowUtil"],
    ["image-overlay.js", "ImageOverlay"],
    ["text-format.js", "TextFormat"],
    ["book-text.js", "BookText"],
    ["image-loader.js", "ImageLoader"],
    ["app.js", "App"],
]) {
    const source = readFileSync(`${repoRoot}/browser_player/${file}`, "utf8");
    vm.runInContext(`${source}\nglobalThis.${name} = ${name};`, context);
}
const { App, BookText, ImageLoader, ImageOverlay } = context;

function makeOverlay() {
    const overlay = new FakeEl();
    const img = new FakeEl();
    const lightbox = new ImageOverlay({ overlay, img });
    return { overlay, img, lightbox };
}

function makeNavOverlay(onNavigate) {
    const overlay = new FakeEl();
    const img = new FakeEl();
    const previousButton = new FakeEl();
    const nextButton = new FakeEl();
    const lightbox = new ImageOverlay({
        overlay, img, previousButton, nextButton, onNavigate,
    });
    return { overlay, img, previousButton, nextButton, lightbox };
}

// The lightbox duplicates the clicked image's URL, shows as flex, and locks
// body scroll; hide() reverses both, and clicks on either the image or the
// backdrop hide it.
test("image overlay shows the image, locks scroll, and hides on backdrop click", () => {
    const { overlay, img, lightbox } = makeOverlay();
    assert.equal(lightbox.isShowing(), false);

    lightbox.show("blob:42");
    assert.equal(img.src, "blob:42");
    assert.equal(overlay.style.display, "flex");
    assert.equal(lightbox.isShowing(), true);
    assert.equal(context.document.body.classList.contains("bodyNoScroll"), true);

    // Click on the image (its own handler): hides and unlocks scroll.
    img.dispatch("click");
    assert.equal(lightbox.isShowing(), false);
    assert.equal(context.document.body.classList.contains("bodyNoScroll"), false);

    lightbox.show("blob:42");
    assert.equal(lightbox.isShowing(), true);

    // Click on the backdrop: hides and unlocks scroll.
    overlay.dispatch("click", { target: overlay });
    assert.equal(lightbox.isShowing(), false);
    assert.equal(context.document.body.classList.contains("bodyNoScroll"), false);
});

// Showing with no source and hiding when already closed are no-ops.
test("image overlay ignores empty sources and redundant hides", () => {
    const { overlay, lightbox } = makeOverlay();
    lightbox.show("");
    assert.equal(lightbox.isShowing(), false);
    assert.equal(overlay.style.display, undefined);
    lightbox.hide();
    assert.equal(lightbox.isShowing(), false);
    assert.equal(context.document.body.classList.contains("bodyNoScroll"), false);
});

test("image overlay requires its overlay and img", () => {
    assert.throws(() => new ImageOverlay({ overlay: new FakeEl() }), /missing key/);
    assert.throws(() => new ImageOverlay({ img: new FakeEl() }), /missing key/);
});

// Lifecycle callbacks let the app coordinate the lightbox with other overlays.
test("image overlay reports show and hide", () => {
    const calls = [];
    const overlay = new FakeEl();
    const img = new FakeEl();
    const lightbox = new ImageOverlay({
        overlay, img,
        onShow: () => calls.push("show"),
        onHide: () => calls.push("hide"),
    });
    lightbox.show("blob:1");
    lightbox.hide();
    assert.deepEqual(calls, ["show", "hide"]);
});

// Navigation controls appear only when an adjacent image exists; both button
// clicks and navigate() stop at the first/last image instead of wrapping.
test("image overlay navigation respects image boundaries", async () => {
    const requested = [];
    const { img, previousButton, nextButton, lightbox } = makeNavOverlay((index) => {
        requested.push(index);
        return `blob:${index}`;
    });
    lightbox.show("blob:0", 0, 3);
    assert.equal(previousButton.hidden, true);
    assert.equal(nextButton.hidden, false);
    assert.equal(lightbox.navigate(-1), false);

    nextButton.dispatch("click");
    await Promise.resolve();
    assert.equal(img.src, "blob:1");
    assert.equal(previousButton.hidden, false);
    assert.equal(nextButton.hidden, false);

    previousButton.dispatch("click");
    await Promise.resolve();
    assert.equal(img.src, "blob:0");
    assert.equal(previousButton.hidden, true);

    lightbox.navigate(1);
    await Promise.resolve();
    lightbox.navigate(1);
    await Promise.resolve();
    assert.equal(img.src, "blob:2");
    assert.equal(nextButton.hidden, true);
    assert.equal(lightbox.navigate(1), false);
    assert.deepEqual(requested, [1, 0, 1, 2]);

    lightbox.hide();
    assert.equal(previousButton.hidden, true);
    assert.equal(nextButton.hidden, true);
});

// A single image has neither navigation control, and a late load cannot
// reopen or change a lightbox that was closed while it was pending.
test("image overlay hides both controls for one image and ignores stale loads", async () => {
    let finishLoad;
    const { img, previousButton, nextButton, lightbox } = makeNavOverlay(() => (
        new Promise((resolve) => { finishLoad = resolve; })
    ));
    lightbox.show("blob:0", 0, 1);
    assert.equal(previousButton.hidden, true);
    assert.equal(nextButton.hidden, true);

    lightbox.show("blob:0", 0, 2);
    lightbox.navigate(1);
    lightbox.hide();
    finishLoad("blob:1");
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(lightbox.isShowing(), false);
    assert.equal(img.src, "blob:0");
});

// ---- BookText image clicks ----

// FakeNode mirrors browser_player_book_images.test.mjs, plus recorded
// listeners so the click wiring in _makeImageHolder can be exercised.
class FakeNode {
    constructor(tagName) {
        this.tagName = tagName;
        this.className = "";
        this.id = "";
        this.dataset = {};
        this.style = {};
        this.children = [];
        this._textContent = "";
        this.listeners = new Map();
        this.classList = {
            toggle: () => {},
            add: (name) => { this.className = `${this.className} ${name}`.trim(); },
            remove: (name) => { this.className = this.className.split(" ").filter((item) => item !== name).join(" "); },
            contains: (name) => this.className.split(" ").includes(name),
        };
    }
    get firstChild() { return this.children[0] ?? null; }
    get lastChild() { return this.children.at(-1) ?? null; }
    appendChild(child) {
        if (child.isFragment) {
            this.children.push(...child.children);
        } else {
            this.children.push(child);
        }
        return child;
    }
    replaceChildren(...children) {
        this.children = [];
        children.forEach((child) => this.appendChild(child));
    }
    querySelectorAll(selector) {
        const className = selector.replace(/^\./, "");
        const found = [];
        const visit = (node) => {
            for (const child of node.children || []) {
                if ((child.className || "").split(" ").includes(className)) {
                    found.push(child);
                }
                visit(child);
            }
        };
        visit(this);
        return found;
    }
    addEventListener(type, handler) {
        this.listeners.set(type, [...(this.listeners.get(type) ?? []), handler]);
    }
    dispatch(type, event = {}) {
        for (const handler of this.listeners.get(type) ?? []) {
            handler({ stopPropagation: () => {}, ...event });
        }
    }
    set textContent(value) {
        this._textContent = value;
        this.children = [];
    }
    get textContent() { return this._textContent; }
}
const fakeDocument = {
    activeElement: null,
    body: new FakeEl(),
    createElement: (tagName) => new FakeNode(tagName.toUpperCase()),
    createTextNode: (text) => ({ text }),
    createDocumentFragment: () => Object.assign(new FakeNode("#fragment"), { isFragment: true }),
};
context.document = fakeDocument;

const leaf = (text) => ({ text, fmt: null, time_start: 0, time_end: 1, playable: true });
const image = () => ({
    id: "A", leafIndex: 0, position: "before", mime: "image/png",
    width: 400, height: 300, offset: 0, length: 1,
});

function makeBookWithImage(onImageClick, images = [image()], imageLoader = null) {
    const bookText = Object.create(BookText.prototype);
    bookText.textHolder = new FakeNode("DIV");
    bookText.imageLoader = imageLoader;
    bookText.onImageClick = onImageClick;
    bookText.init([leaf("One.")], false, [], [], images);
    return bookText;
}

function clickImage(bookText, { loaded = true, src = "blob:7", index = 0 } = {}) {
    const { holder, img } = bookText.imageHolders[index];
    if (loaded) {
        holder.classList.add("bookImageLoaded");
    }
    img.src = src;
    let stopped = false;
    for (const handler of img.listeners.get("click") ?? []) {
        handler({ stopPropagation: () => { stopped = true; } });
    }
    return stopped;
}

// The constructor accepts onImageClick as an optional key (like imageLoader).
test("constructor accepts an onImageClick config key", () => {
    const noop = () => {};
    const bookText = new BookText({
        textHolder: new FakeNode("DIV"), fileNameLabel: new FakeNode("DIV"),
        onSeek: noop, onPlay: noop, onStorePosition: noop,
        onAdvancedOnce: noop, onIsPaused: noop, onIsEnded: noop, onPause: noop,
        onImageClick: noop,
    });
    assert.equal(typeof bookText.onImageClick, "function");
});

// A loaded image on a pointing device opens the lightbox with the loaded URL,
// and the click never reaches the text handler.
test("loaded image click on a pointing device reports the image src", () => {
    media.fine = true;
    const seen = [];
    const bookText = makeBookWithImage((src) => seen.push(src));
    assert.equal(clickImage(bookText), true); // stopPropagation called
    assert.deepEqual(seen, ["blob:7"]);
});

// The callback includes the image's document-order index, not just its URL,
// so the lightbox can navigate to the correct adjacent placeholder.
test("loaded image click reports its document-order index", () => {
    media.fine = true;
    const seen = [];
    const bookText = makeBookWithImage(
        (src, index) => seen.push([src, index]),
        [image(), { ...image(), id: "B" }],
    );
    assert.equal(clickImage(bookText, { index: 1, src: "blob:8" }), true);
    assert.deepEqual(seen, [["blob:8", 1]]);
});

// Requesting an off-screen image starts it immediately and joins a duplicate
// request instead of reading the same image bytes twice.
test("book text loads an off-screen image on demand", async (t) => {
    context.IntersectionObserver = class {
        constructor(callback) {
            this.callback = callback;
        }
        observe() {}
        unobserve() {}
        disconnect() {}
    };
    t.after(() => { delete context.IntersectionObserver; });

    let slices = 0;
    const loader = new ImageLoader();
    loader.setSource({
        slice: () => {
            slices += 1;
            return new Blob(["image"]);
        },
    });
    const bookText = makeBookWithImage(
        null,
        [image(), { ...image(), id: "B" }],
        loader,
    );
    for (const { img } of bookText.imageHolders) {
        img.decode = async () => {};
    }

    const first = bookText.loadImage(1);
    const duplicate = bookText.loadImage(1);
    assert.equal(first, duplicate);
    assert.deepEqual(await Promise.all([first, duplicate]), ["blob:test", "blob:test"]);
    assert.equal(slices, 1);
    assert.equal(bookText.imageHolders[1].holder.classList.contains("bookImageLoaded"), true);
    loader.reset();
});

// Unloaded, touch, and sourceless clicks do not open the lightbox.
test("image click is inert when unloaded, on touch, or without a src", () => {
    media.fine = true;
    const seen = [];
    const bookText = makeBookWithImage((src) => seen.push(src));
    clickImage(bookText, { loaded: false });
    assert.deepEqual(seen, []);

    const touchBook = makeBookWithImage((src) => seen.push(src));
    media.fine = false;
    clickImage(touchBook);
    assert.deepEqual(seen, []);
    media.fine = true;

    clickImage(bookText, { src: "" });
    assert.deepEqual(seen, []);
});

// Without a callback the click is still stopped (text handler unaffected).
test("image click without an onImageClick callback is a safe no-op", () => {
    assert.equal(clickImage(makeBookWithImage(null)), true);
});

function makeLifecycleApp() {
    const app = Object.create(App.prototype);
    const main = new FakeEl();
    const playerStates = [];
    app.player = { makeButtonsInert: (value) => playerStates.push(value) };
    app.scrimOverlayActive = false;
    app.imageOverlayActive = false;
    fakeDocument.body.classList.remove("bodyNoScroll");
    fakeDocument.activeElement = null;
    fakeDocument.getElementById = (id) => id === "main" ? main : null;
    return { app, main, playerStates };
}

// Closing the lightbox must not clear the scrim's scroll lock or inert state.
test("overlay lifecycle preserves shared state until every overlay closes", () => {
    const { app, main, playerStates } = makeLifecycleApp();
    let blurred = false;
    fakeDocument.activeElement = { blur: () => { blurred = true; } };

    app.onOverlayStart();
    app.onImageOverlayStart();
    assert.equal(blurred, true);
    assert.equal(fakeDocument.body.classList.contains("bodyNoScroll"), true);
    assert.equal(main.hasAttribute("inert"), true);

    app.onImageOverlayEnd();
    assert.equal(fakeDocument.body.classList.contains("bodyNoScroll"), true);
    assert.equal(main.hasAttribute("inert"), true);
    assert.equal(playerStates.at(-1), true);

    app.onOverlayEnd();
    assert.equal(fakeDocument.body.classList.contains("bodyNoScroll"), false);
    assert.equal(main.hasAttribute("inert"), false);
    assert.equal(playerStates.at(-1), false);
});
