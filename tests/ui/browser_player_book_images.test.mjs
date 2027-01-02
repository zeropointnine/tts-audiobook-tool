import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

// Minimal DOM stand-in: enough for BookText._populateText to build text blocks.
class FakeNode {
    constructor(tagName) {
        this.tagName = tagName;
        this.className = "";
        this.id = "";
        this.dataset = {};
        this.style = {};
        this.children = [];
        this._textContent = "";
        this.classList = {
            toggle: () => {},
            add: (name) => { this.className = `${this.className} ${name}`.trim(); },
            remove: (name) => { this.className = this.className.split(" ").filter((item) => item !== name).join(" "); },
            contains: (name) => this.className.split(" ").includes(name),
        };
    }
    get firstChild() {
        return this.children[0] ?? null;
    }
    get lastChild() {
        return this.children.at(-1) ?? null;
    }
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
    set textContent(value) {
        this._textContent = value;
        this.children = [];
    }
    get textContent() {
        return this._textContent;
    }
}
const fakeDocument = {
    activeElement: null,
    createElement: (tagName) => new FakeNode(tagName.toUpperCase()),
    createTextNode: (text) => ({ text }),
    createDocumentFragment: () => Object.assign(new FakeNode("#fragment"), { isFragment: true }),
};

/**
 * Serializes the fake tree compactly: <leaf>, {group}, [img:id], br/hr
 * markers, ¶ starting a paragraph and § a heading (¶+ / §+ after a space
 * break).
 */
function render(node) {
    if (node.text !== undefined) {
        return node.text;
    }
    if (node.className === "bookImage") {
        return `[img:${node.dataset.imageId}]`;
    }
    if (node.tagName === "BR" || node.tagName === "HR") {
        return `<${node.tagName.toLowerCase()}>`;
    }
    const inner = node.children.length > 0 ? node.children.map(render).join("") : node.textContent;
    if (node.tagName === "P" || node.tagName === "H2") {
        const mark = node.tagName === "P" ? "¶" : "§";
        return `${mark}${node.className === "afterSpaceBreak" ? "+" : ""}${inner}`;
    }
    if (node.className.startsWith("textSegment")) {
        return `<${inner}>`;
    }
    if (node.className.startsWith("segmentGroup")) {
        return `{${inner}}`;
    }
    return inner;
}

/** Renders each section block as the list of its children (paragraphs, images, dividers). */
const renderSections = (bookText) => bookText.textHolder.children.map((section) => section.children.map(render));

/** Lays out `leaves` (one section, no groups) and renders it. */
function layout(leaves, { dividers = false, images = [] } = {}) {
    const bookText = makeBook();
    bookText.init(leaves, dividers, [], [], images);
    return renderSections(bookText)[0];
}

const objectUrls = { created: [], revoked: [] };
const fakeUrl = {
    createObjectURL: (blob) => {
        const url = `blob:${objectUrls.created.length}`;
        objectUrls.created.push({ url, blob });
        return url;
    },
    revokeObjectURL: (url) => objectUrls.revoked.push(url),
};

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const context = vm.createContext({
    console,
    document: fakeDocument,
    Blob,
    AbortController,
    URL: fakeUrl,
    Node: { DOCUMENT_POSITION_FOLLOWING: 4 },
    HTMLInputElement: class {},
});
for (const [file, name] of [
    ["util.js", "Util"],
    ["text-format.js", "TextFormat"],
    ["book-text.js", "BookText"],
    ["image-loader.js", "ImageLoader"],
]) {
    const source = readFileSync(`${repoRoot}/browser_player/${file}`, "utf8");
    vm.runInContext(`${source}\nglobalThis.${name} = ${name};`, context);
}
const { BookText, ImageLoader } = context;
const plain = (value) => JSON.parse(JSON.stringify(value));

const leaf = (text, fmt = null) => ({ text, fmt, time_start: 0, time_end: 1, playable: true });
const image = (id, leafIndex, position) => ({
    id, leafIndex, position, mime: "image/png", width: 400, height: 300, offset: 0, length: 1,
});

function makeBook() {
    const bookText = Object.create(BookText.prototype);
    bookText.textHolder = new FakeNode("DIV");
    bookText.imageLoader = null;
    return bookText;
}

// The real constructor validates its config keys strictly; App passes an
// imageLoader, which must be an accepted optional key.
test("constructor accepts an imageLoader config key", () => {
    const noop = () => {};
    const holder = new FakeNode("DIV");
    holder.addEventListener = noop;
    const loader = new ImageLoader();
    const bookText = new BookText({
        textHolder: holder, fileNameLabel: new FakeNode("DIV"),
        onSeek: noop, onPlay: noop, onStorePosition: noop,
        onAdvancedOnce: noop, onIsPaused: noop, onIsEnded: noop, onPause: noop,
        imageLoader: loader,
    });
    assert.equal(bookText.imageLoader, loader);
});

// Images attach to top-level entries only: anchors inside a nested group are
// hoisted to its start ("before") or pushed to its end ("after"), so an image
// never lands inside the group's inline span. Overlay order is kept.
test("image anchors resolve to top-level entries", () => {
    const groups = [{ groupIndex: 0, startIndex: 1, endIndex: 4, leafCount: 3 }];
    const anchors = BookText.computeImageAnchors([
        image("a", 0, "before"),
        image("b", 2, "before"),
        image("c", 2, "after"),
        image("d", 1, "before"),
        image("e", 4, "after"),
        image("bad", 9, "after"),
        image("bad", 0, "inline"),
    ], groups, 5);

    const ids = (list) => plain(list.map((item) => item.id));
    assert.deepEqual([...anchors.keys()].sort(), [0, 1, 4]);
    assert.deepEqual(ids(anchors.get(0).before), ["a"]);
    assert.deepEqual(ids(anchors.get(1).before), ["b", "d"]);
    assert.deepEqual(ids(anchors.get(1).after), ["c"]);
    assert.deepEqual(ids(anchors.get(4).after), ["e"]);
});

// End-to-end placement: "before" images precede their entry, "after" images
// follow the trailing text but precede the section divider, and each image
// renders in the text block of its own section. Images at paragraph
// boundaries sit between paragraphs; E, with no line break around it, stays
// inside its paragraph. Span indexing is unaffected by the inserted images.
test("populateText places images between entries and before section dividers", () => {
    const bookText = makeBook();
    bookText.init(
        [
            leaf("Intro.\n\n"),
            leaf("Para one, "),
            leaf("para two.\n\n\n\n"),
            leaf("\n\nNext."),
            leaf("  Indented. "),
        ],
        true,
        [{ start_index: 0, end_index: 3 }, { start_index: 3, end_index: 5 }],
        [{ groupIndex: 0, startIndex: 1, endIndex: 3, leafCount: 2 }],
        [
            image("A", 0, "before"),
            image("B", 2, "before"), // mid-group: hoisted
            image("C", 1, "after"), // mid-group: pushed to group end
            image("D", 3, "before"),
            image("E", 4, "before"),
            image("F", 4, "after"),
        ],
    );

    assert.deepEqual(plain(renderSections(bookText)), [
        ["[img:A]", "¶<Intro.>", "[img:B]", "¶{<Para one,> <para two.>}", "[img:C]", "<hr>"],
        ["[img:D]", "¶<Next.>[img:E]  <Indented.> ", "[img:F]"],
    ]);
    assert.deepEqual(plain(bookText.textHolder.children.map((section) => section.tagName)), ["SECTION", "SECTION"]);
    assert.deepEqual(plain(bookText.spans.map((span) => Number(span.dataset.segmentIndex))), [0, 1, 2, 3, 4]);
    assert.equal(bookText.imageHolders.length, 6);
    // Small images can fill the text width; max-width still caps their height.
    assert.deepEqual(plain(bookText.imageHolders[0].holder.style), {
        width: "100%",
        maxWidth: "min(100%, calc(100vh * 400 / 300))",
        aspectRatio: "400 / 300",
    });
    assert.equal(bookText.imageHolders[0].img.alt, "");
});

// A paragraph's indentation follows its last line break. "Before" images go
// between the line breaks and the indentation, so the paragraph after the
// image keeps its indent (eg Japanese text's U+3000 ideographic space).
test("before images keep the entry's indentation on its text", () => {
    assert.deepEqual(
        plain(layout([leaf("One.\n\n"), leaf("\n\n\u3000Two.")], { images: [image("A", 1, "before")] })),
        ["¶<One.>", "[img:A]", "¶\u3000<Two.>"],
    );
});

// The line breaks around an image decide its place before they are dropped:
// at a paragraph boundary (two or more) it sits between paragraphs, and only
// its CSS margin spaces it, however many blank lines the text had there.
// Without one, the images stay inside the paragraph, which continues after them.
test("images go between paragraphs only at paragraph boundaries", () => {
    assert.deepEqual(
        plain(layout(
            [leaf("Tangles.\n\n\n"), leaf("\n\nOh, cried Alice."), leaf("Then.\n\n"), leaf("End.")],
            { images: [image("A", 0, "after"), image("B", 1, "after"), image("C", 1, "after")] },
        )),
        ["¶<Tangles.>", "[img:A]", "¶<Oh, cried Alice.>[img:B][img:C]<Then.>", "¶<End.>"],
    );
    // A single line break is not a paragraph boundary; it is dropped next to the image
    assert.deepEqual(
        plain(layout([leaf("Line one,\n"), leaf("line two.")], { images: [image("A", 0, "after")] })),
        ["¶<Line one,>[img:A]<line two.>"],
    );
});

// A section divider is a block between paragraphs; images next to it are its
// siblings, on the side of the entry they belong to.
test("section dividers sit between paragraphs and images", () => {
    const leaves = [leaf("Zero.\n\n"), leaf("One.\n\n\n"), leaf("Two.")];

    assert.deepEqual(plain(layout(leaves, { dividers: true })), ["¶<Zero.>", "¶<One.>", "<hr>", "¶<Two.>"]);
    assert.deepEqual(
        plain(layout(leaves, { dividers: true, images: [image("A", 1, "after")] })),
        ["¶<Zero.>", "¶<One.>", "[img:A]", "<hr>", "¶<Two.>"],
    );
    assert.deepEqual(
        plain(layout(leaves, { dividers: true, images: [image("B", 2, "before")] })),
        ["¶<Zero.>", "¶<One.>", "<hr>", "[img:B]", "¶<Two.>"],
    );
});

// A section opening with a short title-like line (a bold "Afterword" not
// detected as a heading, or a heading) followed by blank lines gets an
// ordinary paragraph boundary: no <hr> and no space-break gap. A long first
// paragraph, a later paragraph or an explicit ornament still gets the divider.
test("a divider right after a short opening line is dropped", () => {
    assert.deepEqual(
        plain(layout([leaf("Afterword\n\n\n", "<b>Afterword</b>\n\n\n"), leaf("This is the author.")], { dividers: true })),
        ["¶<Afterword>", "¶<This is the author.>"],
    );
    assert.deepEqual(
        plain(layout([leaf("Afterword\n\n\n", "<h>Afterword</h>\n\n\n"), leaf("This is the author.")], { dividers: true })),
        ["§<Afterword>", "¶<This is the author.>"],
    );
    const long = "A".repeat(81);
    assert.deepEqual(
        plain(layout([leaf(`${long}\n\n\n`), leaf("Two.")], { dividers: true })),
        [`¶<${long}>`, "<hr>", "¶<Two.>"],
    );
    assert.deepEqual(
        plain(layout([leaf("One.\n\n* * *\n\n"), leaf("Two.")], { dividers: true })),
        ["¶<One.>", "<hr>", "¶<Two.>"],
    );
});

// Paragraph structure comes from the text between entries: two line breaks
// end a paragraph, one is a <br> inside it, and three or more (with no
// divider) mark the next paragraph as following a space break.
test("line breaks between entries become paragraphs and line breaks", () => {
    assert.deepEqual(
        plain(layout([leaf("Line one,\n"), leaf("line two.\n\n"), leaf("Next.\n\n\n"), leaf("After break.")])),
        ["¶<Line one,><br><line two.>", "¶<Next.>", "¶+<After break.>"],
    );
    // Line breaks split across two entries' whitespace add up
    assert.deepEqual(plain(layout([leaf("One.\n"), leaf("\nTwo.")])), ["¶<One.>", "¶<Two.>"]);
    // Trailing line breaks at the end of a section add nothing
    assert.deepEqual(plain(layout([leaf("One.\n")])), ["¶<One.>"]);
    // Leading line breaks at the start of a section add nothing
    assert.deepEqual(plain(layout([leaf("\n\nOne.")])), ["¶<One.>"]);
});

// Ornament text between entries (a trailing ornamental line, without section
// dividers) becomes a paragraph of its own; with dividers it is the <hr>.
test("ornament text between entries is its own paragraph", () => {
    const leaves = [leaf("He stared.\n\n* * *\n\n"), leaf("Later.")];

    assert.deepEqual(plain(layout(leaves)), ["¶<He stared.>", "¶* * *", "¶<Later.>"]);
    assert.deepEqual(plain(layout(leaves, { dividers: true })), ["¶<He stared.>", "<hr>", "¶<Later.>"]);
});

// Line breaks inside a segment span are not structural: the span stays in one
// paragraph and white-space: pre-wrap renders them. A leading ornament merged
// into a leaf is the known producer case.
test("a span containing a paragraph break stays in one paragraph", () => {
    assert.deepEqual(
        plain(layout([leaf("One.\n\n"), leaf("* * *\n\nIt began here. "), leaf("Then.")])),
        ["¶<One.>", "¶<* * *\n\nIt began here. ><Then.>"],
    );
});

// A paragraph whose visible text is all heading-styled (fmt <h>) is an <h2>,
// also when the heading spans several leaves. Partly styled text stays a
// paragraph. Headings count as paragraphs for space-break spacing.
test("heading-styled paragraphs become headings", () => {
    assert.deepEqual(
        plain(layout([leaf("Chapter One\n\n", "<h>Chapter One</h>\n\n"), leaf("It was cold.")])),
        ["§<Chapter One>", "¶<It was cold.>"],
    );
    assert.deepEqual(
        plain(layout([leaf("Part ", "<h>Part</h> "), leaf("Two\n\n\n", "<h>Two</h>\n\n\n"), leaf("Text.")])),
        ["§<Part> <Two>", "¶+<Text.>"],
    );
    assert.deepEqual(
        plain(layout([leaf("Text.\n\n\n"), leaf("Interlude", "<h>Interlude</h>")])),
        ["¶<Text.>", "§+<Interlude>"],
    );
    assert.deepEqual(
        plain(layout([leaf("Chapter One. ", "<h>Chapter One.</h> "), leaf("It was cold.")])),
        ["¶<Chapter One.> <It was cold.>"],
    );
});

// An empty segment span is invisible: it joins the preceding paragraph rather
// than creating an empty one, but it stays in the DOM for indexing.
test("empty segments do not create paragraphs", () => {
    const bookText = makeBook();
    bookText.init([leaf("One.\n\n"), leaf(""), leaf("Two.")], false, [], [], []);

    assert.deepEqual(plain(renderSections(bookText)), [["¶<One.><>", "¶<Two.>"]]);
    assert.equal(bookText.spans.length, 3);
});

// A section whose first or last node is an image is flagged so main.css can
// shrink that edge's padding. Text or a section divider at the edge (even
// with an image just inside it) leaves the section unflagged.
test("sections starting or ending with an image are flagged", () => {
    const bookText = makeBook();
    bookText.init(
        [leaf("One.\n\n"), leaf("Two.\n\n"), leaf("Three.\n\n"), leaf("Four.")],
        false,
        [
            { start_index: 0, end_index: 1 },
            { start_index: 1, end_index: 2 },
            { start_index: 2, end_index: 3 },
            { start_index: 3, end_index: 4 },
        ],
        [],
        [image("A", 0, "before"), image("B", 1, "after"), image("C", 2, "before"), image("D", 2, "after")],
    );
    const flags = (block) => ["startsWithImage", "endsWithImage"].filter((name) => block.classList.contains(name));

    assert.deepEqual(plain(bookText.textHolder.children.map(flags)), [
        ["startsWithImage"],
        ["endsWithImage"],
        ["startsWithImage", "endsWithImage"],
        [],
    ]);

    const divided = makeBook();
    divided.init([leaf("One.\n\n\n"), leaf("Two.")], true, [], [], [image("A", 0, "after")]);
    assert.deepEqual(plain(divided.textHolder.children.map(flags)), [[]]);
});

// Section navigation scrolls to the section's first image when it precedes
// the target leaf; otherwise (and for plain scrolls) the leaf is centered.
test("scrollToIndex can reveal a section's leading image", () => {
    const scrolls = [];
    const imageHolder = {
        compareDocumentPosition: () => 4, // span follows image
        scrollIntoView: (options) => scrolls.push(["image", options.block]),
    };
    const span = {
        closest: () => ({ querySelector: () => imageHolder }),
        scrollIntoView: (options) => scrolls.push(["span", options.block]),
    };
    const bookText = makeBook();
    bookText.spans = [span];

    bookText.scrollToIndex(0, true);
    bookText.scrollToIndex(0);
    imageHolder.compareDocumentPosition = () => 2; // image after span
    bookText.scrollToIndex(0, true);

    assert.deepEqual(scrolls, [["image", "start"], ["span", "center"], ["span", "center"]]);
});

const pageImage = (id, leafIndex, position, page) => ({ ...image(id, leafIndex, position), page });

/** Each top-level card: "page(opens N)" / "page(closes N)" with its images, or "section N" with its content. */
const renderCards = (bookText) => bookText.textHolder.children.map((card) => {
    if (card.dataset.opensSection !== undefined) {
        return [`opens ${card.dataset.opensSection}`, ...card.children.map(render)];
    }
    if (card.dataset.closesSection !== undefined) {
        return [`closes ${card.dataset.closesSection}`, ...card.children.map(render)];
    }
    return [`section ${card.dataset.sectionIndex}`, ...card.children.map(render)];
});

// Image pages (entries with `page`) at a section's edges get a card of their
// own per edge: the leading run of the first entry's "before" images precedes
// the section, the trailing run of its last entry's "after" images follows
// it. The whole run shares one card, whatever its page values, except that
// the book's first image page (the cover) has a card of its own. Images among
// the text (no page) stay in the section's card, inside the image-page cards.
test("image page runs at section edges render as one card each", () => {
    const bookText = makeBook();
    bookText.init(
        [leaf("One.\n\n"), leaf("Two.\n\n\n"), leaf("Three, "), leaf("four.")],
        false,
        [{ start_index: 0, end_index: 2 }, { start_index: 2, end_index: 4 }],
        [{ groupIndex: 0, startIndex: 2, endIndex: 4, leafCount: 2 }],
        [
            pageImage("cover", 0, "before", 1),
            pageImage("ins1", 0, "before", 2),
            pageImage("ins2", 0, "before", 2),
            image("top", 0, "before"),
            image("end1", 1, "after"),
            pageImage("close1", 1, "after", 1),
            pageImage("gallery1", 2, "before", 5),
            pageImage("gallery2", 2, "before", 6),
            pageImage("last", 3, "after", 1), // anchored inside the group: its end
        ],
    );

    assert.deepEqual(plain(renderCards(bookText)), [
        ["opens 0", "[img:cover]"],
        ["opens 0", "[img:ins1]", "[img:ins2]"],
        ["section 0", "[img:top]", "¶<One.>", "¶<Two.>", "[img:end1]"],
        ["closes 0", "[img:close1]"],
        ["opens 1", "[img:gallery1]", "[img:gallery2]"],
        ["section 1", "¶{<Three,> <four.>}"],
        ["closes 1", "[img:last]"],
    ]);
    const cards = bookText.textHolder.children;
    assert.ok(cards[0].classList.contains("textHolderStandalone"));
    assert.ok(cards[0].classList.contains("startsWithImage") && cards[0].classList.contains("endsWithImage"));
    assert.equal(cards[0].dataset.sectionIndex, undefined);
    // Card images load like any other
    assert.equal(bookText.imageHolders.length, 9);
    // No card holds spans; span indexing is unaffected
    assert.deepEqual(plain(bookText.spans.map((span) => Number(span.dataset.segmentIndex))), [0, 1, 2, 3]);
});

// A first run that is only the cover (possibly several images of one page)
// is one card; there is nothing to split off.
test("a cover alone is one card", () => {
    const bookText = makeBook();
    bookText.init([leaf("One.")], false, [], [], [
        pageImage("cover-a", 0, "before", 1),
        pageImage("cover-b", 0, "before", 1),
    ]);
    assert.deepEqual(plain(renderCards(bookText)), [
        ["opens 0", "[img:cover-a]", "[img:cover-b]"],
        ["section 0", "¶<One.>"],
    ]);
});

// Image-page entries anywhere but a section edge render among the text, as
// do entries after an image among the text. Without section ranges (a single
// display block), only the book's start and end are edges. Files without
// pages render as before.
test("image pages away from a section edge render among the text", () => {
    const leaves = [leaf("One.\n\n"), leaf("Two.\n\n"), leaf("Three.")];
    const bookText = makeBook();
    bookText.init(leaves, false, [], [], [
        image("inline", 0, "before"),
        pageImage("p1", 0, "before", 1),
        pageImage("mid", 1, "before", 1),
        pageImage("end", 2, "after", 1),
    ]);

    assert.deepEqual(plain(renderCards(bookText)), [
        ["section 0", "[img:inline]", "[img:p1]", "¶<One.>", "[img:mid]", "¶<Two.>", "¶<Three.>"],
        ["closes 0", "[img:end]"],
    ]);

    const old = makeBook();
    old.init(leaves, false, [], [], [image("a", 0, "before"), image("b", 2, "after")]);
    assert.deepEqual(plain(renderCards(old)), [["section 0", "[img:a]", "¶<One.>", "¶<Two.>", "¶<Three.>", "[img:b]"]]);
});

// Local files are sliced lazily (no bytes read); URL mode fetches exactly the
// image's byte range at low priority. Both blobs carry the overlay's mime type.
test("image blobs come from a lazy slice or a low-priority range read", async () => {
    const entry = { id: "img", mime: "image/jpeg", offset: 100, length: 5 };
    const sliced = [];
    const localFile = {
        slice: (start, end, type) => {
            sliced.push([start, end, type]);
            return { lazy: true, arrayBuffer: () => assert.fail("must not read") };
        },
    };
    assert.equal((await ImageLoader.makeBlob(localFile, entry)).lazy, true);
    assert.deepEqual(sliced, [[100, 105, "image/jpeg"]]);

    const ranges = [];
    const remote = {
        readRange: async (start, end, { priority }) => {
            ranges.push([start, end, priority]);
            return new Uint8Array(end - start).buffer;
        },
    };
    const blob = await ImageLoader.makeBlob(remote, entry);
    assert.deepEqual(ranges, [[100, 105, "low"]]);
    assert.equal(blob.type, "image/jpeg");
    assert.equal(blob.size, 5);

    const shortRemote = { readRange: async () => new ArrayBuffer(2) };
    await assert.rejects(ImageLoader.makeBlob(shortRemote, entry));
});

// Opening the book starts only the shared index lookup. The first nearby
// holder reserves its space while waiting, then fetches only its own bytes.
test("remote holders wait for the shared index only when near the viewport", async (t) => {
    context.IntersectionObserver = class {
        constructor(callback, options) {
            this.show = (target) => callback([{target, isIntersecting: true}], this);
            assert.equal(options.rootMargin, "1500px 0px");
        }
        observe() {}
        unobserve() {}
        disconnect() {}
    };
    t.after(() => { delete context.IntersectionObserver; });
    const book = makeBook();
    const loader = book.imageLoader = new ImageLoader();
    t.after(() => loader.reset());
    const ranges = [];
    let finishIndex;
    const index = new Promise((resolve) => { finishIndex = resolve; });
    let lookups = 0;
    loader.setSource({ readRange: async (start, end) => {
        ranges.push([start, end]);
        return new ArrayBuffer(end - start);
    } }, () => { lookups++; return index; });
    const {offset, length, ...a} = image("a", 0, "before");
    book.init([leaf("One"), leaf("Two")], false, [], [], [a, {...a, id: "b", leafIndex: 1}]);
    const [first, second] = book.imageHolders;
    first.img.decode = async () => {};
    await Promise.resolve();
    assert.equal(lookups, 1);
    assert.deepEqual(ranges, []);
    assert.equal(first.holder.style.aspectRatio, "400 / 300");
    assert.equal(first.holder.classList.contains("bookImageLoading"), false);
    loader.observer.show(first.holder);
    assert.equal(first.holder.classList.contains("bookImageLoading"), true);
    assert.deepEqual(ranges, []);
    finishIndex(new Map([["a", {offset: 100, length: 5}]]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(ranges, [[100, 105]]);
    assert.equal(first.holder.classList.contains("bookImageLoaded"), true);
    assert.equal(first.holder.classList.contains("bookImageLoading"), false);
    assert.equal(second.holder.classList.contains("bookImageLoading"), false);
    loader.observer.show(second.holder);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(second.holder.classList.contains("bookImageError"), true);
    assert.equal(second.holder.classList.contains("bookImageLoading"), false);
});

// A slow local decode still reserves space but never enables the tint.
test("local image holders never enter the tinted loading state", async () => {
    const book = makeBook();
    const loader = book.imageLoader = new ImageLoader();
    let finishIndex;
    loader.setSource(new Blob(["image"]), () => new Promise((resolve) => { finishIndex = resolve; }));
    const {offset, length, ...a} = image("a", 0, "before");
    book.init([leaf("One")], false, [], [], [a]);
    const [{holder, img}] = book.imageHolders;
    img.decode = async () => { throw new Error("invalid image"); };
    await Promise.resolve();
    assert.equal(holder.classList.contains("bookImageLoading"), false);
    finishIndex(new Map([["a", {offset: 0, length: 5}]]));
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(holder.classList.contains("bookImageError"), true);
    assert.equal(holder.classList.contains("bookImageLoading"), false);
    loader.reset();
});

// Without IntersectionObserver the loader loads immediately; reset revokes
// every object URL and drops loads still in flight for the previous file.
test("image loader revokes object URLs on reset and ignores stale loads", async () => {
    objectUrls.created.length = 0;
    objectUrls.revoked.length = 0;
    const loader = new ImageLoader();
    const source = { slice: (start, end, type) => ({ start, end, type }) };
    const applied = [];

    loader.setSource(source);
    loader.observe({}, { id: "a", mime: "image/png", offset: 0, length: 3 }, (url) => applied.push(url));
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(applied, ["blob:0"]);

    loader.observe({}, { id: "b", mime: "image/png", offset: 3, length: 3 }, (url) => applied.push(url));
    loader.reset(); // before the pending load resolves
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.deepEqual(applied, ["blob:0"]);
    assert.deepEqual(objectUrls.revoked, ["blob:0"]);

    loader.observe({}, { id: "c", mime: "image/png", offset: 0, length: 3 }, (url) => applied.push(url));
    assert.deepEqual(applied, ["blob:0"]); // no source after reset
});

// The player tests use a fake DOM without CSS layout, so pin the half-line
// spacing for images inside paragraphs directly on main.css. Standalone
// image-page cards and block images between paragraphs keep the full line.
test("images inside paragraphs use half a line of margin", () => {
    const css = readFileSync(`${repoRoot}/browser_player/main.css`, "utf8");
    assert.match(css, /\.textHolder p > \.bookImage \{[^}]*margin: 0\.8em auto;\s*margin: 0\.5lh auto;/);
    assert.match(css, /\.textHolder \.bookImage \{[^}]*margin: 1lh auto;/);
    assert.doesNotMatch(css, /\.textHolder:not\(\.textHolderStandalone\) > \.bookImage/);
});

// Consecutive images sit half a line apart wherever the run sits: both facing
// margins shrink, since collapsing takes the larger, and the run's outer
// margins are unchanged (the first/last-child edge rules keep their 0).
test("consecutive images sit half a line apart", () => {
    const css = readFileSync(`${repoRoot}/browser_player/main.css`, "utf8");
    assert.match(css, /\.textHolder \.bookImage \+ \.bookImage \{[^}]*margin-top: 0\.8em;\s*margin-top: 0\.5lh;/);
    assert.match(css, /\.textHolder \.bookImage:has\(\+ \.bookImage\) \{[^}]*margin-bottom: 0\.8em;\s*margin-bottom: 0\.5lh;/);
});
