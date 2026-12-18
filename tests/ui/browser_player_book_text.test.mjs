import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const context = vm.createContext({
    console,
    // _scrollSpanIntoView suppresses scrolls while a tabbable control has
    // focus (Util.isTabbableControlFocused); a null activeElement passes the
    // guard so scrolls run.
    document: { activeElement: null },
});
const utilSource = readFileSync(`${repoRoot}/browser_player/util.js`, "utf8");
vm.runInContext(`${utilSource}\nglobalThis.Util = Util;`, context);
const bookTextSource = readFileSync(`${repoRoot}/browser_player/book-text.js`, "utf8");
vm.runInContext(`${bookTextSource}\nglobalThis.BookText = BookText;`, context);

const BookText = context.BookText;
const segment = (text, timeStart, timeEnd) => ({
    text,
    time_start: timeStart,
    time_end: timeEnd,
    playable: timeEnd > timeStart,
});
const plain = (value) => JSON.parse(JSON.stringify(value));

function makeLookupBook(textSegments, textSegmentGroups = []) {
    const bookText = Object.create(BookText.prototype);
    bookText._populateText = () => {};
    bookText.init(textSegments, false, [], textSegmentGroups);
    return bookText;
}

// Playability is the gate the selection handler uses to decide between
// seek-and-play and scroll-only; zero-timed and gap-clamped leaves are not
// playable, and an out-of-range index must not throw.
test("isPlayableIndex reflects segment playability and tolerates out-of-range", () => {
    const bookText = makeLookupBook([
        segment("One.", 0, 1),
        segment("Missing.", 0, 0),
        segment("Clamped.", 5, 5),
    ]);

    assert.equal(bookText.isPlayableIndex(0), true);
    assert.equal(bookText.isPlayableIndex(1), false);
    assert.equal(bookText.isPlayableIndex(2), false);
    assert.equal(bookText.isPlayableIndex(3), false);
});

test("time lookup handles exact boundaries, gaps, and zero-timed leaves", () => {
    const bookText = makeLookupBook([
        segment("One.", 0, 1),
        segment("Missing.", 0, 0),
        segment("Two.", 2, 3),
    ]);

    assert.equal(bookText.isAudioTimelineOrdered, true);
    assert.equal(bookText.getSegmentIndexBySeconds(0), 0);
    assert.equal(bookText.getSegmentIndexBySeconds(0.999), 0);
    assert.equal(bookText.getSegmentIndexBySeconds(1), -1);
    assert.equal(bookText.getSegmentIndexBySeconds(1.5), -1);
    assert.equal(bookText.getSegmentIndexBySeconds(2), 2);
    assert.equal(bookText.getSegmentIndexBySeconds(3), -1);
});

test("time lookup falls back safely for non-monotonic and overlapping leaves", () => {
    const nonMonotonic = makeLookupBook([
        segment("Later.", 2, 3),
        segment("Earlier.", 0, 1),
    ]);
    assert.equal(nonMonotonic.isAudioTimelineOrdered, false);
    assert.equal(nonMonotonic.getSegmentIndexBySeconds(0.5), 1);
    assert.equal(nonMonotonic.getSegmentIndexBySeconds(2.5), 0);

    const overlapping = makeLookupBook([
        segment("First.", 0, 2),
        segment("Second.", 1, 3),
    ]);
    assert.equal(overlapping.isAudioTimelineOrdered, false);
    assert.equal(overlapping.getSegmentIndexBySeconds(1.5), 0);
    overlapping.currentIndex = 1;
    assert.equal(overlapping.getSegmentIndexBySeconds(1.5), 1);
});

test("section rendering falls back when a boundary bisects a group", () => {
    const bookText = makeLookupBook(
        [
            segment("Flat.", 0, 1),
            segment("Nested one.", 1, 2),
            segment("Nested two.", 2, 3),
            segment("Tail.", 3, 4),
        ],
        [{ groupIndex: 0, startIndex: 1, endIndex: 3, leafCount: 2 }],
    );
    const ranges = bookText._getDisplaySectionRanges([
        { start_index: 0, end_index: 2 },
        { start_index: 2, end_index: 4 },
    ]);

    assert.deepEqual(plain(ranges), [{ startIndex: 0, endIndex: 4 }]);
});

test("trailing ornament line splits off as a section-divider candidate", () => {
    // The whole trailing run (4 line feeds) is rendered as an <hr> divider.
    const split = BookText._splitTextSegment("He stared at her.\n\n* * *\n\n");

    assert.deepEqual(plain(split), {
        content: "He stared at her.",
        after: "\n\n* * *\n\n",
    });
});

test("trailing quoted beat stays content instead of becoming a divider", () => {
    // A silent dialog beat (“…”) must remain visible text within the segment;
    // only the trailing paragraph whitespace (2 line feeds, no <hr>) is split off.
    const split = BookText._splitTextSegment(
        "“like on the alternate audio track.”\n\n“…”\n\n",
    );

    assert.deepEqual(plain(split), {
        before: "",
        content: "“like on the alternate audio track.”\n\n“…”",
        after: "\n\n",
    });
});

// Clicks on the whitespace between segments resolve to the nearer neighbor
// segment by the gap's midpoint, and caret text inside a segment wins
// outright. The engine caret APIs and the gap's rect are stubbed, so this
// exercises the resolution logic rather than the browser's caret placement.
// The paragraph-block gate rejects clicks outside the resolved block's rect,
// so gaps between paragraphs never activate a segment.
test("caret fallback resolves gap clicks by midpoint and segment text outright", () => {
    const segmentSpan = (index) => ({
        dataset: { segmentIndex: String(index) },
        matches: (selector) => selector === ".textSegment[data-segment-index]",
        querySelectorAll: () => [],
    });
    const prevSpan = segmentSpan(0);
    const nextSpan = segmentSpan(1);
    const gapNode = { nodeType: 3, parentElement: null };
    // The stubbed paragraph block spans y 0..1000: clicks inside qualify.
    const block = { getBoundingClientRect: () => ({ top: 0, bottom: 1000 }) };
    const parent = {
        childNodes: [prevSpan, gapNode, nextSpan],
        closest: (selector) => (selector === "p, h2" ? block : null),
    };
    gapNode.parentElement = parent;

    const bookText = makeLookupBook([
        segment("One.", 0, 1),
        segment("Two.", 1, 2),
    ]);
    bookText.textHolder = { contains: () => true };

    let currentCaretNode = null;
    const doc = context.document;
    doc.caretRangeFromPoint = () => ({ startContainer: currentCaretNode });
    doc.createRange = () => ({
        selectNodeContents: () => {},
        getBoundingClientRect: () => ({ left: 100, width: 10 }),
    });

    // Caret inside a segment's own text: that segment wins.
    const ownSpan = segmentSpan(0);
    currentCaretNode = {
        nodeType: 3,
        parentElement: {
            closest: (selector) => (selector === "p, h2" ? block : ownSpan),
        },
    };
    assert.equal(bookText._segmentSpanAtPoint(0, 0), ownSpan);

    // Caret on the bare gap: the midpoint (105) decides the side.
    currentCaretNode = gapNode;
    assert.equal(bookText._segmentSpanAtPoint(100, 0), prevSpan);
    assert.equal(bookText._segmentSpanAtPoint(110, 0), nextSpan);

    // Between paragraphs: the caret snaps onto a segment's text, but the
    // click point falls outside that paragraph's rect, so nothing resolves.
    const shortBlock = { getBoundingClientRect: () => ({ top: 0, bottom: 100 }) };
    currentCaretNode = {
        nodeType: 3,
        parentElement: {
            closest: (selector) => (selector === "p, h2" ? shortBlock : ownSpan),
        },
    };
    assert.equal(bookText._segmentSpanAtPoint(0, 110), null);

    // Caret resolves outside any paragraph block: nothing resolves.
    currentCaretNode = { nodeType: 3, parentElement: { closest: () => null } };
    assert.equal(bookText._segmentSpanAtPoint(0, 0), null);
});

test("ordered lookup remains fast and correct for a large leaf sequence", () => {
    const leafCount = 50000;
    const leaves = Array.from(
        { length: leafCount },
        (_, index) => segment(`Leaf ${index}`, index, index + 1),
    );
    const bookText = makeLookupBook(leaves);

    assert.equal(bookText.isAudioTimelineOrdered, true);
    assert.equal(bookText.getSegmentIndexBySeconds(leafCount - 0.5), leafCount - 1);
});

// Restoring a saved position requests one instant jump so the document lands
// at the restored segment without a smooth sweep from the top; ordinary
// follow-along scrolling stays animated, and a fresh init() drops any stale
// request from a previous session.
test("instant-scroll request jumps one scroll, then smooth scrolling resumes", () => {
    const behaviors = [];
    const span = { scrollIntoView: (options) => behaviors.push(options.behavior) };
    const segments = [segment("One.", 0, 1), segment("Two.", 2, 3)];
    const bookText = makeLookupBook(segments);
    bookText.spans = [span, span];

    bookText.scrollToIndex(0); // ordinary load: animated
    bookText.setInstantNextScroll();
    bookText.scrollToIndex(1); // restored position: jumps
    bookText.scrollToIndex(1); // follow-along: animated again

    assert.deepEqual(behaviors, ["smooth", "auto", "smooth"]);

    bookText.setInstantNextScroll();
    bookText.init(segments);
    assert.equal(bookText._instantScrollPending, false);
});

// Scrolls (follow-along and explicit alike) are suppressed while one of the
// four tabbable controls — marked .tabbableControl — holds focus, a state
// only Tab can produce since clicks never focus them. Any other focus
// state, including none, leaves scrolling intact.
test("scrolls are suppressed while a tabbable control has focus", () => {
    const behaviors = [];
    const span = { scrollIntoView: (options) => behaviors.push(options.behavior) };
    const bookText = makeLookupBook([segment("One.", 0, 1)]);
    bookText.spans = [span];

    const doc = context.document;
    doc.activeElement = { closest: () => null }; // some other element
    bookText.scrollToIndex(0);
    doc.activeElement = { closest: (sel) => sel === ".tabbableControl" ? {} : null };
    bookText.scrollToIndex(0); // tabbable control focused: suppressed
    doc.activeElement = null; // focus cleared
    bookText.scrollToIndex(0);

    assert.deepEqual(behaviors, ["smooth", "smooth"]);
});
