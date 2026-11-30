import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const context = vm.createContext({
    console,
    TextDecoder,
    Uint8Array,
    atob: globalThis.atob,
});

const utilSource = readFileSync(`${repoRoot}/browser_player/util.js`, "utf8");
vm.runInContext(`${utilSource}\nglobalThis.Util = Util;`, context);
const metadataSource = readFileSync(`${repoRoot}/browser_player/metadata-util.js`, "utf8");
vm.runInContext(`${metadataSource}\nglobalThis.MetadataUtil = MetadataUtil;`, context);

const MetadataUtil = context.MetadataUtil;
const segment = (text, timeStart, timeEnd) => ({
    text,
    time_start: timeStart,
    time_end: timeEnd,
});
const plain = (value) => JSON.parse(JSON.stringify(value));

test("normalizes legacy flat text segments without groups", () => {
    const result = MetadataUtil.normalizeAppMetadata({
        version: 3,
        text_segments: [segment("One. ", 0, 1), segment("Two.", 1, 2)],
        bookmarks: [1],
        sections: [{ title: "All", start_index: 0, end_index: 2 }],
    });

    assert.notEqual(typeof result, "string");
    assert.deepEqual(plain(result.textSegments.map((item) => item.text)), ["One. ", "Two."]);
    assert.deepEqual(plain(result.textSegmentGroups), []);
    assert.deepEqual(plain(result.sections), [{ title: "All", start_index: 0, end_index: 2 }]);
    assert.deepEqual(plain(result.textSegments.map((item) => item.playable)), [true, true]);
});

test("flattens mixed entries and preserves explicit singleton groups", () => {
    const raw = {
        version: 4,
        text_segments: [
            segment("Flat. ", 0, 1),
            [segment("Nested one, ", 1, 2), segment("nested two. ", 2, 3)],
            [segment("Singleton.", 3, 4)],
        ],
        bookmarks: [0, 2, 3],
        sections: [{ title: "All", start_index: 0, end_index: 4 }],
    };
    const result = MetadataUtil.normalizeAppMetadata(raw);

    assert.notEqual(typeof result, "string");
    assert.deepEqual(
        plain(result.textSegments.map((item) => item.text)),
        ["Flat. ", "Nested one, ", "nested two. ", "Singleton."],
    );
    assert.deepEqual(plain(result.textSegmentGroups), [
        { groupIndex: 0, outerIndex: 1, startIndex: 1, endIndex: 3, leafCount: 2 },
        { groupIndex: 1, outerIndex: 2, startIndex: 3, endIndex: 4, leafCount: 1 },
    ]);
    assert.deepEqual(
        plain(result.textSegments.map(({ flatIndex, outerIndex, childIndex, groupIndex }) => (
            { flatIndex, outerIndex, childIndex, groupIndex }
        ))),
        [
            { flatIndex: 0, outerIndex: 0, childIndex: null, groupIndex: null },
            { flatIndex: 1, outerIndex: 1, childIndex: 0, groupIndex: 0 },
            { flatIndex: 2, outerIndex: 1, childIndex: 1, groupIndex: 0 },
            { flatIndex: 3, outerIndex: 2, childIndex: 0, groupIndex: 1 },
        ],
    );
    assert.deepEqual(plain(result.sections), [{ title: "All", start_index: 0, end_index: 4 }]);
});

test("flat and nested topology have the same persisted identity", () => {
    const leaves = [segment("One. ", 0, 1), segment("Two.", 1, 2)];
    const flat = MetadataUtil.normalizeAppMetadata({ text_segments: leaves });
    const nested = MetadataUtil.normalizeAppMetadata({ text_segments: [[...leaves]] });

    assert.notEqual(typeof flat, "string");
    assert.notEqual(typeof nested, "string");
    assert.equal(flat.identity.textId, nested.identity.textId);
    assert.equal(flat.identity.positionId, nested.identity.positionId);
});

test("validates sections against flattened leaf count", () => {
    const result = MetadataUtil.normalizeAppMetadata({
        text_segments: [[segment("One. ", 0, 1), segment("Two.", 1, 2)]],
        sections: [
            { title: "Valid", start_index: 0, end_index: 2 },
            { title: "Too far", start_index: 0, end_index: 3 },
        ],
    });

    assert.notEqual(typeof result, "string");
    assert.deepEqual(plain(result.sections), [{ title: "Valid", start_index: 0, end_index: 2 }]);
});

test("rejects metadata versions newer than the player supports", () => {
    const tooNew = {
        version: MetadataUtil.MAX_SUPPORTED_ABR_VERSION + 1,
        text_segments: "some future shape that would fail validation",
    };
    const result = MetadataUtil.normalizeAppMetadata(tooNew);

    assert.equal(typeof result, "string");
    assert.match(result, /newer than this player supports/);
    assert.match(result, new RegExp(`version ${MetadataUtil.MAX_SUPPORTED_ABR_VERSION}`));
});

test("accepts metadata at the maximum supported version", () => {
    const result = MetadataUtil.normalizeAppMetadata({
        version: MetadataUtil.MAX_SUPPORTED_ABR_VERSION,
        text_segments: [segment("One. ", 0, 1)],
    });

    assert.notEqual(typeof result, "string");
    assert.equal(result.version, MetadataUtil.MAX_SUPPORTED_ABR_VERSION);
});

// ABR v5 requires readers to ignore unrecognized fields at every level,
// so additive producer data never prevents a file from opening.
test("ignores unrecognized fields in payload, leaves and sections", () => {
    const withExtra = (value) => ({ ...value, future_field: { anything: [1, 2] } });
    const result = MetadataUtil.normalizeAppMetadata(withExtra({
        version: 5,
        text_segments: [
            withExtra(segment("Flat. ", 0, 1)),
            [withExtra(segment("Nested.", 1, 2))],
        ],
        sections: [withExtra({ title: "All", start_index: 0, end_index: 2 })],
    }));

    assert.notEqual(typeof result, "string");
    assert.deepEqual(plain(result.textSegments.map((item) => item.text)), ["Flat. ", "Nested."]);
    assert.deepEqual(plain(result.sections), [{ title: "All", start_index: 0, end_index: 2 }]);
});

// Leaf display formatting is passed through for rendering; non-string values
// are treated as absent rather than as errors.
test("carries optional leaf fmt strings through normalization", () => {
    const result = MetadataUtil.normalizeAppMetadata({
        version: 5,
        text_segments: [
            { ...segment("It was cold.", 0, 1), fmt: "It was <i>cold</i>." },
            [{ ...segment("Plain.", 1, 2), fmt: 42 }],
        ],
    });

    assert.notEqual(typeof result, "string");
    assert.deepEqual(plain(result.textSegments.map((item) => item.fmt)), ["It was <i>cold</i>.", null]);
});

test("rejects malformed nested and timed-segment entries", () => {
    const invalidCases = [
        { raw: [], expected: "missing required field" },
        { raw: [[]], expected: "must not be an empty list" },
        { raw: [[[segment("Deep.", 0, 1)]]], expected: "must be a timed segment object" },
        { raw: [[null]], expected: "must be a timed segment object" },
        { raw: [segment(123, 0, 1)], expected: ".text must be a string" },
        { raw: [segment("Bad start.", "0", 1)], expected: ".time_start must be a finite number" },
        { raw: [segment("Bad end.", 0, Number.NaN)], expected: ".time_end must be a finite number" },
    ];

    for (const { raw, expected } of invalidCases) {
        const result = MetadataUtil.normalizeTextSegments(raw);
        assert.equal(typeof result, "string");
        assert.match(result, new RegExp(expected.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
    }
});

// ---------------------------------------------------------------------------
// Embedded images

const image = (overrides = {}) => ({
    id: "img-0001",
    leaf_index: 0,
    position: "before",
    mime: "image/jpeg",
    width: 1200,
    height: 1700,
    ...overrides,
});

// The overlay is validated entry by entry; anything malformed is dropped
// silently rather than rejecting the file.
test("normalizes the image overlay and drops malformed entries", () => {
    const overlay = MetadataUtil.normalizeImageOverlay([
        image(),
        image({ id: "img-0002", leaf_index: 1, position: "after", mime: "image/png", width: 10, height: 20 }),
        null,
        [image()],
        image({ id: "" }),
        image({ id: 7 }),
        image({ leaf_index: 2 }), // out of range
        image({ leaf_index: -1 }),
        image({ leaf_index: "0" }),
        image({ leaf_index: 0.5 }),
        image({ position: "inline" }),
        image({ mime: 42 }),
        image({ mime: "text/html" }),
        image({ width: 0 }),
        image({ height: -3 }),
        image({ width: 1.5 }),
    ], 2);

    assert.deepEqual(plain(overlay), [
        { id: "img-0001", leafIndex: 0, position: "before", mime: "image/jpeg", width: 1200, height: 1700 },
        { id: "img-0002", leafIndex: 1, position: "after", mime: "image/png", width: 10, height: 20 },
    ]);
    assert.deepEqual(plain(MetadataUtil.normalizeImageOverlay("nope", 2)), []);
});

// Overlay entries are only usable when the container holds matching bytes;
// without any container locations (eg a bare JSON payload) there are no images.
test("joins overlay images with container locations", () => {
    const raw = {
        version: 5,
        text_segments: [segment("One. ", 0, 1), segment("Two.", 1, 2)],
        images: [
            image({ id: "img-0002", leaf_index: 1, position: "after" }),
            image({ id: "missing" }),
            image({ id: "img-0001" }),
        ],
    };
    const locations = new Map([
        ["img-0001", { offset: 100, length: 50 }],
        ["img-0002", { offset: 200, length: 60 }],
    ]);

    const result = MetadataUtil.normalizeAppMetadata(raw, locations);
    assert.notEqual(typeof result, "string");
    assert.deepEqual(plain(result.images), [
        { id: "img-0002", leafIndex: 1, position: "after", mime: "image/jpeg", width: 1200, height: 1700, offset: 200, length: 60 },
        { id: "img-0001", leafIndex: 0, position: "before", mime: "image/jpeg", width: 1200, height: 1700, offset: 100, length: 50 },
    ]);
    assert.deepEqual(plain(MetadataUtil.normalizeAppMetadata(raw).images), []);
    assert.deepEqual(plain(MetadataUtil.normalizeAppMetadata({ text_segments: raw.text_segments }, locations).images), []);
});

// --- Synthetic container builders ---

const concat = (...parts) => {
    const arrays = parts.map((part) => (typeof part === "string" ? new TextEncoder().encode(part) : part));
    const out = new Uint8Array(arrays.reduce((sum, array) => sum + array.length, 0));
    let offset = 0;
    for (const array of arrays) {
        out.set(array, offset);
        offset += array.length;
    }
    return out;
};
const u32 = (value) => {
    const out = new Uint8Array(4);
    new DataView(out.buffer).setUint32(0, value, false);
    return out;
};
const u32le = (value) => {
    const out = new Uint8Array(4);
    new DataView(out.buffer).setUint32(0, value, true);
    return out;
};
const atom = (type, ...children) => {
    const body = concat(...children);
    return concat(u32(body.length + 8), type, body);
};
const VERSION_FLAGS = new Uint8Array(4);
const freeform = (mean, name, typeIndicator, payload) => atom(
    "----",
    atom("mean", VERSION_FLAGS, mean),
    atom("name", VERSION_FLAGS, name),
    atom("data", u32(typeIndicator), u32(0), payload),
);
const patternBytes = (length) => Uint8Array.from({ length }, (_, i) => (i * 7) % 251);

// File-like over a byte array that records every range read
function makeFakeFile(bytes, name) {
    const reads = [];
    return {
        name,
        size: bytes.length,
        reads,
        slice(start, end) {
            reads.push([start, end]);
            return { arrayBuffer: async () => bytes.slice(start, end).buffer };
        },
    };
}
const bytesReadWithin = (reads, start, end) => reads.reduce(
    (sum, [readStart, readEnd]) => sum + Math.max(0, Math.min(readEnd, end) - Math.max(readStart, start)),
    0,
);
const indexOfBytes = (haystack, needle) => {
    outer: for (let i = 0; i <= haystack.length - needle.length; i++) {
        for (let j = 0; j < needle.length; j++) {
            if (haystack[i + j] !== needle[j]) continue outer;
        }
        return i;
    }
    return -1;
};

const MP4_MEAN = "tts-audiobook-tool";
const abrJson = JSON.stringify({
    version: 5,
    text_segments: [segment("One. ", 0, 1), segment("Two.", 1, 2)],
    images: [image({ leaf_index: 1, position: "after" })],
});

function buildMp4(imageFirst) {
    const imagePayload = patternBytes(200 * 1024);
    const textAtom = freeform(MP4_MEAN, "audiobook-data", 1, abrJson);
    const imageAtom = freeform(MP4_MEAN, "img-0001", 13, imagePayload);
    const foreignAtom = freeform("com.apple.iTunes", "img-0001", 1, "not ours");
    const ilst = atom(
        "ilst",
        atom("\u0000nam", atom("data", u32(1), u32(0), "Title")),
        foreignAtom,
        ...(imageFirst ? [imageAtom, textAtom] : [textAtom, imageAtom]),
    );
    const meta = atom("meta", VERSION_FLAGS, atom("hdlr", new Uint8Array(25)), ilst);
    const moov = atom("moov", atom("mvhd", new Uint8Array(100)), atom("udta", meta));
    const mdat = atom("mdat", new Uint8Array(64 * 1024));
    const bytes = concat(atom("ftyp", "M4A ", u32(0)), moov, mdat);
    const imageOffset = indexOfBytes(bytes, imagePayload.subarray(0, 64));
    return { bytes, imagePayload, imageOffset, mdatOffset: bytes.length - mdat.length };
}

// Freeform atoms are identified from a small head read: the text tag payload is
// read in full, image payloads are only located, and the scan stops after ilst
// (mdat is never touched), whichever order the entries appear in.
for (const imageFirst of [true, false]) {
    test(`MP4 scan locates image atoms without reading them (image ${imageFirst ? "before" : "after"} text)`, async () => {
        const { bytes, imagePayload, imageOffset, mdatOffset } = buildMp4(imageFirst);
        const file = makeFakeFile(bytes, "book.abr.m4b");

        const entries = await MetadataUtil.readMp4Entries(file, MP4_MEAN, "audiobook-data");

        assert.equal(entries.value, abrJson);
        assert.deepEqual([...entries.images.keys()], ["img-0001"]);
        assert.deepEqual(plain(entries.images.get("img-0001")), { offset: imageOffset, length: imagePayload.length });
        // At most one read-ahead window of the 200 KiB image payload is touched
        assert.ok(bytesReadWithin(file.reads, imageOffset, imageOffset + imagePayload.length) <= 4096);
        assert.ok(file.reads.every(([start]) => start < mdatOffset));
        assert.ok(file.reads.length <= 8, `too many reads: ${file.reads.length}`);
    });
}

// End-to-end through loadAppMetadata: the normalized payload carries the image
// joined with its byte location in the file.
test("loadAppMetadata returns joined image entries for MP4", async () => {
    const { bytes, imagePayload, imageOffset } = buildMp4(false);
    const result = await MetadataUtil.loadAppMetadata(makeFakeFile(bytes, "book.abr.m4a"), null);

    assert.notEqual(typeof result, "string");
    assert.deepEqual(plain(result.images), [{
        id: "img-0001", leafIndex: 1, position: "after", mime: "image/jpeg",
        width: 1200, height: 1700, offset: imageOffset, length: imagePayload.length,
    }]);
});

const flacBlock = (type, body, isLast = false) => concat(
    new Uint8Array([(isLast ? 0x80 : 0) | type, (body.length >> 16) & 0xff, (body.length >> 8) & 0xff, body.length & 0xff]),
    body,
);
const vorbisComment = (comments) => {
    const vendor = new TextEncoder().encode("test vendor");
    const parts = [u32le(vendor.length), vendor, u32le(comments.length)];
    for (const comment of comments) {
        const encoded = new TextEncoder().encode(comment);
        parts.push(u32le(encoded.length), encoded);
    }
    return concat(...parts);
};

// FLAC images are APPLICATION blocks: "TTSA" + id + NUL + bytes. Blocks with
// other application ids are ignored, and entries after the Vorbis comment are
// still found.
test("FLAC scan locates TTSA application blocks without reading them", async () => {
    const imagePayload = patternBytes(150 * 1024);
    const otherPayload = patternBytes(100);
    const head = concat(
        "fLaC",
        flacBlock(0, new Uint8Array(34)),
        flacBlock(2, concat("XXXX", "img-0009", new Uint8Array(1), otherPayload)),
        flacBlock(4, vorbisComment(["TITLE=Book", `TTS_AUDIOBOOK_TOOL=${abrJson}`])),
    );
    const imageBlockHeaderOffset = head.length;
    const bytes = concat(
        head,
        flacBlock(2, concat("TTSA", "img-0001", new Uint8Array(1), imagePayload)),
        flacBlock(1, new Uint8Array(16), true),
        patternBytes(32 * 1024), // audio frames
    );
    const imageOffset = imageBlockHeaderOffset + 4 + "TTSA".length + "img-0001".length + 1;
    const file = makeFakeFile(bytes, "book.abr.flac");

    const entries = await MetadataUtil.readFlacEntries(file, "TTS_AUDIOBOOK_TOOL");

    assert.equal(entries.value, abrJson);
    assert.deepEqual([...entries.images.keys()], ["img-0001"]);
    assert.deepEqual(plain(entries.images.get("img-0001")), { offset: imageOffset, length: imagePayload.length });
    assert.ok(bytesReadWithin(file.reads, imageOffset, imageOffset + imagePayload.length) <= 4096);

    const result = await MetadataUtil.loadAppMetadata(file, null);
    assert.deepEqual(plain(result.images.map(({ id, offset, length }) => ({ id, offset, length }))), [
        { id: "img-0001", offset: imageOffset, length: imagePayload.length },
    ]);
});
