/**
 * Reads and decodes the custom tts-audiobook-tool metadata from a FLAC or MP4 file
 * Returns parsed hash object from the metadata, or an error string
 */
class MetadataUtil {

    // Highest ABR metadata spec version this player understands. Files
    // declaring a newer version are rejected before any field validation.
    // Unrecognized fields are ignored, as ABR v5 requires of readers.
    static MAX_SUPPORTED_ABR_VERSION = 6;

    // Single message for container detection failures, shared by every input
    // path (drag-drop, file picker, URL) so error text never depends on how
    // the file was entered. Deliberately generic: no format list or metadata
    // contract to keep accurate as detection evolves.
    static UNSUPPORTED_FILE_MESSAGE = "Unsupported file type."
        + " Use a file exported by tts-audiobook-tool.";

    // Canonical message for a valid container whose metadata tag is absent.
    // loadAppMetadata returns it for the missing-tag case, and App references
    // the same constant as its defensive fallback for falsy returns.
    static NO_ABR_METADATA_MESSAGE = "Audio file has no ABR metadata";

    // Shared message for every "metadata present but unusable" case: the
    // tag value is not valid JSON, it parses to a non-object, or it parses
    // to an object that violates the ABR contract (malformed segments,
    // missing required fields, etc.). Raw detail (parse error, payload
    // shape, or validator string) goes to the console, not the alert. The
    // too-new-version message is deliberately excluded — it carries
    // actionable guidance ("update the browser player") and stays
    // user-facing.
    static MALFORMED_METADATA_MESSAGE = "Audio file has malformed ABR metadata";

    // The source's bytes could not be obtained or parsed: a remote fetch
    // that failed (dead link, unreachable host, or a host without Range
    // support), a dead local file handle, or corrupt/truncated container
    // data. Raw error goes to the console.
    static READ_FAILURE_MESSAGE = "File or URL could not be read";

    // Scheme-less entries (e.g. "example.com/book.m4a" without http://)
    // resolve as a path under the player page, which usually names no
    // real file. AppUtil.completeUrlScheme rewrites host:port entries before
    // loading, so this covers the scheme-less entries that rewrite cannot
    // identify unambiguously; when one fails, name the likely missing
    // scheme instead of the generic read failure.
    static SCHEMELESS_URL_FAILURE_MESSAGE = "File or URL could not be read."
        + " If this is a network address, enter the full URL including"
        + " http:// or https://.";

    // The source itself could not be opened (e.g. an unparseable URL, a
    // missing file: URL, or a failed fetch), or an unexpected exception
    // escaped the load. Raw error goes to the console.
    static OPEN_FAILURE_MESSAGE = "File or URL could not be opened";

    // The end of the top-level box that held the v6 text tag. Trailing image
    // discovery starts here and is not part of loading the playable metadata.
    static #imageScanStarts = new WeakMap();

    static async openUrlSource(url, base = globalThis.document?.baseURI) {
        const resolved = new URL(url, base);
        if (resolved.protocol !== "file:") {
            return new RemoteFileLike(url);
        }
        // Local file responses may be 200 even when sent a Range header.
        // Open once and let metadata and images use Blob slices instead.
        const response = await fetch(resolved.href);
        if (!response.ok) {
            throw new Error(`Could not open local file: ${response.status}`);
        }
        return response.blob();
    }

    /**
     * Identify the audio container from its content signature rather than the
     * file name: FLAC starts with "fLaC"; MP4-family containers (M4A/M4B) are
     * ISO base media and carry "ftyp" at offset 4. Misnamed files are
     * therefore detected by what they are, and non-audio files get a clean
     * rejection instead of a confusing parse error.
     * @returns {Promise<"flac"|"mp4"|null>} null when neither signature is present
     */
    static async detectContainer(file) {
        // Exact 8-byte read: sniffing must not pull a MetadataByteReader
        // read-ahead window, which could reach into the audio/image payload.
        const head = new Uint8Array(await file.slice(0, 8).arrayBuffer());
        // latin1 maps bytes 1:1, so the ASCII signatures compare exactly.
        const decoder = new TextDecoder("latin1");
        if (head.byteLength >= 4 && decoder.decode(head.subarray(0, 4)) === "fLaC") {
            return "flac";
        }
        if (head.byteLength >= 8 && decoder.decode(head.subarray(4, 8)) === "ftyp") {
            return "mp4";
        }
        return null;
    }

    static async loadAppMetadata(file, url) {
        let rawMetadata;
        let parseError;
        const parseTextTag = (value) => {
            try {
                rawMetadata = JSON.parse(value);
            } catch (error) {
                parseError = error;
            }
            // v6 MP4 images are not in freeform tags. Future versions will be
            // rejected, so also avoid looking for any more freeform tags there.
            return !!parseError || (Number.isInteger(rawMetadata?.version) && rawMetadata.version >= 6);
        };

        let entries;
        let isFlac;
        try {
            if (!file && url) {
                file = await MetadataUtil.openUrlSource(url);
            }
            const container = await MetadataUtil.detectContainer(file);
            if (!container) {
                return MetadataUtil.UNSUPPORTED_FILE_MESSAGE;
            }
            isFlac = container === "flac";
            entries = isFlac
                ? await MetadataUtil.readFlacEntries(file, "TTS_AUDIOBOOK_TOOL")
                : await MetadataUtil.readMp4Entries(file, "tts-audiobook-tool", "audiobook-data", parseTextTag);
        } catch (error) {
            console.error("Error reading audiobook data", error);
            if (url && !AppUtil.hasAbsoluteScheme(url)) {
                return MetadataUtil.SCHEMELESS_URL_FAILURE_MESSAGE;
            }
            return MetadataUtil.READ_FAILURE_MESSAGE;
        }
        if (!entries.value) {
            return MetadataUtil.NO_ABR_METADATA_MESSAGE;
        }
        if (isFlac) {
            parseTextTag(entries.value);
        }
        if (parseError) {
            console.error("Couldn't parse ABR metadata tag", parseError);
            return MetadataUtil.MALFORMED_METADATA_MESSAGE;
        }

        // A too-new spec version keeps its own actionable message; everything
        // normalizeAppMetadata rejects beyond that is field-validation detail
        // that goes to the console behind one generic message.
        if (Number.isInteger(rawMetadata?.version)
            && rawMetadata.version > MetadataUtil.MAX_SUPPORTED_ABR_VERSION) {
            return MetadataUtil.abrVersionTooNewMessage(rawMetadata.version);
        }

        const trailingImages = !isFlac && rawMetadata?.version === 6;
        const metadata = MetadataUtil.normalizeAppMetadata(rawMetadata,
            trailingImages ? null : entries.images, { trailingImages });
        // Both rejection shapes surface as the shared malformed message:
        // the non-object payload is already logged inside
        // normalizeAppMetadata, and the field-validation detail is logged
        // here since nothing else sees it.
        if (typeof metadata === "string") {
            if (metadata !== MetadataUtil.MALFORMED_METADATA_MESSAGE) {
                console.error("Invalid ABR metadata", metadata);
            }
            return MetadataUtil.MALFORMED_METADATA_MESSAGE;
        }
        if (trailingImages && typeof metadata !== "string" && metadata.images.length) {
            MetadataUtil.#imageScanStarts.set(metadata, entries.scanStart);
        }
        return metadata;
    }

    /**
     * Actionable message for files declaring a spec version this player
     * doesn't understand. Shared by the guard in normalizeAppMetadata and
     * the pre-normalize check in loadAppMetadata so both render identically.
     */
    static abrVersionTooNewMessage(version) {
        return `This file uses ABR metadata version ${version},`
            + ` which is newer than this player supports`
            + ` (up to version ${MetadataUtil.MAX_SUPPORTED_ABR_VERSION}).`
            + ` Update the browser player.`;
    }

    /**
     * @param {Object} rawMetadata - parsed ABR JSON payload
     * @param {Map|Object|null} imageLocations - container image entries, id -> {offset, length}
     * @param {Object} options - v6 MP4 placements precede their byte locations
     */
    static normalizeAppMetadata(rawMetadata, imageLocations = null,
        { trailingImages = false } = {}) {

        if (!rawMetadata || typeof rawMetadata !== "object" || Array.isArray(rawMetadata)) {
            console.error("ABR metadata payload is not an object:",
                rawMetadata === null ? "null" : (Array.isArray(rawMetadata) ? "array" : typeof rawMetadata));
            return MetadataUtil.MALFORMED_METADATA_MESSAGE
        }

        // Reject newer-spec files before touching any other field, so unknown
        // future shapes can't trigger parse/validation errors first.
        if (Number.isInteger(rawMetadata["version"])
            && rawMetadata["version"] > MetadataUtil.MAX_SUPPORTED_ABR_VERSION) {
            return MetadataUtil.abrVersionTooNewMessage(rawMetadata["version"]);
        }

        const textSegmentResult = MetadataUtil.normalizeTextSegments(rawMetadata["text_segments"]);
        if (typeof textSegmentResult === "string") {
            return textSegmentResult;
        }
        const { textSegments, textSegmentGroups } = textSegmentResult;

        const version = Number.isInteger(rawMetadata["version"]) && rawMetadata["version"] >= 1
            ? rawMetadata["version"]
            : 1;

        const title = (typeof rawMetadata["title"] === "string")
            ? rawMetadata["title"]
            : "";

        const bookmarks = Array.isArray(rawMetadata["bookmarks"])
            ? rawMetadata["bookmarks"].map((index) => parseInt(index)).filter((index) => Number.isInteger(index))
            : [];

        const rawText = MetadataUtil.decodeLegacyRawText(rawMetadata["raw_text"]);
        const hasBreakAudio = (rawMetadata["has_section_break_audio"] === true);
        const projectSnapshot = MetadataUtil.normalizeProjectSnapshot(rawMetadata["project_snapshot"]);
        const sections = MetadataUtil.normalizeSections(rawMetadata["sections"], textSegments.length);
        const identity = MetadataUtil.makePlaybackIdentity(textSegments);
        let images = [];
        try {
            const overlay = MetadataUtil.normalizeImageOverlay(rawMetadata["images"], textSegments.length);
            images = trailingImages ? overlay : MetadataUtil.joinImageLocations(overlay, imageLocations);
        } catch (error) {
            // Never reject the file because of images
            console.warn("Ignoring malformed image metadata", error);
        }

        return {
            title,
            version,
            rawText,
            textSegments,
            textSegmentGroups,
            bookmarks,
            hasBreakAudio,
            projectSnapshot,
            sections,
            identity,
            images,

            // Backward-compatible aliases for existing callers during transition.
            "raw_text": rawText,
            "text_segments": textSegments,
            "has_section_break_audio": hasBreakAudio,
            "project_snapshot": projectSnapshot,
        }
    }

    /**
     * Normalize the ABR wire representation into one flat, leaf-indexed playback
     * sequence plus lightweight ranges for entries that were explicitly nested.
     * Bookmarks and sections in ABR v4+ use these flattened leaf indices.
     */
    static normalizeTextSegments(rawTextSegments) {
        if (!Array.isArray(rawTextSegments) || rawTextSegments.length === 0) {
            return "ABR metadata missing required field 'text_segments'";
        }

        const textSegments = [];
        const textSegmentGroups = [];

        const addLeaf = (rawSegment, outerIndex, childIndex, groupIndex) => {
            const path = childIndex === null
                ? `text_segments[${outerIndex}]`
                : `text_segments[${outerIndex}][${childIndex}]`;

            if (!rawSegment || typeof rawSegment !== "object" || Array.isArray(rawSegment)) {
                return `${path} must be a timed segment object`;
            }
            if (typeof rawSegment.text !== "string") {
                return `${path}.text must be a string`;
            }

            const timeStart = rawSegment.time_start;
            const timeEnd = rawSegment.time_end;
            if (typeof timeStart !== "number" || !Number.isFinite(timeStart)) {
                return `${path}.time_start must be a finite number`;
            }
            if (typeof timeEnd !== "number" || !Number.isFinite(timeEnd)) {
                return `${path}.time_end must be a finite number`;
            }
            const flatIndex = textSegments.length;
            textSegments.push({
                text: rawSegment.text,
                // Optional display formatting; validated when rendered (TextFormat)
                fmt: typeof rawSegment.fmt === "string" ? rawSegment.fmt : null,
                time_start: timeStart,
                time_end: timeEnd,
                playable: timeEnd > timeStart,
                flatIndex,
                outerIndex,
                childIndex,
                groupIndex,
            });
            return "";
        };

        for (const [outerIndex, rawEntry] of rawTextSegments.entries()) {
            if (!Array.isArray(rawEntry)) {
                const error = addLeaf(rawEntry, outerIndex, null, null);
                if (error) {
                    return error;
                }
                continue;
            }

            if (rawEntry.length === 0) {
                return `text_segments[${outerIndex}] must not be an empty list`;
            }

            const groupIndex = textSegmentGroups.length;
            const startIndex = textSegments.length;
            for (const [childIndex, rawSegment] of rawEntry.entries()) {
                const error = addLeaf(rawSegment, outerIndex, childIndex, groupIndex);
                if (error) {
                    return error;
                }
            }
            const endIndex = textSegments.length;
            textSegmentGroups.push({
                groupIndex,
                outerIndex,
                startIndex,
                endIndex,
                leafCount: endIndex - startIndex,
            });
        }

        return { textSegments, textSegmentGroups };
    }

    static decodeLegacyRawText(rawTextBase64) {
        let rawText = "";
        if (!rawTextBase64 || typeof rawTextBase64 !== "string") {
            return rawText;
        }

        try {
            const binaryStr = atob(rawTextBase64.replace(/_/g, '/').replace(/-/g, '+'));
            const bytes = new Uint8Array(binaryStr.length);
            for (let i = 0; i < binaryStr.length; i++) {
                bytes[i] = binaryStr.charCodeAt(i);
            }
            // eslint-disable-next-line
            const decompressed = pako.inflate(bytes);
            rawText = new TextDecoder('utf-8').decode(decompressed) || "";
        } catch (error) {
            console.warn("Couldn't decode legacy raw_text field", error);
        }

        return rawText;
    }

    static normalizeProjectSnapshot(projectSnapshot) {
        if (!projectSnapshot || typeof projectSnapshot !== "object" || Array.isArray(projectSnapshot)) {
            return {};
        }
        return projectSnapshot;
    }

    static normalizeSections(rawSections, textSegmentCount) {
        if (!Array.isArray(rawSections)) {
            return [];
        }

        const sections = [];
        for (const rawSection of rawSections) {
            if (!rawSection || typeof rawSection !== "object" || Array.isArray(rawSection)) {
                continue;
            }

            const title = (typeof rawSection.title === "string") ? rawSection.title : "";
            const startIndex = parseInt(rawSection.start_index);
            const endIndex = parseInt(rawSection.end_index);

            if (!Number.isInteger(startIndex) || !Number.isInteger(endIndex)) {
                continue;
            }
            if (startIndex < 0 || endIndex < startIndex || endIndex > textSegmentCount) {
                continue;
            }

            sections.push({
                title,
                start_index: startIndex,
                end_index: endIndex,
            });
        }

        return sections;
    }

    /**
     * Validates the optional top-level `images` overlay. Malformed entries are
     * dropped silently. Returns [{id, leafIndex, position, mime, width, height,
     * page?}] in overlay order.
     */
    static normalizeImageOverlay(rawImages, textSegmentCount) {
        if (!Array.isArray(rawImages)) {
            return [];
        }

        const images = [];
        for (const raw of rawImages) {
            if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
                continue;
            }
            const { id, leaf_index: leafIndex, position, mime, width, height } = raw;
            if (typeof id !== "string" || id === "") {
                continue;
            }
            if (!Number.isInteger(leafIndex) || leafIndex < 0 || leafIndex >= textSegmentCount) {
                continue;
            }
            if (position !== "before" && position !== "after") {
                continue;
            }
            if (typeof mime !== "string" || !mime.toLowerCase().startsWith("image/")) {
                continue;
            }
            if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
                continue;
            }
            const image = { id, leafIndex, position, mime, width, height };
            // Optional image page (a card of its own at a section edge); a
            // malformed value is dropped, never the entry
            if (Number.isInteger(raw.page) && raw.page > 0) {
                image.page = raw.page;
            }
            images.push(image);
        }
        return images;
    }

    /**
     * Joins overlay entries with their container byte locations, dropping
     * entries without a usable container entry.
     * @param {Map|Object|null} imageLocations - id -> {offset, length}
     */
    static joinImageLocations(overlayImages, imageLocations) {
        if (!imageLocations || overlayImages.length === 0) {
            return [];
        }
        const getLocation = (id) => (typeof imageLocations.get === "function")
            ? imageLocations.get(id)
            : (Object.hasOwn(imageLocations, id) ? imageLocations[id] : undefined);

        const images = [];
        for (const image of overlayImages) {
            const location = getLocation(image.id);
            if (!location || !Number.isInteger(location.offset) || location.offset < 0
                || !Number.isInteger(location.length) || location.length <= 0) {
                continue;
            }
            images.push({ ...image, offset: location.offset, length: location.length });
        }
        return images;
    }

    static makePlaybackIdentity(textSegments) {
        const textIdentity = MetadataUtil.makeTextIdentity(textSegments);
        const timelineIdentity = MetadataUtil.makeTimelineIdentity(textSegments, textIdentity);
        return {
            textId: Util.getObjectHash(textIdentity),
            positionId: Util.getObjectHash(timelineIdentity),
            textIdentity,
            timelineIdentity,
        };
    }

    static makeTextIdentity(textSegments) {
        return {
            kind: "browser-player-bookmark-text-v1",
            texts: textSegments.map((segment) => MetadataUtil.normalizeIdentityText(segment.text)),
        };
    }

    static makeTimelineIdentity(textSegments, textIdentity) {
        const playableRange = MetadataUtil.getPlayableRange(textSegments);
        return {
            kind: "browser-player-position-timeline-v1",
            textIdentity,
            playableStartIndex: playableRange.startIndex,
            playableEndIndex: playableRange.endIndex,
            duration: MetadataUtil.roundIdentityTime(playableRange.duration),
        };
    }

    static getPlayableRange(textSegments) {
        let startIndex = -1;
        let endIndex = -1;
        let duration = 0;

        for (let i = 0; i < textSegments.length; i++) {
            const segment = textSegments[i] || {};
            const timeStart = MetadataUtil.parseFiniteNumber(segment.time_start);
            const timeEnd = MetadataUtil.parseFiniteNumber(segment.time_end);
            if (timeEnd > timeStart) {
                if (startIndex < 0) {
                    startIndex = i;
                }
                endIndex = i + 1;
                duration = Math.max(duration, timeEnd);
            }
        }

        return { startIndex, endIndex, duration };
    }

    static normalizeIdentityText(text) {
        return (typeof text === "string") ? text : "";
    }

    static parseFiniteNumber(value) {
        const number = Number(value);
        return Number.isFinite(number) ? number : 0;
    }

    static roundIdentityTime(seconds) {
        return Math.round(MetadataUtil.parseFiniteNumber(seconds) * 100) / 100;
    }

    /**
     * Returns the MP4 text tag value or null, or throws error.
     */
    static async findCustomMp4Tag(file, targetMean, targetTagName) {
        const entries = await MetadataUtil.readMp4Entries(file, targetMean, targetTagName);
        return entries.value;
    }

    /**
     * Scans moov/udta/meta/ilst for freeform ('----') atoms with the given mean.
     *
     * Only a small head of each freeform atom is read (mean, name and the data
     * sub-atom header). The payload is read only for the text tag. Other names
     * are recorded as embedded image entries by payload location, unread.
     *
     * Returns { value: string|null, images: Map<id, {offset, length}> }, or throws.
     */
    static async readMp4Entries(file, targetMean, targetTagName, stopAfterValue = null) {

        const reader = new MetadataByteReader(file);
        const textDecoder = new TextDecoder('utf-8');
        const CONTAINER_ATOMS = new Set(["moov", "udta", "meta", "ilst"]);
        const state = { value: null, images: new Map(), done: false, scanStart: null };

        async function parseFreeformAtom(contentStart, contentEnd, topLevelEnd) {
            const contentSize = contentEnd - contentStart;
            if (contentSize <= 0) {
                return;
            }
            let head = await reader.read(contentStart, Math.min(contentSize, MetadataUtil.FREEFORM_HEAD_SIZE), topLevelEnd);
            let parsed = MetadataUtil.parseFreeformHead(head, contentSize, textDecoder);
            if (parsed.needBytes) {
                // Headers don't fit the default head; retry once with a bounded larger read
                if (parsed.needBytes > MetadataUtil.FREEFORM_HEAD_MAX_SIZE) {
                    return;
                }
                head = await reader.read(contentStart, parsed.needBytes, topLevelEnd);
                parsed = MetadataUtil.parseFreeformHead(head, contentSize, textDecoder);
                if (parsed.needBytes) {
                    return;
                }
            }
            if (parsed.mean !== targetMean || !parsed.name || !parsed.data) {
                return;
            }

            const payloadOffset = contentStart + parsed.data.payloadOffset;
            const payloadLength = Math.min(parsed.data.payloadLength, contentEnd - payloadOffset);
            if (parsed.name === targetTagName) {
                // Type '1' indicates UTF-8 encoded string
                const typeIndicator = parsed.data.typeIndicator;
                const isUtf8 = (typeIndicator >> 24) === 1 || typeIndicator === 1;
                if (state.value === null && isUtf8 && payloadLength >= 0) {
                    const bytes = await reader.read(payloadOffset, payloadLength, topLevelEnd);
                    state.value = textDecoder.decode(bytes);
                    if (stopAfterValue?.(state.value)) {
                        state.done = true;
                        state.scanStart = topLevelEnd;
                    }
                }
            } else if (payloadLength > 0 && !state.images.has(parsed.name)) {
                state.images.set(parsed.name, { offset: payloadOffset, length: payloadLength });
            }
        }

        async function parseAtoms(start, end, topLevelEnd = null) {
            let offset = start;
            while (!state.done && offset + 8 <= Math.min(end, file.size)) {
                // At top level, only read the header: read-ahead could pull in
                // mdat payload or even the trailing images in a small file.
                const atom = await MetadataUtil.readMp4Header(
                    (at, length) => reader.read(at, length, topLevelEnd ?? at + length),
                    offset, Math.min(end, file.size), textDecoder);
                if (!atom) {
                    break;
                }
                const { type, size, headerSize } = atom;
                let contentStart = offset + headerSize;
                const contentEnd = Math.min(offset + size, end, file.size);
                const readAheadEnd = topLevelEnd ?? contentEnd;

                if (type === "----") {
                    await parseFreeformAtom(contentStart, contentEnd, readAheadEnd);
                } else if (CONTAINER_ATOMS.has(type)) {
                    if (type === 'meta') {
                        // The 'meta' atom has a 4-byte version/flags field after the type
                        contentStart += 4;
                    }
                    await parseAtoms(contentStart, contentEnd, readAheadEnd);
                    if (type === "ilst") {
                        // All legacy tags live in this ilst; no need to scan further.
                        state.done = true;
                    }
                }
                // else, skip unknown/uninteresting atom content
                offset += size;
            }
        }

        try {
            await parseAtoms(0, file.size);
        } catch (error) {
            // Never reject a file over trouble past its text tag (eg image entries)
            if (state.value === null) {
                throw error;
            }
            console.warn("Stopped MP4 tag scan early", error);
        }
        return { value: state.value, images: state.images, scanStart: state.scanStart };
    }

    static async readMp4Header(read, offset, end, textDecoder) {
        if (end - offset < 8) {
            return null;
        }
        const header = await read(offset, 8);
        if (header.byteLength !== 8) {
            return null;
        }
        let size = new DataView(header.buffer, header.byteOffset, 8).getUint32(0, false);
        const type = textDecoder.decode(header.subarray(4, 8));
        let headerSize = 8;
        const extendsToEnd = size === 0;
        if (size === 1) {
            headerSize = 16;
            if (end - offset < headerSize) {
                return null;
            }
            const extended = await read(offset + 8, 8);
            if (extended.byteLength !== 8) {
                return null;
            }
            size = Number(new DataView(extended.buffer, extended.byteOffset, 8).getBigUint64(0, false));
        } else if (extendsToEnd) {
            size = end - offset;
        }
        if (size < headerSize || !Number.isSafeInteger(offset + size)) {
            throw new Error(`Invalid MP4 box size ${size} for type ${type} at offset ${offset}`);
        }
        return { type, size, headerSize, extendsToEnd };
    }

    static #IMAGE_UUID = new Uint8Array([
        0x9d, 0x15, 0xd2, 0x35, 0xe4, 0x21, 0x4b, 0xcf,
        0xae, 0xda, 0xdb, 0x1b, 0xf4, 0x6c, 0xe5, 0x96,
    ]);
    static #MAX_IMAGE_INDEX_BYTES = 1024 * 1024;
    static #MAX_TRAILING_BOXES = 1024;

    /**
     * Resolve v6 MP4 image locations for metadata returned by loadAppMetadata.
     * Call after rendering the text, with the same source. Returns absolute
     * byte locations keyed by overlay image id, or null when unavailable.
     * Range I/O and cancellation errors can reject this optional operation.
     */
    static async resolveAppMetadataImages(file, metadata, { signal } = {}) {
        let offset = MetadataUtil.#imageScanStarts.get(metadata);
        if (!Number.isSafeInteger(offset)) {
            return null;
        }
        const read = async (at, length) => {
            signal?.throwIfAborted();
            const buffer = typeof file.readRange === "function"
                ? await file.readRange(at, at + length, { signal })
                : await file.slice(at, at + length).arrayBuffer();
            signal?.throwIfAborted();
            return new Uint8Array(buffer);
        };
        const decoder = new TextDecoder('utf-8');
        for (let i = 0; i < MetadataUtil.#MAX_TRAILING_BOXES; i++) {
            const box = await MetadataUtil.readMp4Header(read, offset, file.size, decoder);
            if (!box || box.extendsToEnd || offset + box.size > file.size) {
                break;
            }
            const end = offset + box.size;
            const uuidStart = offset + box.headerSize;
            if (box.type === "uuid" && end - uuidStart >= 16) {
                const uuid = await read(uuidStart, 16);
                if (uuid.length === 16 && uuid.every((byte, j) => byte === MetadataUtil.#IMAGE_UUID[j])) {
                    return MetadataUtil.readMp4ImageIndex(read, uuidStart + 16, end, metadata.images);
                }
            }
            // In particular, seek over mdat without reading any of its body.
            offset = end;
        }
        return null;
    }

    static async readMp4ImageIndex(read, offset, end, images) {
        if (end - offset < 8) {
            return null;
        }
        const header = await read(offset, 8);
        if (header.byteLength !== 8) {
            return null;
        }
        const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
        const layoutVersion = view.getUint32(0, false);
        const indexSize = view.getUint32(4, false);
        const indexStart = offset + 8;
        if (layoutVersion !== 1 || !indexSize || indexSize > MetadataUtil.#MAX_IMAGE_INDEX_BYTES
            || indexSize > end - indexStart) {
            return null;
        }
        const bytes = await read(indexStart, indexSize);
        if (bytes.length !== indexSize) {
            return null;
        }
        let entries;
        try {
            entries = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
        } catch {
            return null;
        }
        if (!Array.isArray(entries)) {
            return null;
        }
        const locations = new Map();
        const wanted = new Set(images.map(({ id }) => id));
        const imageStart = indexStart + indexSize;
        const imageBytes = end - imageStart;
        for (const entry of entries) {
            if (!Array.isArray(entry) || entry.length !== 3) {
                continue;
            }
            const [id, relativeOffset, length] = entry;
            if (!wanted.has(id) || locations.has(id)
                || !Number.isSafeInteger(relativeOffset) || relativeOffset < 0 || relativeOffset > imageBytes
                || !Number.isSafeInteger(length) || length <= 0 || length > imageBytes - relativeOffset) {
                continue;
            }
            locations.set(id, { offset: imageStart + relativeOffset, length });
        }
        return locations.size ? locations : null;
    }

    static FREEFORM_HEAD_SIZE = 1024;
    static FREEFORM_HEAD_MAX_SIZE = 64 * 1024;

    /**
     * Parses the 'mean', 'name' and 'data' sub-atom headers from the start of
     * a '----' atom's content.
     *
     * @param {Uint8Array} bytes - leading bytes of the atom content
     * @param {number} contentSize - full size of the atom content
     * @returns {{mean, name, data: {typeIndicator, payloadOffset, payloadLength}|null}
     *     | {needBytes: number}} offsets relative to the content start; needBytes
     *     when the headers extend past `bytes`
     */
    static parseFreeformHead(bytes, contentSize, textDecoder) {
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        let mean = null;
        let name = null;
        let data = null;
        let pos = 0;

        while (pos + 8 <= contentSize) {
            if (pos + 8 > bytes.byteLength) {
                return { needBytes: pos + 8 };
            }
            const size = view.getUint32(pos, false);
            const type = textDecoder.decode(bytes.subarray(pos + 4, pos + 8));
            if (size < 8) {
                break; // Malformed; ignore the rest of this atom
            }

            if (type === "mean" || type === "name") {
                if (pos + size > bytes.byteLength) {
                    if (pos + size > contentSize) {
                        break;
                    }
                    return { needBytes: pos + size };
                }
                // Skip the 4-byte version/flags field
                const value = size > 12 ? textDecoder.decode(bytes.subarray(pos + 12, pos + size)) : "";
                if (type === "mean") {
                    mean = value;
                } else {
                    name = value;
                }
            } else if (type === "data" && data === null) {
                // Data atom: type indicator (4 bytes), locale (4 bytes), payload
                if (size < 16) {
                    break;
                }
                if (pos + 16 > bytes.byteLength) {
                    if (pos + 16 > contentSize) {
                        break;
                    }
                    return { needBytes: pos + 16 };
                }
                data = {
                    typeIndicator: view.getUint32(pos + 8, false),
                    payloadOffset: pos + 16,
                    payloadLength: size - 16,
                };
            }

            if (mean !== null && name !== null && data !== null) {
                break;
            }
            pos += size;
        }

        return { mean, name, data };
    }

    /**
     * Using the given file handle,
     * returns a FLAC file's metadata value for the given tag name,
     * or null if not found. Throws on error.
     */
    static async findCustomFlacTag(file, tagName) {
        const entries = await MetadataUtil.readFlacEntries(file, tagName);
        return entries.value;
    }

    /**
     * Walks the FLAC metadata blocks. Reads the Vorbis comment tag value and
     * records APPLICATION "TTSA" image blocks by payload location, unread.
     *
     * Returns { value: string|null, images: Map<id, {offset, length}> }, or throws.
     */
    static async readFlacEntries(file, tagName) {

        const reader = new MetadataByteReader(file);
        const textDecoder = new TextDecoder('utf-8');
        const state = { value: null, images: new Map() };

        // Confirm "fLaC" marker (4 bytes)
        const marker = await reader.read(0, 4);
        if (textDecoder.decode(marker) !== "fLaC") {
            throw new Error("Missing 'fLaC' marker");
        }
        let offset = 4;

        try {
            let isLastMetadataBlock = false;
            while (!isLastMetadataBlock) {

                // Read metadata block header (4 bytes)
                const header = await reader.read(offset, 4);
                if (header.byteLength < 4) {
                    throw new Error("Unexpected end of file while reading metadata block header");
                }
                offset += 4;

                isLastMetadataBlock = (header[0] & 0x80) !== 0; // MSB
                const blockType = header[0] & 0x7F; // 7 LSBs
                // Three bytes, big-endian
                const blockLength = (header[1] << 16) | (header[2] << 8) | header[3];

                if (blockType === 4 && state.value === null) { // VORBIS_COMMENT block
                    const block = await reader.read(offset, blockLength);
                    if (block.byteLength < blockLength) {
                        throw new Error("VORBIS_COMMENT block length exceeds file size.");
                    }
                    const blockView = new DataView(block.buffer, block.byteOffset, block.byteLength);
                    state.value = MetadataUtil.parseVorbisCommentBlock(blockView, tagName, textDecoder);
                } else if (blockType === 2) { // APPLICATION block
                    const entry = await MetadataUtil.readFlacImageEntry(reader, offset, blockLength, textDecoder);
                    if (entry && !state.images.has(entry.id)) {
                        state.images.set(entry.id, { offset: entry.offset, length: entry.length });
                    }
                }

                // Move to the next block
                offset += blockLength;

                if (offset > file.size && !isLastMetadataBlock) {
                    throw new Error("File ended prematurely before last metadata block flag.");
                }
                if (offset === file.size && !isLastMetadataBlock) {
                    console.warn("Reached end of file, but last metadata block flag was not set. Assuming no more metadata.");
                    break;
                }
            }
        } catch (error) {
            // Never reject a file over trouble past its text tag (eg image entries)
            if (state.value === null) {
                throw error;
            }
            console.warn("Stopped FLAC metadata scan early", error);
        }

        return { value: state.value, images: state.images };
    }

    static FLAC_IMAGE_APP_ID = "TTSA";

    /**
     * Reads the head of an APPLICATION block: "TTSA" + UTF-8 image id + 0x00 + image bytes.
     * Returns { id, offset, length } of the image bytes, or null for other blocks.
     */
    static async readFlacImageEntry(reader, blockOffset, blockLength, textDecoder) {
        if (blockLength < 7) {
            return null;
        }
        let head = await reader.read(blockOffset, Math.min(blockLength, 256));
        if (head.byteLength < 7 || textDecoder.decode(head.subarray(0, 4)) !== MetadataUtil.FLAC_IMAGE_APP_ID) {
            return null;
        }
        let nulIndex = head.indexOf(0, 4);
        if (nulIndex < 0 && blockLength > head.byteLength) {
            head = await reader.read(blockOffset, Math.min(blockLength, 4096));
            nulIndex = head.indexOf(0, 4);
        }
        // Require a non-empty id and at least one image byte
        if (nulIndex <= 4 || nulIndex + 1 >= blockLength) {
            return null;
        }
        const id = textDecoder.decode(head.subarray(4, nulIndex));
        return { id, offset: blockOffset + nulIndex + 1, length: blockLength - (nulIndex + 1) };
    }

    static parseVorbisCommentBlock(dataView, targetTagName, textDecoder) {
        let currentPosition = 0; // Position within this VORBIS_COMMENT block's data

        // --- Vendor String ---
        // Vendor length (4 bytes, Little Endian)
        if (currentPosition + 4 > dataView.byteLength) throw new Error("Vorbis block too short for vendor length.");
        const vendorLength = dataView.getUint32(currentPosition, true); // true for little-endian
        currentPosition += 4;

        // Skip vendor string
        if (currentPosition + vendorLength > dataView.byteLength) throw new Error("Vorbis block too short for vendor string.");
        // const vendorString = textDecoder.decode(new Uint8Array(dataView.buffer, dataView.byteOffset + currentPosition, vendorLength));
        // console.log("Vendor String:", vendorString);
        currentPosition += vendorLength;

        // --- User Comment List ---
        // Number of comments (4 bytes, Little Endian)
        if (currentPosition + 4 > dataView.byteLength) throw new Error("Vorbis block too short for comment count.");
        const numComments = dataView.getUint32(currentPosition, true);
        currentPosition += 4;
        // console.log(`Number of comments: ${numComments}`);

        for (let i = 0; i < numComments; i++) {
            // Length of comment (4 bytes, Little Endian)
            if (currentPosition + 4 > dataView.byteLength) throw new Error(`Vorbis block too short for comment ${i} length.`);
            const commentLength = dataView.getUint32(currentPosition, true);
            // console.log("comment length", commentLength)
            currentPosition += 4;

            // Comment string (UTF-8)
            if (currentPosition + commentLength > dataView.byteLength) throw new Error(`Vorbis block too short for comment ${i} data.`);
            const commentBytes = new Uint8Array(dataView.buffer, dataView.byteOffset + currentPosition, commentLength);
            const commentString = textDecoder.decode(commentBytes);
            currentPosition += commentLength;

            // console.log("Comment:", commentString);
            const [partOne, ...rest] = commentString.split("=");
            if (partOne.toUpperCase() === targetTagName.toUpperCase() && rest.length > 0) {
                const partTwo = rest.join("=")
                // console.log(`Found target tag "${targetTagName}" with value "${partTwo}"`);
                return partTwo; // Return the value of the tag
            }

        }
        return null; // Target tag not found in this block
    }
}

// -------------------------------------------------------------------------------------------------

/**
 * Sequential reader over a File (or RemoteFileLike) with a small read-ahead window.
 *
 * Neighbouring small reads (atom/block headers) are served from one cached window,
 * which keeps HTTP Range request counts low in URL mode. Reads larger than the window
 * are fetched exactly and not cached.
 * Returned Uint8Arrays may be shorter than requested at end of file.
 */
class MetadataByteReader {

    static WINDOW_SIZE = 4096;

    constructor(file) {
        this.file = file;
        this.cacheOffset = 0;
        this.cache = new Uint8Array(0);
        this.readCount = 0;
    }

    async read(offset, length, readAheadEnd = Infinity) {
        if (offset < 0 || length < 0) {
            throw new Error(`Invalid read: offset ${offset}, length ${length}`);
        }
        const size = Math.min(this.file.size, readAheadEnd);
        if (offset >= size || length === 0) {
            return new Uint8Array(0);
        }
        length = Math.min(length, size - offset);

        const cacheStart = offset - this.cacheOffset;
        if (cacheStart >= 0 && cacheStart + length <= this.cache.byteLength) {
            return this.cache.subarray(cacheStart, cacheStart + length);
        }

        const fetchLength = Math.min(Math.max(length, MetadataByteReader.WINDOW_SIZE), size - offset);
        const buffer = await this.file.slice(offset, offset + fetchLength).arrayBuffer();
        this.readCount += 1;
        const bytes = new Uint8Array(buffer);
        if (length <= MetadataByteReader.WINDOW_SIZE) {
            this.cacheOffset = offset;
            this.cache = bytes;
        }
        return bytes.subarray(0, Math.min(length, bytes.byteLength));
    }
}

// -------------------------------------------------------------------------------------------------

/**
 * Adapter to use urls like Files.
 *
 * The size starts as an upper bound; it is learned from Content-Range when
 * exposed by CORS. No preliminary HEAD request is needed.
 */
class RemoteFileLike {

    constructor(url) {
        this.url = url;
        this.size = Number.MAX_SAFE_INTEGER;
    }

    slice(start = 0, end = Infinity, options) {
        return new RemoteBlob(this, start, end, options);
    }

    async readRange(start, end = Infinity, { signal, priority } = {}) {
        signal?.throwIfAborted();
        if (!Number.isSafeInteger(start) || start < 0
            || (end !== Infinity && (!Number.isSafeInteger(end) || end < 0))) {
            throw new Error(`Invalid byte range: ${start}-${end}`);
        }
        if (this.size !== Number.MAX_SAFE_INTEGER) {
            end = Math.min(end, this.size);
        }
        if (start >= end) {
            return new ArrayBuffer(0);
        }
        const rangeVal = end === Infinity ? `bytes=${start}-` : `bytes=${start}-${end - 1}`;
        const res = await fetch(this.url, { headers: { Range: rangeVal }, signal, priority });
        const cancelBody = () => { void res.body?.cancel().catch(() => {}); };
        const rejectRange = (message) => {
            cancelBody();
            throw new Error(message);
        };
        // Do not consume a 200 body: it may be the entire audiobook.
        if (res.status !== 206 && res.status !== 416) {
            rejectRange(`Range request failed: expected HTTP 206, got ${res.status}`);
        }
        const contentRange = res.headers.get("Content-Range");
        const matchesSize = (size) => Number.isSafeInteger(size)
            && (this.size === Number.MAX_SAFE_INTEGER || this.size === size);
        if (res.status === 416) {
            if (contentRange !== null) {
                const match = /^bytes \*\/(\d+)$/i.exec(contentRange);
                const size = match ? Number(match[1]) : NaN;
                if (!matchesSize(size) || start < size) {
                    rejectRange("Invalid Content-Range for HTTP 416");
                }
                this.size = size;
            }
            cancelBody();
            return new ArrayBuffer(0);
        }
        let expectedLength;
        let size;
        if (contentRange !== null) {
            const match = /^bytes (\d+)-(\d+)\/(\d+|\*)$/i.exec(contentRange);
            if (!match) {
                rejectRange("Malformed Content-Range for HTTP 206");
            }
            const first = Number(match[1]);
            const last = Number(match[2]);
            size = match[3] === "*" ? undefined : Number(match[3]);
            const knownSize = size ?? this.size;
            if (first !== start || !Number.isSafeInteger(last + 1) || last < first || last >= end
                || (size !== undefined && !matchesSize(size))
                || (knownSize !== Number.MAX_SAFE_INTEGER && last + 1 !== Math.min(end, knownSize))) {
                rejectRange("Content-Range does not match the requested byte range");
            }
            expectedLength = last - first + 1;
        } else if (this.size !== Number.MAX_SAFE_INTEGER) {
            expectedLength = end - start;
        }
        const buffer = await res.arrayBuffer();
        if (!buffer.byteLength || buffer.byteLength > end - start
            || (expectedLength !== undefined && buffer.byteLength !== expectedLength)) {
            throw new Error("HTTP 206 body length does not match the byte range");
        }
        if (size !== undefined) {
            this.size = size;
        }
        return buffer;
    }
}

/**
 * RemoteFileLike helper class
 */
class RemoteBlob {
    constructor(remote, start, end, options) {
        this.remote = remote;
        this.start = Math.max(0, start);
        this.end = end;
        this.options = options;
    }

    async arrayBuffer() {
        return this.remote.readRange(this.start, this.end, this.options);
    }

    async text() {
        const ab = await this.arrayBuffer();
        return new TextDecoder().decode(ab);
    }

    async* stream(chunk = 64 * 1024) {
        let offset = this.start;
        while (true) {
            const next = offset + chunk;
            const buf = await this.remote.readRange(offset, next);
            if (buf.byteLength === 0) break;   // EOF
            yield new Uint8Array(buf);
            offset += buf.byteLength;
        }
    }
}
