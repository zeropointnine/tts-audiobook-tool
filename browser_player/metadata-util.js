/**
 * Reads and decodes the custom tts-audiobook-tool metadata from a FLAC or MP4 file
 * Returns parsed hash object from the metadata, or an error string
 */
class MetadataUtil {

    // Highest ABR metadata spec version this player understands. Files
    // declaring a newer version are rejected before any field validation.
    // Unrecognized fields are ignored, as ABR v5 requires of readers.
    static MAX_SUPPORTED_ABR_VERSION = 5;

    static async loadAppMetadata(file, url) {

        const FLAC_FIELD = "TTS_AUDIOBOOK_TOOL"
        const MP4_MEAN = "tts-audiobook-tool"
        const MP4_TAG = "audiobook-data"

        if (url) {
            // Create File-like adapter
            file = new RemoteFileLike(url)
        }

        // Read "abr" metadata (json string), plus embedded image entry locations
        let tagValue = null;
        let imageLocations = new Map();
        try {
            const isFlac = url ? url.toLowerCase().endsWith("flac") : file.name.toLowerCase().endsWith("flac");
            const entries = isFlac
                ? await MetadataUtil.readFlacEntries(file, FLAC_FIELD)
                // Will assume is mp4/m4a
                : await MetadataUtil.readMp4Entries(file, MP4_MEAN, MP4_TAG);
            tagValue = entries.value;
            imageLocations = entries.images;
        } catch (error) {
            return "Error parsing data:" + error;
        } finally {
            // "Closing the file stream" is handled by the browser implicitly
            // when the File/Blob objects are no longer referenced and garbage collected.
            // There's no explicit close() method for File objects in the browser.
        }
        if (!tagValue) {
            return "File has no ABR metadata";
        }

        // Parse json, validate
        let o;
        try {
            o = JSON.parse(tagValue)
        } catch (e) {
            return "Couldn't parse metadata: " + e
        }
        if (!o) {
            return "Couldn't parse metadata"
        }

        return MetadataUtil.normalizeAppMetadata(o, imageLocations)
    }

    /**
     * @param {Object} rawMetadata - parsed ABR JSON payload
     * @param {Map|Object|null} imageLocations - container image entries,
     *     id -> {offset, length}. Overlay images without an entry are dropped.
     */
    static normalizeAppMetadata(rawMetadata, imageLocations = null) {

        if (!rawMetadata || typeof rawMetadata !== "object" || Array.isArray(rawMetadata)) {
            return "Couldn't parse metadata"
        }

        // Reject newer-spec files before touching any other field, so unknown
        // future shapes can't trigger parse/validation errors first.
        if (Number.isInteger(rawMetadata["version"])
            && rawMetadata["version"] > MetadataUtil.MAX_SUPPORTED_ABR_VERSION) {
            return `This file uses ABR metadata version ${rawMetadata["version"]},`
                + ` which is newer than this player supports`
                + ` (up to version ${MetadataUtil.MAX_SUPPORTED_ABR_VERSION}).`
                + ` Please update the browser player.`;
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
            images = MetadataUtil.joinImageLocations(overlay, imageLocations);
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
     * dropped silently. Returns [{id, leafIndex, position, mime, width, height}]
     * in overlay order.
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
            images.push({ id, leafIndex, position, mime, width, height });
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
    static async readMp4Entries(file, targetMean, targetTagName) {

        const reader = new MetadataByteReader(file);
        const textDecoder = new TextDecoder('utf-8');
        const CONTAINER_ATOMS = new Set(["moov", "udta", "meta", "ilst"]);
        const state = { value: null, images: new Map(), done: false };

        async function parseFreeformAtom(contentStart, contentEnd) {
            const contentSize = contentEnd - contentStart;
            if (contentSize <= 0) {
                return;
            }
            let head = await reader.read(contentStart, Math.min(contentSize, MetadataUtil.FREEFORM_HEAD_SIZE));
            let parsed = MetadataUtil.parseFreeformHead(head, contentSize, textDecoder);
            if (parsed.needBytes) {
                // Headers don't fit the default head; retry once with a bounded larger read
                if (parsed.needBytes > MetadataUtil.FREEFORM_HEAD_MAX_SIZE) {
                    return;
                }
                head = await reader.read(contentStart, parsed.needBytes);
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
                    const bytes = await reader.read(payloadOffset, payloadLength);
                    state.value = textDecoder.decode(bytes);
                }
            } else if (payloadLength > 0 && !state.images.has(parsed.name)) {
                state.images.set(parsed.name, { offset: payloadOffset, length: payloadLength });
            }
        }

        async function parseAtoms(start, end, path) {
            let offset = start;
            while (!state.done && offset + 8 <= end && offset + 8 <= file.size) {
                const header = await reader.read(offset, 16);
                if (header.byteLength < 8) {
                    console.debug(`parseAtoms: insufficient data for atom header at offset ${offset}. Path: ${path.join('/')}`);
                    break;
                }
                const headerView = new DataView(header.buffer, header.byteOffset, header.byteLength);
                let atomSize = headerView.getUint32(0, false); // Big-endian
                const atomType = textDecoder.decode(header.subarray(4, 8));
                let headerSize = 8;

                if (atomSize === 1) { // 64-bit size
                    if (header.byteLength < 16) {
                        break;
                    }
                    // Assume sizes fit in Number.MAX_SAFE_INTEGER
                    atomSize = Number(headerView.getBigUint64(8, false));
                    headerSize = 16;
                } else if (atomSize === 0) { // Atom extends to end of enclosing scope
                    atomSize = end - offset;
                }
                if (atomSize < headerSize) {
                    throw new Error(`Invalid atom size ${atomSize} for type ${atomType} at offset ${offset}. Path: ${path.join('/')}`);
                }

                let contentStart = offset + headerSize;
                const contentEnd = Math.min(offset + atomSize, end, file.size);

                if (atomType === "----") {
                    await parseFreeformAtom(contentStart, contentEnd);
                } else if (CONTAINER_ATOMS.has(atomType)) {
                    if (atomType === 'meta') {
                        // The 'meta' atom has a 4-byte version/flags field after the type
                        contentStart += 4;
                    }
                    await parseAtoms(contentStart, contentEnd, [...path, atomType]);
                    if (atomType === "ilst") {
                        // All tags (text and images) live in this ilst; no need to scan further
                        state.done = true;
                    }
                }
                // else, skip unknown/uninteresting atom content

                offset += atomSize;
            }
        }

        try {
            await parseAtoms(0, file.size, []);
        } catch (error) {
            // Never reject a file over trouble past its text tag (eg image entries)
            if (state.value === null) {
                throw error;
            }
            console.warn("Stopped MP4 tag scan early", error);
        }
        return { value: state.value, images: state.images };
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

    async read(offset, length) {
        if (offset < 0 || length < 0) {
            throw new Error(`Invalid read: offset ${offset}, length ${length}`);
        }
        const size = this.file.size;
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
 * For compatibility reasons, it has a "size" property, but is spurious (returns max int).
 * This is done to prevent triggering elevated CORS-related requirements
 * (which happens when you make a header request for file size).
 * It is the responsibility of the client to take account of this limitation, basically.
 */
class RemoteFileLike {

    constructor(url) {
        this.url = url;
        this.size = Number.MAX_SAFE_INTEGER;
    }

    slice(start = 0, end = this.size) {
        return new RemoteBlob(this, start, end);
    }

    async readRange(start, end) {
        // end === Infinity or > real length → turn into open-range request
        const rangeVal = end === Infinity || end === this.size
            ? `bytes=${start}-`
            : `bytes=${start}-${end - 1}`;

        const res = await fetch(this.url, { headers: { Range: rangeVal } });
        if (!res.ok) {
            // 416 can happen when start is past EOF; treat as empty
            if (res.status === 416) return new ArrayBuffer(0);
            throw new Error(`Range request failed: ${res.status}`);
        }
        return res.arrayBuffer();
    }
}

/**
 * RemoteFileLike helper class
 */
class RemoteBlob {
    constructor(remote, start, end) {
        this.remote = remote;
        this.start = Math.max(0, start);
        this.end = end;
    }

    async arrayBuffer() {
        return this.remote.readRange(this.start, this.end);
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
