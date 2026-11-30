"use strict";

/**
 * Manages and displays the "book text.""
 * 
 * Uses multiple callbacks to interact with <audio> element, etc.
 */
class BookText {

    // TODO: 
    //  Too many callbacks. Make BookText more of a dumb view. 
    //  With extra controller layer on top as a new class maybe.

    // Height limit of embedded images (matches .bookImage max-height in main.css)
    static IMAGE_MAX_HEIGHT = "100vh";

    /**
     * @param {Object} config - Configuration object
     * @param {HTMLElement} config.textHolder - The container element for generated text blocks
     * @param {HTMLElement} config.fileNameLabel - The filename text, above the main text
     * @param {Function} config.onSeek - Callback when seeking audio(time) void
     * @param {Function} config.onPlay - Callback when play is requested () => Promise<void>
     * @param {Function} config.onStorePosition - Callback to store playback position (time) void
     * @param {Function} config.onShouldUpdateHighlight - Guard callback () => boolean
     * @param {Function} config.onAdvancedOnce - Callback when first segment advance occurs () void
     * @param {Function} config.onIsPaused - Callback to check if audio is paused () => boolean
     * @param {Function} config.onIsEnded - Callback to check if audio has ended () => boolean
     * @param {Function} config.onPause - Callback to pause audio () => void
     * @param {ImageLoader} [config.imageLoader] - Optional lazy loader for embedded images
     */
    constructor(config) {
        const requiredKeys = ["textHolder", "fileNameLabel", "onSeek", "onPlay", "onStorePosition", "onShouldUpdateHighlight", "onAdvancedOnce", "onIsPaused", "onIsEnded", "onPause"]
        const err = Util.validateObject(config, requiredKeys, ["imageLoader"]);
        if (err) {
            throw new Error(err)
        }

        this.textHolder = config.textHolder;
        this.fileNameLabel = config.fileNameLabel;

        // Event listeners
        this.textHolder.addEventListener('click', this.handleTextClick.bind(this));

        // Callbacks (functions provided by App)
        this.onSeek = config.onSeek;
        this.onPlay = config.onPlay;
        this.onStorePosition = config.onStorePosition;
        this.onShouldUpdateHighlight = config.onShouldUpdateHighlight;
        this.onAdvancedOnce = config.onAdvancedOnce;
        this.onIsPaused = config.onIsPaused;
        this.onIsEnded = config.onIsEnded;
        this.onPause = config.onPause;
        this.imageLoader = config.imageLoader || null;

        // Internal state
        this.textSegments = [];
        this.textSegmentGroups = [];
        this.audioIndices = []; // text segment indices that "have audio"
        this.isAudioTimelineOrdered = true;
        this.segmentMap = {}; // key = textSegment index, value = audioIndicies index or null -- ONE MORE level of indirection
        
        this.spans = [];
        this.segmentGroupSpans = [];
        this.images = []; // normalized embedded image entries
        this.imageAnchors = new Map(); // see computeImageAnchors()
        this.imageHolders = []; // rendered image placeholders, in document order
        this.currentIndex = -1; // the current segment index
        this.directSelections = [];
        this.hasAdvancedOnce = false;
        this.lastSeekTime = 0.0; // used for debouncing
    }

    /**
     * Initialize the controller with text segments.
     * 
     * `textSegments` is the normalized flat leaf sequence. `textSegmentGroups`
     * contains half-open ranges for ABR entries that were explicitly nested.
     * time_start and time_end are monotonically increasing,
     * with the exception that they can both be 0.0.
     * `images` are normalized embedded image entries (MetadataUtil).
     */
    init(textSegments, addSectionDividers = false, sections = [], textSegmentGroups = [], images = []) {
        
        this.textSegments = textSegments;
        this.textSegmentGroups = Array.isArray(textSegmentGroups) ? textSegmentGroups : [];
        this.images = Array.isArray(images) ? images : [];
        this.currentIndex = -1;
        this.directSelections = [];
        this.hasAdvancedOnce = false;

        // Init 'derived' data structures
        this.audioIndices = [];
        this.isAudioTimelineOrdered = true;
        let previousAudioEnd = -Infinity;
        for (const [i, segment] of this.textSegments.entries()) {
            if (BookText._isPlayableSegment(segment)) {
                this.audioIndices.push(i)
                if (segment.time_start < previousAudioEnd) {
                    this.isAudioTimelineOrdered = false;
                }
                previousAudioEnd = Math.max(previousAudioEnd, segment.time_end);
            }
        }
        this.segmentMap = {}
        for (const [i, audioIndex] of this.audioIndices.entries()) {
            this.segmentMap[audioIndex] = i
        }
        let lastIndex = -1
        for (let i = 0; i < this.textSegments.length; i++) { // Fill in undefined entries
            if (this.segmentMap[i] === undefined) {
                this.segmentMap[i] = lastIndex
            } else {
                lastIndex = this.segmentMap[i]
            }
        }

        this._populateText(addSectionDividers, sections);
    }

    /**
     * Clear all text and reset state
     */
    clear() {
        this.textHolder.innerHTML = "";
        this.textHolder.style.display = "none";
        this.spans = [];
        this.segmentGroupSpans = [];
        this.images = [];
        this.imageAnchors = new Map();
        this.imageHolders = [];
        this.textSegments = [];
        this.textSegmentGroups = [];
        this.audioIndices = [];
        this.isAudioTimelineOrdered = true;
        this.segmentMap = {};
        this.currentIndex = -1;
        this.directSelections = [];
    }

    /**
     * Get the current active segment index
     * @returns {number} Current index or -1 if none
     */
    getCurrentIndex() {
        return this.currentIndex;
    }

    /**
     * Get span element by index
     * @param {number} i - Segment index
     * @returns {HTMLElement|null} The span element or null
     */
    getSpanByIndex(i) {
        return i >= 0 ? this.spans[i] : null;
    }

    /**
     * Get the currently highlighted span
     * @returns {HTMLElement|null} The current span or null
     */
    getCurrentSpan() {
        return this.currentIndex >= 0 ? this.spans[this.currentIndex] : null;
    }

    /**
     * Find the segment index for a given time position
     * @param {number} seconds - Time in seconds
     * @returns {number} Segment index or -1 if not found
     */
    getSegmentIndexBySeconds(seconds) {
        if (this.audioIndices.length === 0) {
            return -1;
        }

        // The overwhelmingly common poll-loop case needs no search.
        if (this.currentIndex >= 0) {
            const current = this.textSegments[this.currentIndex];
            if (seconds >= current.time_start && seconds < current.time_end) {
                return this.currentIndex;
            }
        }

        // Valid producer timelines are ordered and use the fast binary path.
        // Preserve permissive legacy behavior for unusual overlapping or
        // non-monotonic metadata rather than returning a misleading result.
        if (!this.isAudioTimelineOrdered) {
            for (const segmentIndex of this.audioIndices) {
                const segment = this.textSegments[segmentIndex];
                if (seconds >= segment.time_start && seconds < segment.time_end) {
                    return segmentIndex;
                }
            }
            return -1;
        }

        let lo = 0;
        let hi = this.audioIndices.length - 1;
        while (lo <= hi) {
            const mid = Math.floor((lo + hi) / 2);
            const segmentIndex = this.audioIndices[mid];
            const segment = this.textSegments[segmentIndex];

            if (seconds < segment.time_start) {
                hi = mid - 1;
            } else if (seconds >= segment.time_end) {
                lo = mid + 1;
            } else {
                return segmentIndex;
            }
        }

        return -1;
    }

    /**
     * Seeks to next/previous segment with audio using currentIndex if exists, else using timestamp
     */
    seekAdjacent(currentTime, isForward) {
        if (this.currentIndex > -1) {
            this.seekAdjacentFromIndex(this.currentIndex, isForward)
        } else {
            this.seekAdjacentFromTime(currentTime, isForward)
        }
    }

    /**
     * 
     */
    seekAdjacentFromIndex(segmentIndex, isForward) {
        const audioIndex = this.segmentMap[segmentIndex];
        const newAudioIndex = audioIndex + (isForward ? 1 : -1);
        if (newAudioIndex < 0 || newAudioIndex > this.audioIndices.length -1 ) {
            return;
        }
        const newSegmentIndex = this.audioIndices[newAudioIndex];
        this.seekBySegmentIndex(newSegmentIndex);
    }

    seekAdjacentFromTime(time, isForward) {
        const audioIndices = this.findAudioIndex(time)
        let newAudioIndex;
        if (audioIndices.length == 1) {
            newAudioIndex = audioIndices[0] + (isForward ? +1 : -1)
        } else { // array is two elements - previous and next
            newAudioIndex = isForward ? audioIndices[1] : audioIndices[0]
        }
        if (Number.isNaN(newAudioIndex) || newAudioIndex < 0 || newAudioIndex > this.audioIndices.length - 1) {
            return
        }
        const newSegmentIndex = this.audioIndices[newAudioIndex];
        this.seekBySegmentIndex(newSegmentIndex)
    }

    /**
     * Returns either a one-element array with the segment index containing the target time,
     * or a two-element array of the nearest indices (that have audio) "enclosing" the target time.
     */
    findAudioIndex(targetTime) {

        if (this.textSegments.length == 0 || this.audioIndices.length == 0) {
            return [NaN, NaN];
        }

        // Calc starting point for binary search
        const n = this.audioIndices.length;

        // Helper to get textSegment for an audioIndices entry
        const getSegment = (ai) => this.textSegments[this.audioIndices[ai]];

        // Edge cases
        if (targetTime < getSegment(0)["time_start"]) {
            return [NaN, 0];
        }
        if (targetTime > getSegment(n - 1)["time_end"]) {
            return [n - 1, NaN];
        }

        // Binary search on audioIndices to find segment enclosing targetTime
        let iters = -1; // for debugging
        let lo = 0;
        let hi = n - 1;

        while (lo <= hi) {
            
            iters++;
            
            const mid = Math.floor((lo + hi) / 2);
            const seg = getSegment(mid);

            if (targetTime >= seg["time_start"] && targetTime <= seg["time_end"]) {
                return [mid];
            }

            if (targetTime < seg["time_start"]) {
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }

        // targetTime falls between segments at lo-1 and lo
        return [lo - 1, lo];
    }

    /**
     * Seek to a specific segment by index
     * @param {number} i - Segment index
     * @param {boolean} andPlay - Whether to start playback after seeking
     * @returns {boolean} True if the seek was performed, false if debounced
     */
    seekBySegmentIndex(i, andPlay = false) {
        
        // Prevent frequent seeks bc looks glitchy, not ideal but
        if (Date.now() - this.lastSeekTime < 200) {
            return false;
        }
        this.lastSeekTime = Date.now()

        // Clear the old highlight while the poll loop catches up to the new
        // position -- unless seeking within the current segment, in which case
        // the poll will not re-apply it (no index change), so it is kept.
        if (i != this.currentIndex) {
            this.unhighlightByIndex(this.currentIndex);
        }
        const targetTime = this.textSegments[i]["time_start"];
        this.onSeek(targetTime);
        if (this.onIsPaused() && andPlay) {
            this._play();
        }
        return true;
    }

    /**
     * Smoothly scroll the text so that the given segment is brought into view.
     * 
     * Initiated directly (e.g. after a bookmark selection) rather than waiting
     * for the poll-driven highlight follow-along scrolling, which only fires
     * when the highlighted segment changes.
     * 
     * @param {number} i - Segment index
     * @param {boolean} revealLeadingImages - When the segment's section text block
     *     has images ahead of the segment, scroll the first of them into view instead
     *     (eg section navigation to a chapter that opens with an illustration)
     */
    scrollToIndex(i, revealLeadingImages = false) {
        const span = this.getSpanByIndex(i);
        if (revealLeadingImages && span) {
            const imageHolder = this._getLeadingSectionImage(span);
            if (imageHolder) {
                this._scrollSpanIntoView(imageHolder, "start");
                return;
            }
        }
        this._scrollSpanIntoView(span);
    }

    /**
     * First image placeholder in the span's section text block, if it precedes the span.
     */
    _getLeadingSectionImage(span) {
        const textBlock = span.closest("pre.textHolder");
        const imageHolder = textBlock ? textBlock.querySelector(".bookImage") : null;
        if (!imageHolder) {
            return null;
        }
        const isBeforeSpan = (imageHolder.compareDocumentPosition(span) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
        return isBeforeSpan ? imageHolder : null;
    }

    /**
     * Update highlight based on current audio time
     * Called from the app's poll loop
     * @param {number} currentTime - Current audio time in seconds
     * @returns {boolean} True if highlight changed, false otherwise
     */
    updateHighlight(currentTime) {
        if (!this.onShouldUpdateHighlight()) {
            return false;
        }

        const previousIndex = this.currentIndex;
        this.currentIndex = this.getSegmentIndexBySeconds(currentTime);

        if (this.currentIndex == previousIndex) {
            return false;
        }

        this.unhighlightByIndex(previousIndex);

        // Check if we've advanced naturally
        if (this.currentIndex - previousIndex == 1) {
            if (!this.onIsEnded()) {
                if (this.onStorePosition) {
                    this.onStorePosition(currentTime);
                }
            }
            if (!this.hasAdvancedOnce) {
                this.hasAdvancedOnce = false;
                this.onAdvancedOnce()
            }
        }

        if (this.currentIndex >= 0) {
            this._highlightSpan(this.currentIndex);
            this._scrollCurrentSpanIntoView();
        }

        return this.currentIndex != previousIndex;
    }

    /**
     * Handle text click events
     * @param {Event} event - Click event
     * @returns {number} Segment index clicked, or -1 if invalid
     */
    handleTextClick(event) {

        const target = event.target;
        const clickedSpan = target instanceof Element
            ? target.closest(".textSegment[data-segment-index]")
            : null;
        if (!clickedSpan || !this.textHolder.contains(clickedSpan)) {
            return -1;
        }

        const segmentIndex = Number(clickedSpan.dataset.segmentIndex);
        const segment = this.textSegments[segmentIndex];

        if (!segment || !BookText._isPlayableSegment(segment)) {
            return -1;
        }

        if (clickedSpan == this.getCurrentSpan()) {
            // Toggle play/pause on current span
            if (this.onIsPaused()) {
                this._play();
            } else {
                this.onPause();
            }
        } else {
            this.seekBySegmentIndex(segmentIndex, true);

            // Track direct selections
            const isSameAsLast = (this.directSelections.at(-1) !== undefined) && (this.directSelections.at(-1) == segmentIndex);
            if (!isSameAsLast) {
                this.directSelections.push(segmentIndex);
            }
        }

        return segmentIndex;
    }

    /**
     * Add bookmark CSS classes to spans
     * @param {Array} bookmarkIndices - Array of segment indices that are bookmarked
     */
    addBookmarkClasses(bookmarkIndices) {
        for (const index of bookmarkIndices) {
            if (this.spans[index]) {
                this.spans[index].classList.add("bookmark");
            }
        }
    }

    /**
     * Remove bookmark CSS classes from spans
     * @param {Array} bookmarkIndices - Array of segment indices to remove bookmark from
     */
    removeBookmarkClasses(bookmarkIndices) {
        for (const index of bookmarkIndices) {
            if (this.spans[index]) {
                this.spans[index].classList.remove("bookmark");
            }
        }
    }

    /**
     * Remove the leaf and containing-group highlights for an index.
     * @param {number} i - Flat leaf index
     */
    unhighlightByIndex(i) {
        if (i < 0) {
            return;
        }
        if (this.spans[i]) {
            this.spans[i].classList.remove("highlight");
        }
        if (this.segmentGroupSpans[i]) {
            this.segmentGroupSpans[i].classList.remove("groupHighlight");
        }
    }

    showFileName(fileName) {
        this.fileNameLabel.style.display = "block";
        this.fileNameLabel.textContent = fileName;
    }

    hideFileName() {
        this.fileNameLabel.style.display = "none";
    }

    // ========================================
    // Private Methods
    // ========================================

    /**
     * Build DOM from normalized flat leaves and nested-entry group ranges.
     * @param {boolean} addSectionDividers - Whether to add section break markers
     * @param {Array} sections - Section ranges over the flat leaf sequence
     * @private
     */
    _populateText(addSectionDividers, sections = []) {

        const sectionRanges = this._getDisplaySectionRanges(sections);
        const groupsByStartIndex = new Map();
        for (const group of this.textSegmentGroups) {
            groupsByStartIndex.set(group.startIndex, group);
        }

        this.spans = new Array(this.textSegments.length);
        this.segmentGroupSpans = new Array(this.textSegments.length).fill(null);
        this.imageAnchors = BookText.computeImageAnchors(this.images, this.textSegmentGroups, this.textSegments.length);
        this.imageHolders = [];

        const fragment = document.createDocumentFragment();
        for (const [sectionIndex, section] of sectionRanges.entries()) {
            const textBlock = document.createElement("pre");
            textBlock.className = "textHolder";
            textBlock.dataset.sectionIndex = sectionIndex;
            // Set right after "after" images (see _appendTrailingText)
            this._followsImages = false;

            let i = section.startIndex;
            while (i < section.endIndex) {
                const group = groupsByStartIndex.get(i);
                if (group && group.endIndex <= section.endIndex) {
                    this._appendSegmentGroup(textBlock, group, addSectionDividers);
                    i = group.endIndex;
                } else {
                    this._appendFlatSegment(textBlock, i, addSectionDividers);
                    i += 1;
                }
            }

            // An image at a section's edge gets reduced padding there (main.css)
            if (BookText._isImageHolder(textBlock.firstChild)) {
                textBlock.classList.add("startsWithImage");
            }
            if (BookText._isImageHolder(textBlock.lastChild)) {
                textBlock.classList.add("endsWithImage");
            }

            fragment.appendChild(textBlock);
        }

        this.textHolder.replaceChildren(fragment);
        this.textHolder.classList.toggle("multipleTextHolders", sectionRanges.length > 1);
        this.textHolder.style.display = "block";
        for (const textBlock of this.textHolder.querySelectorAll(".textHolder")) {
            textBlock.style.display = "block";
        }
        this._observeImages();
    }

    _appendFlatSegment(textBlock, index, addSectionDividers) {
        const anchor = this._getImageAnchor(index);
        const split = BookText._splitTextSegment(this.textSegments[index].text);
        this._appendLeadingText(textBlock, split.before, anchor ? anchor.before : null);
        const contentMasks = this._getContentMasks(index, split);
        textBlock.appendChild(this._makeSegmentSpan(index, split.content, contentMasks));
        this._appendTrailingText(textBlock, split.after, addSectionDividers, anchor ? anchor.after : null, index + 1);
    }

    /**
     * Display-format masks for a leaf's split content, or null when the leaf
     * has no valid formatting.
     */
    _getContentMasks(index, split) {
        const segment = this.textSegments[index];
        const masks = TextFormat.masksFor(segment.fmt, segment.text);
        if (!masks) {
            return null;
        }
        const offset = (split.before || "").length;
        return masks.slice(offset, offset + split.content.length);
    }

    _appendSegmentGroup(textBlock, group, addSectionDividers) {
        const firstIndex = group.startIndex;
        const lastIndex = group.endIndex - 1;
        const splits = [];
        const contentMasks = [];
        for (let i = firstIndex; i <= lastIndex; i++) {
            const split = BookText._splitTextSegment(this.textSegments[i].text);
            splits.push(split);
            contentMasks.push(this._getContentMasks(i, split));
        }

        // Whitespace between two child leaves (outside both leaf spans) takes the
        // styles shared by the adjacent visible characters, so that eg an
        // underline continues across a phrase boundary.
        const bridgeMask = (leftOffset) => {
            const left = splits[leftOffset];
            const right = splits[leftOffset + 1];
            return TextFormat.edgeVisibleMask(left.content, contentMasks[leftOffset], true)
                & TextFormat.edgeVisibleMask(right.content, contentMasks[leftOffset + 1], false);
        };
        const appendSeparator = (parent, text, mask) => {
            if (!text) {
                return;
            }
            if (mask && !text.includes("\n")) {
                TextFormat.appendRun(parent, text, mask);
            } else {
                this._appendText(parent, text);
            }
        };

        // Keep surrounding structural whitespace (and any images) outside the
        // inline group. All separators between child leaves remain inside and
        // receive group tint.
        const anchor = this._getImageAnchor(firstIndex);
        this._appendLeadingText(textBlock, splits[0].before, anchor ? anchor.before : null);

        const groupSpan = document.createElement("span");
        const groupHasAudio = this.textSegments
            .slice(firstIndex, lastIndex + 1)
            .some(BookText._isPlayableSegment);
        groupSpan.className = `segmentGroup ${groupHasAudio ? "hasAudio" : "noAudio"}`;
        groupSpan.dataset.groupIndex = group.groupIndex;
        groupSpan.dataset.groupStart = group.startIndex;
        groupSpan.dataset.groupEnd = group.endIndex;
        groupSpan.dataset.leafCount = group.leafCount;

        for (let i = firstIndex; i <= lastIndex; i++) {
            const offset = i - firstIndex;
            const split = splits[offset];
            if (i > firstIndex) {
                appendSeparator(groupSpan, split.before, bridgeMask(offset - 1));
            }

            groupSpan.appendChild(this._makeSegmentSpan(i, split.content, contentMasks[offset]));
            this.segmentGroupSpans[i] = groupSpan;

            if (i < lastIndex) {
                // Section-divider markup is block content and must not be put
                // inside an inline group. Valid producer data does not place a
                // structural divider between children of one generated phrase.
                appendSeparator(groupSpan, split.after, bridgeMask(offset));
            }
        }

        textBlock.appendChild(groupSpan);
        this._appendTrailingText(textBlock, splits.at(-1).after, addSectionDividers, anchor ? anchor.after : null, group.endIndex);
    }

    /**
     * @param {Array<number>|null} contentMasks - Display-format masks parallel to content
     */
    _makeSegmentSpan(index, content, contentMasks = null) {
        const segment = this.textSegments[index];
        const span = document.createElement("span");
        span.id = `segment-${index}`;
        span.className = `textSegment ${BookText._isPlayableSegment(segment) ? "hasAudio" : "noAudio"}`;
        span.dataset.segmentIndex = index;
        if (contentMasks) {
            TextFormat.appendStyledText(span, content, contentMasks);
        } else {
            span.textContent = content;
        }
        this.spans[index] = span;
        return span;
    }

    _appendText(parent, text) {
        if (text) {
            parent.appendChild(document.createTextNode(text));
        }
    }

    /**
     * Leading whitespace of a top-level entry, plus its "before" images.
     *
     * Images replace the line breaks around them: the image's own margin
     * (.bookImage in main.css) sets the spacing, so it is the same above and
     * below regardless of how many blank lines the text has there. Inline
     * whitespace after the last line break (eg indentation) stays with the
     * entry's text.
     */
    _appendLeadingText(parent, text, images = null) {
        const leading = this._followsImages ? BookText._trimLeadingBreaks(text) : (text || "");
        this._followsImages = false;
        if (!images || images.length === 0) {
            this._appendText(parent, leading);
            return;
        }
        this._appendImages(parent, images);
        this._appendText(parent, BookText._trimLeadingBreaks(leading));
    }

    /**
     * Trailing whitespace of a top-level entry, plus its "after" images. Images
     * go before a section-break divider, since they belong to the section the
     * divider closes.
     *
     * Line breaks next to images are dropped (see _appendLeadingText): before
     * this entry's "after" images, before the next entry's "before" images
     * (the entry starting at `nextIndex`), and after "after" images, at the
     * start of the next entry's leading whitespace.
     */
    _appendTrailingText(parent, text, addSectionDividers, images = null, nextIndex = -1) {
        const hasImages = Array.isArray(images) && images.length > 0;
        const nextAnchor = this._getImageAnchor(nextIndex);
        const nextHasImages = Boolean(nextAnchor && nextAnchor.before.length > 0);
        const numLfs = (text || "").split('\n').length - 1;
        if (!addSectionDividers || numLfs < 3) {
            this._appendText(parent, hasImages || nextHasImages ? BookText._trimTrailingBreaks(text) : text);
            if (hasImages) {
                this._appendImages(parent, images);
                this._followsImages = true;
            }
            return;
        }

        // Section divider. Its spacing assumes text on both sides: the <br>
        // ends the text's line, the &nbsp; line is the blank line above the
        // rule, and the trailing <br> makes the blank line below it. Next to an
        // image, the image's margin is that spacing, so those parts are left
        // out; otherwise they would add empty lines to the margin.
        if (hasImages) {
            this._appendImages(parent, images);
        } else {
            parent.appendChild(document.createElement("br"));
            parent.appendChild(document.createTextNode("\u00a0"));
        }
        parent.appendChild(document.createElement("hr"));
        if (!nextHasImages) {
            parent.appendChild(document.createElement("br"));
        }
    }

    /** Text without the whitespace from its first trailing line break on. */
    static _trimTrailingBreaks(text) {
        return (text || "").replace(/\n\s*$/, "");
    }

    /** Text without its leading whitespace up to and including the last line break in it. */
    static _trimLeadingBreaks(text) {
        return (text || "").replace(/^\s*\n/, "");
    }

    /** Whether the DOM node (element or text node, or null) is an image holder. */
    static _isImageHolder(node) {
        return Boolean(node && node.classList && node.classList.contains("bookImage"));
    }

    _getImageAnchor(entryStartIndex) {
        return this.imageAnchors ? this.imageAnchors.get(entryStartIndex) : undefined;
    }

    _appendImages(parent, images) {
        for (const image of images) {
            parent.appendChild(this._makeImageHolder(image));
        }
    }

    /**
     * Block-level placeholder sized from the image's native dimensions, so lazy
     * loading does not shift layout (and the auto-scroll to the playing segment).
     */
    _makeImageHolder(image) {
        const holder = document.createElement("span");
        holder.className = "bookImage";
        holder.dataset.imageId = image.id;
        holder.style.width = "100%";
        // Fill the text width even for small images, but narrow tall images so
        // they stay under the height limit without letterboxing.
        holder.style.maxWidth = `min(100%, calc(${BookText.IMAGE_MAX_HEIGHT} * ${image.width} / ${image.height}))`;
        holder.style.aspectRatio = `${image.width} / ${image.height}`;

        const img = document.createElement("img");
        img.alt = "";
        img.decoding = "async";
        img.draggable = false;
        holder.appendChild(img);

        this.imageHolders.push({ holder, img, image });
        return holder;
    }

    _observeImages() {
        if (!this.imageLoader) {
            return;
        }
        for (const { holder, img, image } of this.imageHolders) {
            const finish = (loaded) => {
                holder.classList.remove("bookImageLoading");
                holder.classList.add(loaded ? "bookImageLoaded" : "bookImageError");
            };
            this.imageLoader.observe(holder, image, (url) => {
                if (!url) {
                    finish(false);
                    return;
                }
                if (typeof img.decode === "function") {
                    img.src = url;
                    img.decode().then(() => finish(true), () => finish(false));
                } else {
                    img.addEventListener("load", () => finish(true), { once: true });
                    img.addEventListener("error", () => finish(false), { once: true });
                    img.src = url;
                }
            }, () => holder.classList.add("bookImageLoading"));
        }
    }

    _getDisplaySectionRanges(sections) {
        if (!Array.isArray(sections) || sections.length === 0) {
            return [{ startIndex: 0, endIndex: this.textSegments.length }];
        }

        const ranges = [];
        let expectedStartIndex = 0;
        for (const section of sections) {
            const startIndex = section.start_index;
            const endIndex = section.end_index;
            if (!Number.isInteger(startIndex) || !Number.isInteger(endIndex)) {
                return [{ startIndex: 0, endIndex: this.textSegments.length }];
            }
            if (startIndex < 0 || endIndex <= startIndex || endIndex > this.textSegments.length) {
                return [{ startIndex: 0, endIndex: this.textSegments.length }];
            }
            if (startIndex !== expectedStartIndex) {
                return [{ startIndex: 0, endIndex: this.textSegments.length }];
            }
            ranges.push({ startIndex, endIndex });
            expectedStartIndex = endIndex;
        }

        if (ranges.length === 0 || expectedStartIndex !== this.textSegments.length) {
            return [{ startIndex: 0, endIndex: this.textSegments.length }];
        }

        // One inline group cannot span sibling <pre> text blocks. Producer data
        // aligns these boundaries, but malformed/third-party metadata should
        // still preserve group rendering by falling back to one text block.
        const sectionBoundaries = ranges.slice(0, -1).map((range) => range.endIndex);
        let boundaryIndex = 0;
        for (const group of this.textSegmentGroups) {
            while (
                boundaryIndex < sectionBoundaries.length
                && sectionBoundaries[boundaryIndex] <= group.startIndex
            ) {
                boundaryIndex += 1;
            }
            if (
                boundaryIndex < sectionBoundaries.length
                && sectionBoundaries[boundaryIndex] < group.endIndex
            ) {
                return [{ startIndex: 0, endIndex: this.textSegments.length }];
            }
        }

        return ranges;
    }

    /**
     * Highlight a specific span
     * @param {number} index - Segment index to highlight
     * @private
     */
    _highlightSpan(index) {
        if (index >= 0 && this.spans[index]) {
            this.spans[index].classList.add("highlight");
        }
        if (index >= 0 && this.segmentGroupSpans[index]) {
            this.segmentGroupSpans[index].classList.add("groupHighlight");
        }
    }

    /**
     * Scroll the current span into view
     * @private
     */
    _scrollCurrentSpanIntoView() {
        this._scrollSpanIntoView(this.getCurrentSpan());
    }

    /**
     * Smoothly scroll a span element into view
     * @param {HTMLElement|null} span - The span element, or null
     * @private
     */
    _scrollSpanIntoView(span, block = 'center') {
        if (span && !(document.activeElement instanceof HTMLInputElement)) {
            span.scrollIntoView({
                behavior: 'smooth',
                block,
                inline: 'nearest'
            });
        }
    }

    /**
     * Play audio using the callback if available
     * @private
     */
    async _play() {
        if (this.onPlay) {
            await this.onPlay();
        }
    }

    /**
     * Groups images by the top-level entry they attach to, keyed by the entry's
     * first leaf index: a flat leaf, or a nested group's startIndex. Images are
     * never placed inside a group's inline span, so a "before" image anchored
     * mid-group is hoisted to the group start and an "after" image is pushed to
     * the group end. Overlay order is kept within each position.
     *
     * @returns {Map<number, {before: Array, after: Array}>}
     */
    static computeImageAnchors(images, textSegmentGroups, leafCount) {
        const anchors = new Map();
        if (!Array.isArray(images) || images.length === 0) {
            return anchors;
        }
        const groups = Array.isArray(textSegmentGroups) ? textSegmentGroups : [];

        // Groups are ordered and non-overlapping; binary search for the container
        const findGroup = (leafIndex) => {
            let lo = 0;
            let hi = groups.length - 1;
            while (lo <= hi) {
                const mid = Math.floor((lo + hi) / 2);
                const group = groups[mid];
                if (leafIndex < group.startIndex) {
                    hi = mid - 1;
                } else if (leafIndex >= group.endIndex) {
                    lo = mid + 1;
                } else {
                    return group;
                }
            }
            return null;
        };

        for (const image of images) {
            if (!image || !Number.isInteger(image.leafIndex) || image.leafIndex < 0 || image.leafIndex >= leafCount) {
                continue;
            }
            if (image.position !== "before" && image.position !== "after") {
                continue;
            }
            const group = findGroup(image.leafIndex);
            const entryStart = group ? group.startIndex : image.leafIndex;
            let anchor = anchors.get(entryStart);
            if (!anchor) {
                anchor = { before: [], after: [] };
                anchors.set(entryStart, anchor);
            }
            anchor[image.position].push(image);
        }
        return anchors;
    }

    static _isPlayableSegment(segment) {
        if (!segment) {
            return false;
        }
        if (typeof segment.playable === "boolean") {
            return segment.playable;
        }
        return Number.isFinite(segment.time_start)
            && Number.isFinite(segment.time_end)
            && segment.time_end > segment.time_start;
    }

    static _splitTextSegment(text) {

        // Special case; not great
        let o = BookText._splitOrnamentalBreak(text)
        if (o["after"]) {
            return o
        }

        o = Util.splitWhitespace(text);
        return o;
    }

    /**
     * Splits string into two parts if it ends with so-called ornamental line break
     * (line feed followed by non-number/non-letter characters).
     * 
     * This is part of a workaround to account for special case where text segments 
     * end with a line feed followed by 'ornamental' characters.
     */
    static _splitOrnamentalBreak(text) {
        
        const regex = /[\r\n][^\p{L}\p{N}]*$/u; // unicode categories "L" and "N"
        const match = text.match(regex);
        if (match) {
            // TEMPORARY FIX: a trailing non-vocalizable line which opens with a
            // quote (eg `“…”`, a silent beat of dialog) is diegetic content, not
            // an ornament, so it must not become a section divider (which would
            // also hide the line). This mirrors the Python-side rule in
            // app_text.is_ornamental_line. The proper fix is for the exported
            // metadata to carry each segment's reason (SPACE_BREAK), so that
            // the player stops re-deriving breaks from text heuristics.
            if (BookText._isQuotedBeat(match[0])) {
                return BookText._splitOuterWhitespace(text);
            }
            const splitIndex = text.length - match[0].length;
            return {
                "content": text.slice(0, splitIndex),
                "after": match[0]
            }
        } else {
            return {
                "content": text,
                "after": ""
            }
        }
    }

    /**
     * Part of the temporary quoted-beat fix in _splitOrnamentalBreak.
     * Whether the last non-blank line of a trailing non-vocalizable run opens
     * with a quote mark (same character set as app_text._DIEGETIC_LINE_OPENERS).
     */
    static _isQuotedBeat(trailingText) {
        const lines = trailingText.split(/[\r\n]/).map((line) => line.trim()).filter(Boolean);
        return lines.length > 0 && /^["'“‘„‚«‹「『]/u.test(lines.at(-1));
    }

    /**
     * Part of the temporary quoted-beat fix in _splitOrnamentalBreak.
     * Like Util.splitWhitespace, but content may span line breaks.
     */
    static _splitOuterWhitespace(text) {
        const before = text.match(/^\s*/)[0];
        const after = text.slice(before.length).match(/\s*$/)[0];
        return {
            "before": before,
            "content": text.slice(before.length, text.length - after.length),
            "after": after
        }
    }

}
