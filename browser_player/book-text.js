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

    // A section's first paragraph up to this many visible characters counts as
    // title-like: a divider right after it is dropped, leaving an ordinary
    // paragraph boundary (see _layoutSection)
    static TITLE_LINE_MAX_CHARS = 80;

    /**
     * @param {Object} config - Configuration object
     * @param {HTMLElement} config.textHolder - The container element for generated text blocks
     * @param {HTMLElement} config.fileNameLabel - The filename text, above the main text
     * @param {Function} config.onSeek - Callback when seeking audio(time) void
     * @param {Function} config.onPlay - Callback when play is requested () => Promise<void>
     * @param {Function} config.onStorePosition - Callback to store playback position (time) void
     * @param {Function} config.onAdvancedOnce - Callback when first segment advance occurs () void
     * @param {Function} config.onIsPaused - Callback to check if audio is paused () => boolean
     * @param {Function} config.onIsEnded - Callback to check if audio has ended () => boolean
     * @param {Function} config.onPause - Callback to pause audio () => void
     * @param {ImageLoader} [config.imageLoader] - Optional lazy loader for embedded images
     * @param {Function} [config.onImageClick] - Callback when a loaded embedded
     *     image is clicked on a pointing device: (src) => void
     */
    constructor(config) {
        const requiredKeys = ["textHolder", "fileNameLabel", "onSeek", "onPlay", "onStorePosition", "onAdvancedOnce", "onIsPaused", "onIsEnded", "onPause"]
        const err = Util.validateObject(config, requiredKeys, ["imageLoader", "onImageClick"]);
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
        this.onAdvancedOnce = config.onAdvancedOnce;
        this.onIsPaused = config.onIsPaused;
        this.onIsEnded = config.onIsEnded;
        this.onPause = config.onPause;
        this.imageLoader = config.imageLoader || null;
        this.onImageClick = config.onImageClick || null;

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
        this._instantScrollPending = false; // see setInstantNextScroll()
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
        // A stale instant-scroll request from a previous session must not
        // leak into this book's first scroll.
        this._instantScrollPending = false;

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
     * Whether the segment at `i` has audio (is playable). Out-of-range
     * indexes report false.
     * @param {number} i - Segment index
     * @returns {boolean} True if the segment has audio
     */
    isPlayableIndex(i) {
        return BookText._isPlayableSegment(this.textSegments[i]);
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
     * Make the next scroll-into-view jump instead of animating.
     *
     * Used when a saved position is restored on load: the first
     * follow-along scroll should land at the restored segment
     * immediately, rather than smoothly sweeping from the top of the
     * document. Consumed by the first scroll that actually happens.
     */
    setInstantNextScroll() {
        this._instantScrollPending = true;
    }

    /**
     * First image placeholder in the span's section text block, if it precedes the span.
     * Image page cards are outside the block (they belong to no section), so
     * they are never revealed.
     */
    _getLeadingSectionImage(span) {
        const textBlock = span.closest(".textHolder");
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
        let clickedSpan = target instanceof Element
            ? target.closest(".textSegment[data-segment-index]")
            : null;
        if (clickedSpan) {
            if (!this.textHolder.contains(clickedSpan)) {
                return -1;
            }
        } else if (Number.isFinite(event.clientX) && Number.isFinite(event.clientY)) {
            // Clicks on the whitespace between segments (or, on engines that
            // don't hit-test inline padding, the leading between a segment's
            // lines) land on no segment span: resolve the point against the
            // engine's caret placement instead.
            const resolved = this._segmentSpanAtPoint(event.clientX, event.clientY);
            if (!resolved) {
                return -1;
            }
            clickedSpan = resolved;
        } else {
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
     * The segment span whose text is nearest a click point, for points that
     * land on no segment span: the whitespace between segments, or the
     * leading between a segment's lines on engines that don't hit-test
     * inline padding. The engine's own caret placement resolves the point
     * (caretRangeFromPoint / caretPositionFromPoint): caret text inside a
     * segment wins outright; caret text that is a bare separator node is
     * split at the gap's midpoint, so the nearer neighbor is activated
     * deterministically instead of whichever side the engine happens to
     * snap to. Only points inside a paragraph block qualify: the leading
     * between a paragraph's own lines sits inside its rect, while the gap
     * between two paragraphs sits outside both, so paragraph breaks are
     * never bridged.
     * @param {number} x - client x coordinate
     * @param {number} y - client y coordinate
     * @returns {Element|null}
     */
    _segmentSpanAtPoint(x, y) {
        const caret = BookText._caretAtPoint(x, y);
        if (!caret) {
            return null;
        }
        const el = caret.node.nodeType === 3
            ? caret.node.parentElement
            : caret.node;
        if (!el || typeof el.closest !== "function") {
            return null;
        }
        const block = el.closest("p, h2");
        if (!block) {
            return null;
        }
        const rect = block.getBoundingClientRect();
        if (y < rect.top || y > rect.bottom) {
            return null;
        }
        const own = el.closest(".textSegment[data-segment-index]");
        if (own && this.textHolder.contains(own)) {
            return own;
        }
        return this._neighborSegmentAcrossGap(caret.node, x);
    }

    /**
     * The engine's caret placement at a point, normalized to a text node;
     * null when neither API exists or the point resolves to nothing.
     * @param {number} x - client x coordinate
     * @param {number} y - client y coordinate
     * @returns {{node: Node}|null}
     */
    static _caretAtPoint(x, y) {
        const doc = document;
        if (doc.caretRangeFromPoint) {
            const range = doc.caretRangeFromPoint(x, y);
            return range ? { node: range.startContainer } : null;
        }
        if (doc.caretPositionFromPoint) {
            const position = doc.caretPositionFromPoint(x, y);
            return position ? { node: position.offsetNode } : null;
        }
        return null;
    }

    /**
     * The segment span on the near side of a bare separator text node: the
     * click x decides against the gap's midpoint, so the left half of a gap
     * activates the preceding segment and the right half the following one.
     * @param {Node} gapNode - the separator text node the caret resolved to
     * @param {number} x - client x coordinate
     * @returns {Element|null}
     */
    _neighborSegmentAcrossGap(gapNode, x) {
        const parent = gapNode.parentElement;
        if (!parent || !this.textHolder.contains(parent)) {
            return null;
        }
        const siblings = Array.from(parent.childNodes);
        const at = siblings.indexOf(gapNode);
        if (at < 0) {
            return null;
        }
        const nearestSegment = (nodes, last) => {
            for (const node of nodes) {
                if (typeof node.matches !== "function") {
                    continue;
                }
                const found = node.matches(".textSegment[data-segment-index]")
                    ? [node]
                    : node.querySelectorAll(".textSegment[data-segment-index]");
                if (found.length > 0) {
                    return last ? found[found.length - 1] : found[0];
                }
            }
            return null;
        };
        const prev = nearestSegment(siblings.slice(0, at).reverse(), true);
        const next = nearestSegment(siblings.slice(at + 1), false);
        if (!prev && !next) {
            return null;
        }
        if (typeof document.createRange !== "function") {
            return next ?? prev;
        }
        const range = document.createRange();
        range.selectNodeContents(gapNode);
        const rect = range.getBoundingClientRect();
        const midpoint = rect.left + rect.width / 2;
        return x < midpoint ? (prev ?? next) : (next ?? prev);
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
        // Visibility is state-driven via the data-book-loaded root attribute.
        this.fileNameLabel.textContent = fileName;
    }

    // ========================================
    // Private Methods
    // ========================================

    /**
     * Build DOM from normalized flat leaves and nested-entry group ranges.
     *
     * Each display section becomes a <section class="textHolder"> holding
     * paragraphs (<p>), section dividers (<hr>) and image holders. The run of
     * image pages at each of its edges (overlay entries with `page`) gets a
     * card of its own before or after it (_takeEdgeImagePageRun,
     * _makeImagePageCard); the book's first image page (the cover) gets one of
     * its own. Entries are
     * first emitted as a flat token stream (_appendFlatSegment,
     * _appendSegmentGroup), which _layoutSection then lays out into paragraphs.
     * See docs-dev/browser-player-paragraph-structure.md
     *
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
        let imagePageCardCount = 0;
        for (const [sectionIndex, section] of sectionRanges.entries()) {
            // The image pages at the section's edges get a card of their own
            // per edge, so they are taken out of the anchors before the
            // section's tokens
            const openingRun = this._takeEdgeImagePageRun(section.startIndex, "before");
            const closingRun = this._takeEdgeImagePageRun(this._getLastEntryStart(section), "after");
            // The book's first image page (the cover) gets a card of its own
            const openingCards = sectionIndex === 0 ? BookText._splitFirstImagePage(openingRun) : [openingRun];
            for (const card of openingCards.filter((images) => images.length > 0)) {
                fragment.appendChild(this._makeImagePageCard(card, "opensSection", sectionIndex));
                imagePageCardCount++;
            }

            const tokens = [];
            let i = section.startIndex;
            while (i < section.endIndex) {
                const group = groupsByStartIndex.get(i);
                if (group && group.endIndex <= section.endIndex) {
                    this._appendSegmentGroup(tokens, group, addSectionDividers);
                    i = group.endIndex;
                } else {
                    this._appendFlatSegment(tokens, i, addSectionDividers);
                    i += 1;
                }
            }

            const textBlock = document.createElement("section");
            textBlock.className = "textHolder";
            textBlock.dataset.sectionIndex = sectionIndex;
            BookText._layoutSection(textBlock, tokens);

            // An image at a section's edge gets reduced padding there (main.css)
            if (BookText._isImageHolder(textBlock.firstChild)) {
                textBlock.classList.add("startsWithImage");
            }
            if (BookText._isImageHolder(textBlock.lastChild)) {
                textBlock.classList.add("endsWithImage");
            }

            fragment.appendChild(textBlock);
            if (closingRun.length > 0) {
                fragment.appendChild(this._makeImagePageCard(closingRun, "closesSection", sectionIndex));
                imagePageCardCount++;
            }
        }

        this.textHolder.replaceChildren(fragment);
        this.textHolder.classList.toggle("multipleTextHolders", sectionRanges.length + imagePageCardCount > 1);
        this.textHolder.style.display = "block";
        for (const textBlock of this.textHolder.querySelectorAll(".textHolder")) {
            textBlock.style.display = "block";
        }
        this._observeImages();
    }

    /**
     * Emits a flat leaf as tokens: its "before" images, leading text, segment
     * span, trailing text (or section divider) and "after" images.
     */
    _appendFlatSegment(tokens, index, addSectionDividers) {
        const anchor = this._getImageAnchor(index);
        const split = BookText._splitTextSegment(this.textSegments[index].text);
        this._appendLeading(tokens, split.before, anchor ? anchor.before : null);
        const contentMasks = this._getContentMasks(index, split);
        tokens.push({
            type: "inline",
            node: this._makeSegmentSpan(index, split.content, contentMasks),
            empty: !split.content,
            coverage: BookText._headingCoverage(split.content, contentMasks),
            visible: BookText._visibleLength(split.content),
        });
        this._appendTrailing(tokens, split.after, addSectionDividers, anchor ? anchor.after : null);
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

    /**
     * Emits a nested group as tokens, like _appendFlatSegment, with all child
     * leaves and the separators between them inside one inline group span.
     */
    _appendSegmentGroup(tokens, group, addSectionDividers) {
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
        this._appendLeading(tokens, splits[0].before, anchor ? anchor.before : null);

        const groupSpan = document.createElement("span");
        const groupHasAudio = this.textSegments
            .slice(firstIndex, lastIndex + 1)
            .some(BookText._isPlayableSegment);
        groupSpan.className = `segmentGroup ${groupHasAudio ? "hasAudio" : "noAudio"}`;
        groupSpan.dataset.groupIndex = group.groupIndex;
        groupSpan.dataset.groupStart = group.startIndex;
        groupSpan.dataset.groupEnd = group.endIndex;
        groupSpan.dataset.leafCount = group.leafCount;

        // Separators never carry heading style of their own; visible separator
        // text (eg an ornament between children) makes the group non-heading
        let coverage = "none";
        let visible = 0;
        for (let i = firstIndex; i <= lastIndex; i++) {
            const offset = i - firstIndex;
            const split = splits[offset];
            if (i > firstIndex) {
                appendSeparator(groupSpan, split.before, bridgeMask(offset - 1));
                coverage = BookText._combineCoverage(coverage, BookText._headingCoverage(split.before, null));
                visible += BookText._visibleLength(split.before);
            }

            groupSpan.appendChild(this._makeSegmentSpan(i, split.content, contentMasks[offset]));
            this.segmentGroupSpans[i] = groupSpan;
            coverage = BookText._combineCoverage(coverage, BookText._headingCoverage(split.content, contentMasks[offset]));
            visible += BookText._visibleLength(split.content);

            if (i < lastIndex) {
                // Block content (dividers, paragraph breaks) must not be put
                // inside an inline group. Valid producer data does not place a
                // structural break between children of one generated phrase;
                // if it does, the break stays inside the group's paragraph.
                appendSeparator(groupSpan, split.after, bridgeMask(offset));
                coverage = BookText._combineCoverage(coverage, BookText._headingCoverage(split.after, null));
                visible += BookText._visibleLength(split.after);
            }
        }

        tokens.push({ type: "inline", node: groupSpan, empty: false, coverage, visible });
        this._appendTrailing(tokens, splits.at(-1).after, addSectionDividers, anchor ? anchor.after : null);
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

    /** A top-level entry's "before" images, then its leading text. */
    _appendLeading(tokens, text, images = null) {
        this._appendImages(tokens, images);
        if (text) {
            tokens.push({ type: "text", text });
        }
    }

    /**
     * A top-level entry's trailing text, then its "after" images. Trailing
     * text with three or more line breaks becomes a section divider instead
     * when dividers are enabled. Images go before the divider, since they
     * belong to the section the divider closes.
     */
    _appendTrailing(tokens, text, addSectionDividers, images = null) {
        const isDivider = addSectionDividers && BookText._countLineBreaks(text) >= 3;
        if (text && !isDivider) {
            tokens.push({ type: "text", text });
        }
        this._appendImages(tokens, images);
        if (isDivider) {
            // "ornament": visible text (eg `* * *`) rather than blank lines
            tokens.push({ type: "divider", ornament: /\S/.test(text) });
        }
    }

    // ========================================
    // Paragraph layout
    // ========================================

    /**
     * Lays out a section's token stream into `section`: paragraphs (<p>),
     * headings (<h2>), section dividers (<hr>) and image holders.
     *
     * Tokens: {type: "text", text} for text between entries (whitespace, or
     * ornament text), {type: "inline", node, empty, coverage} for a segment or
     * group span, {type: "image", node} and {type: "divider"}.
     *
     * Only text between entries is structural. In it, two or more line breaks
     * end a paragraph, one becomes <br>, and three or more also mark the next
     * paragraph as following a space break. Line breaks inside a span (eg a
     * leaf with a merged ornament) are left to `white-space: pre-wrap`, so such
     * a span stays in one paragraph. Empty paragraphs are never created.
     *
     * A paragraph whose visible text is all heading-styled (`fmt` <h>) becomes
     * an <h2>. Its content is collected while it is open and placed when it
     * closes, once that is known.
     *
     * A blank-line divider (not an ornament) right after the section's first
     * paragraph, when that paragraph is short (a title-like line such as a
     * bold "Afterword", or a heading), becomes an ordinary paragraph boundary
     * instead of an <hr>, with no extra space-break gap.
     */
    static _layoutSection(section, tokens) {
        const items = BookText._prepareLayoutTokens(tokens);

        let paragraph = null; // the open paragraph: {content, afterSpaceBreak, coverage, visible}
        let textBlockCount = 0; // paragraphs and headings placed so far
        let pendingBreaks = 0; // line breaks since the last paragraph closed
        let pendingLineBreak = false; // a single line break inside the open paragraph
        let pendingIndent = ""; // whitespace before the next line's first content

        // The open paragraph's content, ready for content (flushes pending state)
        const contentTarget = () => {
            if (!paragraph) {
                paragraph = {
                    content: document.createDocumentFragment(),
                    afterSpaceBreak: pendingBreaks >= 3 && BookText._isTextBlock(section.lastChild),
                    coverage: "none",
                    visible: 0,
                };
            } else if (pendingLineBreak) {
                paragraph.content.appendChild(document.createElement("br"));
            }
            if (pendingIndent) {
                paragraph.content.appendChild(document.createTextNode(pendingIndent));
            }
            pendingBreaks = 0;
            pendingLineBreak = false;
            pendingIndent = "";
            return paragraph.content;
        };
        const addCoverage = (coverage) => {
            paragraph.coverage = BookText._combineCoverage(paragraph.coverage, coverage);
        };
        const closeParagraph = (lineBreaks) => {
            if (paragraph) {
                const element = document.createElement(paragraph.coverage === "heading" ? "h2" : "p");
                if (paragraph.afterSpaceBreak) {
                    element.className = "afterSpaceBreak";
                }
                element.appendChild(paragraph.content);
                section.appendChild(element);
                textBlockCount += 1;
            }
            paragraph = null;
            pendingLineBreak = false;
            pendingIndent = "";
            pendingBreaks = lineBreaks;
        };
        const appendBlock = (node) => {
            closeParagraph(0);
            section.appendChild(node);
        };

        for (const item of items) {
            if (item.type === "inline") {
                // An empty span is invisible; keep it out of paragraphs of its own
                if (item.empty && !paragraph && BookText._isTextBlock(section.lastChild)) {
                    section.lastChild.appendChild(item.node);
                } else {
                    contentTarget().appendChild(item.node);
                    addCoverage(item.coverage);
                    paragraph.visible += item.visible || 0;
                }
            } else if (item.type === "image") {
                if (item.inline && paragraph) {
                    paragraph.content.appendChild(item.node);
                    addCoverage("text");
                } else {
                    appendBlock(item.node);
                }
            } else if (item.type === "divider") {
                const isAfterTitleLine = !item.ornament && paragraph && textBlockCount === 0
                    && paragraph.visible <= BookText.TITLE_LINE_MAX_CHARS;
                if (isAfterTitleLine) {
                    closeParagraph(2);
                } else {
                    appendBlock(document.createElement("hr"));
                }
            } else {
                // Text: alternating content and line-break runs (horizontal
                // whitespace between line breaks is dropped; after the last one
                // it is the next line's indentation)
                const parts = item.text.split(/(\n(?:[^\S\n]*\n)*)/);
                for (const [k, part] of parts.entries()) {
                    if (k % 2 === 1) {
                        const lineBreaks = BookText._countLineBreaks(part);
                        if (!paragraph) {
                            pendingBreaks += lineBreaks;
                            pendingIndent = "";
                        } else if (lineBreaks + (pendingLineBreak ? 1 : 0) >= 2) {
                            closeParagraph(lineBreaks + (pendingLineBreak ? 1 : 0));
                        } else {
                            pendingLineBreak = true;
                            pendingIndent = "";
                        }
                    } else if (/\S/.test(part)) {
                        contentTarget().appendChild(document.createTextNode(part));
                        addCoverage("text");
                        paragraph.visible += BookText._visibleLength(part);
                    } else if (part) {
                        if (paragraph && !pendingLineBreak) {
                            paragraph.content.appendChild(document.createTextNode(part));
                        } else {
                            pendingIndent += part;
                        }
                    }
                }
            }
        }
        closeParagraph(0);
    }

    /**
     * Copies the tokens for layout: merges adjacent text, normalizes line
     * endings, and resolves the text around each run of images.
     *
     * The line breaks next to images are dropped, so the image's CSS margin
     * alone spaces it. Whitespace after the last line break (indentation) stays
     * with the text. Before dropping them, the line breaks decide where the
     * images go: two or more (a paragraph boundary) put them between
     * paragraphs; fewer put them inside the paragraph, provided paragraph
     * content follows (the layout also requires content before them).
     */
    static _prepareLayoutTokens(tokens) {
        const items = [];
        for (const token of tokens) {
            if (token.type === "text") {
                const text = token.text.replace(/\r\n?/g, "\n");
                const last = items.at(-1);
                if (last && last.type === "text") {
                    last.text += text;
                } else {
                    items.push({ type: "text", text });
                }
            } else {
                items.push({ ...token });
            }
        }

        let start = 0;
        while (start < items.length) {
            if (items[start].type !== "image") {
                start += 1;
                continue;
            }
            let end = start;
            while (end < items.length && items[end].type === "image") {
                end += 1;
            }

            let lineBreaks = 0;
            const before = items[start - 1];
            if (before && before.type === "text") {
                const match = before.text.match(/\n\s*$/);
                if (match) {
                    lineBreaks += BookText._countLineBreaks(match[0]);
                    before.text = before.text.slice(0, match.index);
                }
            }
            const after = items[end];
            if (after && after.type === "text") {
                const match = after.text.match(/^\s*\n/);
                if (match) {
                    lineBreaks += BookText._countLineBreaks(match[0]);
                    after.text = after.text.slice(match[0].length);
                }
            }

            const inline = lineBreaks < 2 && BookText._hasParagraphContentAt(items, end);
            for (let i = start; i < end; i++) {
                items[i].inline = inline;
            }
            start = end;
        }
        return items;
    }

    /** Whether paragraph content (a span or visible text) starts at items[index], past any blank text. */
    static _hasParagraphContentAt(items, index) {
        for (let i = index; i < items.length; i++) {
            const item = items[i];
            if (item.type === "inline") {
                return true;
            }
            if (item.type !== "text") {
                return false;
            }
            if (/\S/.test(item.text)) {
                return true;
            }
            if (item.text.includes("\n")) {
                return false;
            }
        }
        return false;
    }

    static _countLineBreaks(text) {
        return (text || "").split("\n").length - 1;
    }

    /** Number of non-whitespace characters in `text`. */
    static _visibleLength(text) {
        return (text || "").replace(/\s/g, "").length;
    }

    /** Whether the node is a paragraph-level text block (<p> or <h2>). */
    static _isTextBlock(node) {
        return Boolean(node && (node.tagName === "P" || node.tagName === "H2"));
    }

    /**
     * How heading formatting covers `text` (masks parallel to it, or null):
     * "none" when it has no visible characters, "heading" when every visible
     * character is heading-styled, "text" otherwise.
     */
    static _headingCoverage(text, masks) {
        let visible = false;
        for (let i = 0; i < (text || "").length; i++) {
            if (/\s/.test(text[i])) {
                continue;
            }
            if (!masks || !(masks[i] & TextFormat.HEADING)) {
                return "text";
            }
            visible = true;
        }
        return visible ? "heading" : "none";
    }

    static _combineCoverage(a, b) {
        if (a === "none") {
            return b;
        }
        if (b === "none") {
            return a;
        }
        return a === b ? a : "text";
    }

    /** Whether the DOM node (element or text node, or null) is an image holder. */
    static _isImageHolder(node) {
        return Boolean(node && node.classList && node.classList.contains("bookImage"));
    }

    _getImageAnchor(entryStartIndex) {
        return this.imageAnchors ? this.imageAnchors.get(entryStartIndex) : undefined;
    }

    _appendImages(tokens, images) {
        for (const image of images || []) {
            tokens.push({ type: "image", node: this._makeImageHolder(image) });
        }
    }

    /** First leaf of a display section's last top-level entry (a nested group or a flat leaf). */
    _getLastEntryStart(section) {
        const lastLeaf = section.endIndex - 1;
        const group = BookText._findGroup(this.textSegmentGroups || [], lastLeaf);
        return group && group.startIndex >= section.startIndex ? group.startIndex : lastLeaf;
    }

    /**
     * Removes and returns the image pages at a section edge: the leading run of
     * image-page entries (`page` set) of the entry's "before" images, or the
     * trailing run of its "after" images. Image-page entries elsewhere stay
     * and render among the text, as do all entries of files without pages.
     * The run's page boundaries (`page` values) are not used: on a vertical
     * scroll, consecutive pages (one image each in typical light novels) read
     * as one run, so the whole run shares one card. See docs-dev/epub-images.md
     * @returns {Array} overlay entries, possibly none
     */
    _takeEdgeImagePageRun(entryStartIndex, position) {
        const anchor = this._getImageAnchor(entryStartIndex);
        const images = anchor ? anchor[position] : null;
        if (!images || images.length === 0) {
            return [];
        }
        if (position === "before") {
            let count = 0;
            while (count < images.length && images[count].page) {
                count++;
            }
            return images.splice(0, count);
        }
        let start = images.length;
        while (start > 0 && images[start - 1].page) {
            start--;
        }
        return images.splice(start);
    }

    /**
     * Splits a run of image-page entries into its first page (adjacent entries
     * with the first entry's `page` value) and the rest. Used for the book's
     * first run, whose first page is the cover: the importer places a detected
     * cover as the book's first image page, and without one the first image
     * page is normally the cover page.
     * @returns {Array<Array>} [first page, rest]
     */
    static _splitFirstImagePage(run) {
        let count = 0;
        while (count < run.length && run[count].page === run[0].page) {
            count++;
        }
        return [run.slice(0, count), run.slice(count)];
    }

    /**
     * A card of its own for a run of image pages (text-less EPUB pages), styled
     * like a section's text block but holding only the pages' images. It
     * belongs to no section: no spans, no data-section-index.
     * @param {string} edge - "opensSection" or "closesSection" (data attribute
     *     naming the display section the run is before or after)
     */
    _makeImagePageCard(images, edge, sectionIndex) {
        const card = document.createElement("section");
        card.className = "textHolder textHolderStandalone startsWithImage endsWithImage";
        card.dataset[edge] = sectionIndex;
        for (const image of images) {
            card.appendChild(this._makeImageHolder(image));
        }
        return card;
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

        if (typeof img.addEventListener === "function") {
            img.addEventListener("click", (event) => this._onImageClick(event, holder, img));
        }

        this.imageHolders.push({
            holder, img, image,
            loadPromise: null, loadSettled: false, apply: null, onRemoteLoad: null,
        });
        return holder;
    }

    /**
     * Clicking a loaded image on a pointing device (not a touch device)
     * opens the lightbox with the image's already-loaded URL. Clicks on
     * placeholders still loading (or failed) do nothing, as do clicks on
     * touch devices. Stop propagation so the text-holder click handler
     * never sees the click.
     */
    _onImageClick(event, holder, img) {
        event.stopPropagation();
        if (!this.onImageClick || Util.isTouchDevice()) {
            return;
        }
        if (!holder.classList.contains("bookImageLoaded")) {
            return;
        }
        const src = img.currentSrc || img.src;
        if (src) {
            const index = this.imageHolders.findIndex((entry) => entry.holder === holder);
            if (index >= 0) {
                this.onImageClick(src, index);
            }
        }
    }

    /**
     * Load an image immediately, returning its URL after decoding (or null on
     * failure). The normal viewport observer may already have started this
     * load; ImageLoader.load joins that work instead of starting it twice.
     */
    loadImage(index) {
        const entry = this.imageHolders[index];
        if (!entry) {
            return Promise.resolve(null);
        }
        const src = entry.img.currentSrc || entry.img.src;
        if (entry.holder.classList.contains("bookImageLoaded") && src) {
            return Promise.resolve(src);
        }
        if (!entry.loadPromise || !this.imageLoader || entry.loadSettled) {
            return Promise.resolve(null);
        }
        this.imageLoader.load(entry.holder, entry.image, entry.apply, entry.onRemoteLoad);
        return entry.loadPromise;
    }

    _observeImages() {
        if (!this.imageLoader) {
            return;
        }
        for (const entry of this.imageHolders) {
            const { holder, img, image } = entry;
            entry.loadSettled = false;
            entry.loadPromise = new Promise((resolve) => {
                entry.resolveLoad = resolve;
            });
            const finish = (loaded, src = null) => {
                if (entry.loadSettled) {
                    return;
                }
                entry.loadSettled = true;
                holder.classList.remove("bookImageLoading");
                holder.classList.add(loaded ? "bookImageLoaded" : "bookImageError");
                entry.resolveLoad(loaded ? src : null);
            };
            entry.onRemoteLoad = () => holder.classList.add("bookImageLoading");
            entry.apply = (url) => {
                if (!url) {
                    finish(false);
                    return;
                }
                if (typeof img.decode === "function") {
                    img.src = url;
                    img.decode().then(() => finish(true, url), () => finish(false));
                } else {
                    img.addEventListener("load", () => finish(true, url), { once: true });
                    img.addEventListener("error", () => finish(false), { once: true });
                    img.src = url;
                }
            };
            this.imageLoader.observe(holder, image, entry.apply, entry.onRemoteLoad);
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

        // One inline group cannot span sibling section blocks. Producer data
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
     * Scroll a span element into view, animating by default. A pending
     * setInstantNextScroll() request makes this one scroll jump instead.
     * @param {HTMLElement|null} span - The span element, or null
     * @private
     */
    _scrollSpanIntoView(span, block = 'center') {
        // Scrolls are suppressed while a tabbable control holds focus —
        // a keyboard-only state, so the page never moves under Tab.
        if (span && !Util.isTabbableControlFocused()) {
            const instant = this._instantScrollPending;
            this._instantScrollPending = false;
            span.scrollIntoView({
                behavior: instant ? 'auto' : 'smooth',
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

        for (const image of images) {
            if (!image || !Number.isInteger(image.leafIndex) || image.leafIndex < 0 || image.leafIndex >= leafCount) {
                continue;
            }
            if (image.position !== "before" && image.position !== "after") {
                continue;
            }
            const group = BookText._findGroup(groups, image.leafIndex);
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

    /**
     * The nested group containing a leaf, or null. Groups are ordered and
     * non-overlapping (binary search).
     */
    static _findGroup(groups, leafIndex) {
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
