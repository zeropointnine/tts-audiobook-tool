/**
 * Publishes the highlight-band padding as CSS custom properties, measured
 * from the book text's actual layout geometry, so each band fills its line
 * box exactly on the current engine and font.
 *
 * The padding that makes a band fill a line box is the leading above and
 * below the inline box — but those two gaps are not necessarily equal, and
 * neither is a font-metric constant in em. Measured on Noto Serif at
 * line-height 1.6 (headless Chromium 157 / Firefox 159):
 *
 *   - Chromium puts the inline box flush with floor(half-leading) below the
 *     line-box top and gives the fractional remainder to the bottom gap
 *     (32px: 7.0px above, 8.19px below), so a symmetric half-leading pad
 *     overshoots the top by up to a pixel more than the bottom.
 *   - Firefox splits the leading evenly, but the inline box height is
 *     quantized to whole pixels (45px at 32px, 26px at 18px), so the gap in
 *     em varies with the text size (0.097em at 32px, 0.078em at 18px) and a
 *     value measured at one size is wrong at another.
 *
 * The gaps are therefore measured directly from a wrapped probe block in
 * the running engine — the first line's offset from the block top, and the
 * pitch between the first two lines — and re-measured whenever the text
 * size can change (the data-book-text-size attribute, and viewport
 * resizes, which move the 600px media-query sizes). The result is
 * expressed in em relative to the measured size. Headings are measured
 * separately, at their own 1.2em bold size (see .textHolder > h2 in
 * main.css): the whole-pixel quantization above means the body value in
 * em does not carry into the heading size either (Chromium: 0.219em at
 * 32px, 0.234em at 38.4px bold). Sets on the root element:
 *
 *   --band-pad-top     vertical padding above a band that fills the line box
 *   --band-pad-bottom  vertical padding below a band that fills the line box
 *                      (.textSegment, .segmentGroup — inner segments use the
 *                      same band as the group, so both read as one height)
 *   --band-pad-top-heading / --band-pad-bottom-heading
 *                      the same, for headings (overridden on h2 in main.css)
 *
 * Canvas font-bounding-box metrics are not a substitute: they are
 * guaranteed to agree with neither engine's layout metrics nor its gap
 * distribution.
 *
 * See docs-dev/player-highlight-color-taxonomy.md ("Line-gap contiguity").
 */
class BandMetrics {

    /**
     * Measure the body and heading line-box gaps and publish the four
     * --band-pad-* properties. Idempotent; leaves the CSS fallback values
     * in place when measurement is unavailable.
     */
    static update() {
        if (!document.body) {
            return;
        }
        // Body text (.textHolder) and headings (.textHolder > h2), the
        // latter at its own 1.2em bold size: the gaps are measured at the
        // size they are used at, since whole-pixel quantization means the
        // em value is not portable between sizes.
        this._measure("--band-pad-top", "--band-pad-bottom",
            "var(--book-text-size)", "normal");
        this._measure("--band-pad-top-heading", "--band-pad-bottom-heading",
            "calc(1.2 * var(--book-text-size))", "bold");
    }

    /**
     * Measure one probe's top and bottom gaps and publish them, in em
     * relative to the probe's font size, under the given property names.
     * The previous values are cleared first, so a failed measurement
     * falls back to the CSS values rather than retaining the previous
     * text size's values (the em gaps are not portable between sizes).
     * Each gap is floored at 0: padding never extends the band past the
     * line-box edge on a side where the inline box sits inside it. (If
     * the inline box itself is taller than the line height, no amount of
     * padding can keep the band inside the line box; the band then
     * follows the inline box, which is the least surprising outcome.)
     * @param {string} topProperty
     * @param {string} bottomProperty
     * @param {string} fontSizeCss
     * @param {string} fontWeight
     * @private
     */
    static _measure(topProperty, bottomProperty, fontSizeCss, fontWeight) {
        document.documentElement.style.removeProperty(topProperty);
        document.documentElement.style.removeProperty(bottomProperty);
        const probe = this._createProbe(fontSizeCss, fontWeight);
        try {
            const cs = getComputedStyle(probe);
            const fontSize = parseFloat(cs.fontSize);
            const lineHeightPx = this._lineHeightPx(cs, fontSize);
            const first = this._firstLineRect(probe);
            const pitch = first && this._linePitch(probe, first);
            if (!fontSize || !lineHeightPx || !first || !pitch) {
                return;
            }
            // Sanity check: the measured pitch is the line-height the
            // engine actually laid out, so it must agree with the
            // computed line-height (within a pixel of engine rounding).
            // A larger disagreement means the probe measurement is
            // suspect, so leave the CSS fallback values in place.
            if (Math.abs(pitch - lineHeightPx) > 1) {
                return;
            }
            const topGap = first.top - probe.getBoundingClientRect().top;
            document.documentElement.style.setProperty(topProperty, `${Math.max(0, topGap / fontSize)}em`);
            document.documentElement.style.setProperty(bottomProperty, `${Math.max(0, (pitch - topGap - first.height) / fontSize)}em`);
        } finally {
            probe.remove();
        }
    }

    /**
     * A narrow, offscreen block carrying .textHolder's font styling (keep in
     * sync with main.css), wrapping long enough text for at least two lines
     * so the line pitch can be measured. visibility:hidden keeps it
     * measurable (layout still runs for hidden elements) while out of the
     * way, and the em width keeps the wrap count stable at every text size.
     * @param {string} fontSizeCss
     * @param {string} fontWeight
     * @returns {HTMLDivElement}
     * @private
     */
    static _createProbe(fontSizeCss, fontWeight) {
        const probe = document.createElement("div");
        probe.style.cssText =
            "position:absolute;top:0;left:0;visibility:hidden;pointer-events:none;" +
            "margin:0;padding:0;width:4em;" +
            `font-family:serif;font-size:${fontSizeCss};font-weight:${fontWeight};line-height:1.6;`;
        probe.textContent =
            "The quick brown fox jumps over the lazy dog again and again and again.";
        document.body.appendChild(probe);
        return probe;
    }

    /**
     * The rect of the probe's first character — its height is the inline
     * box height the line box is built around, and its top is where that
     * box sits inside the first line box.
     * @param {HTMLDivElement} probe
     * @returns {DOMRect|null}
     * @private
     */
    static _firstLineRect(probe) {
        const textNode = probe.firstChild;
        if (!textNode) {
            return null;
        }
        const range = document.createRange();
        range.setStart(textNode, 0);
        range.setEnd(textNode, 1);
        const rect = range.getBoundingClientRect();
        return rect.height > 0 ? rect : null;
    }

    /**
     * Distance between the tops of the first two lines, i.e. the line
     * box pitch the engine actually lays out (not assumed to be
     * 1.6 * font-size).
     * @param {HTMLDivElement} probe
     * @param {DOMRect} first - Rect of the first character
     * @returns {number|null} Null when the probe wrapped to only one line
     * @private
     */
    static _linePitch(probe, first) {
        const textNode = probe.firstChild;
        if (!textNode) {
            return null;
        }
        const range = document.createRange();
        for (let i = 1; i < textNode.length; i++) {
            range.setStart(textNode, i);
            range.setEnd(textNode, i + 1);
            const rect = range.getBoundingClientRect();
            if (rect.height > 0 && rect.top - first.top > 1) {
                return rect.top - first.top;
            }
        }
        return null;
    }

    /**
     * Line-height in px; unitless computed values (eg "1.6") are resolved
     * against the font size here. Used only as a sanity check — the pitch
     * is measured, not derived from it.
     * @param {CSSStyleDeclaration} cs
     * @param {number} fontSize
     * @returns {number} NaN when the line-height cannot be determined
     * @private
     */
    static _lineHeightPx(cs, fontSize) {
        const raw = cs.lineHeight;
        if (raw.endsWith("px")) {
            return parseFloat(raw);
        }
        const ratio = parseFloat(raw);
        return Number.isFinite(ratio) ? ratio * fontSize : NaN;
    }
}

// Scripts load in <head>, before <body> exists: measure once the DOM is
// ready, and again when fonts are ready (a no-op re-measure for system fonts).
if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => BandMetrics.update());
} else {
    BandMetrics.update();
}
if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => BandMetrics.update());
}
// Re-measure when the text size changes: the gaps are only approximately
// constant in em (see the header), so a value measured at one size must
// not be carried into another. The data-book-text-size attribute is the
// menu's text-size control; viewport resizes move the 600px media-query
// sizes without touching the attribute.
new MutationObserver(() => BandMetrics.update()).observe(
    document.documentElement,
    { attributes: true, attributeFilter: ["data-book-text-size"] }
);
let resizeTimer;
window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => BandMetrics.update(), 150);
});
