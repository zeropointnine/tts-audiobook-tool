/**
 * Publishes the highlight-band padding as CSS custom properties, measured
 * from the book text's actual font metrics, so each band fills its line box
 * exactly on the current engine and font.
 *
 * The padding that makes a band fill its line box is the half-leading —
 * (line-height - content area) / 2 — and the content area (the font's
 * ascent + descent) is resolved differently by each engine (and each font),
 * so a fixed em value overshoots on some (eg Firefox) and undershoots on
 * others. The content area is therefore measured from the layout engine
 * itself: the border-box height of a probe inline element is exactly the
 * geometry the line box is computed from, so the value matches the renderer
 * by construction. (Canvas font-bounding-box metrics are not guaranteed to
 * agree with an engine's layout metrics — observed on Firefox: a content
 * area taller than its line boxes support, which collapsed the matte and
 * left the bands short of the line gaps.)
 *
 * The result is expressed in em, so it depends only on the font's metrics,
 * not the text size: one measurement is valid at every --book-text-size and
 * for the scaled heading text. Sets on the root element:
 *
 *   --band-pad-y  vertical padding for a band that fills the line box
 *                 (.textSegment, .segmentGroup — inner segments use the same
 *                 band as the group, so both read as one height)
 *
 * See docs-dev/player-highlight-color-taxonomy.md ("Line-gap contiguity").
 */
class BandMetrics {

    /**
     * Measure the font and publish --band-pad-y. Idempotent;
     * leaves the CSS fallback values in place when measurement is unavailable.
     */
    static update() {
        const wrap = this._createProbe();
        try {
            const probe = wrap.firstElementChild;
            const cs = getComputedStyle(probe);
            const fontSize = parseFloat(cs.fontSize);
            const lineHeightPx = this._lineHeightPx(cs, fontSize);
            const contentPx = probe.getBoundingClientRect().height;
            if (!fontSize || !lineHeightPx || !(contentPx > 0)) {
                return;
            }
            // Half-leading in em: a font-metric constant, independent of the
            // text size (both the content area and the line-height scale
            // with it). Floored at 0 so a font with unusually tall metrics
            // can never overshoot the line box.
            const bandPadEm = Math.max(0, (lineHeightPx - contentPx) / (2 * fontSize));
            document.documentElement.style.setProperty("--band-pad-y", `${bandPadEm}em`);
        } finally {
            wrap.remove();
        }
    }

    /**
     * An offscreen, out-of-flow wrapper holding a probe inline element that
     * carries .textHolder's font styling (keep in sync with main.css), so the
     * font properties resolve without a loaded book. The probe must stay
     * inline — positioning it would blockify it and its border box would
     * report the line box instead of the content area — and visibility:hidden
     * keeps it measurable (layout still runs for hidden elements) while out
     * of the way.
     * @returns {HTMLDivElement}
     * @private
     */
    static _createProbe() {
        const wrap = document.createElement("div");
        wrap.style.cssText =
            "position:absolute;top:0;left:0;visibility:hidden;pointer-events:none;";
        const probe = document.createElement("span");
        probe.style.cssText =
            "font-family:serif;font-size:var(--book-text-size);line-height:1.6;";
        probe.textContent = "Hg";
        wrap.appendChild(probe);
        document.body.appendChild(wrap);
        return wrap;
    }

    /**
     * Line-height in px; unitless computed values (eg "1.6") are resolved
     * against the font size here.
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