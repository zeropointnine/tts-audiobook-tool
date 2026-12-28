"use strict";

/**
 * Full-viewport lightbox for an embedded book image.
 *
 * Shown when a loaded image in the book text is clicked on a pointing
 * (non-touch) device. The image is duplicated at natural size, capped to
 * the viewport with its aspect ratio preserved, over a backdrop darker
 * than the scrim's (80% black in both themes). Clicking
 * the backdrop or the image hides it; App.onKeyDown hides it
 * on any handled key (Escape consumes the key). Playback is untouched.
 * Sits above every other layer, including the player and the panels.
 */
class ImageOverlay {

    /**
     * @param {Object} config - Configuration object
     * @param {HTMLElement} config.overlay - The full-viewport overlay element
     * @param {HTMLElement} config.img - The overlay's <img>
     * @param {Function} [config.onShow] - Called after the overlay is shown
     * @param {Function} [config.onHide] - Called after the overlay is hidden
     */
    constructor(config) {
        const requiredKeys = ["overlay", "img"];
        const err = Util.validateObject(config, requiredKeys, ["onShow", "onHide"]);
        if (err) {
            throw new Error(err);
        }

        this.overlay = config.overlay;
        this.img = config.img;
        this.onShow = config.onShow || null;
        this.onHide = config.onHide || null;

        this.overlay.addEventListener("click", this._onClick.bind(this));
        this.img.addEventListener("click", this._onImageClick.bind(this));
    }

    isShowing() {
        return ShowUtil.isShowing(this.overlay);
    }

    /**
     * Show the overlay with a duplicate of the image at `src` (an object URL
     * already loaded for the book-text placeholder).
     */
    show(src) {
        if (!src) {
            return;
        }
        this.img.src = src;
        ShowUtil.show(this.overlay, "flex");
        document.body.classList.add("bodyNoScroll");
        this.onShow?.();
    }

    hide() {
        if (!this.isShowing()) {
            return;
        }
        ShowUtil.hide(this.overlay);
        document.body.classList.remove("bodyNoScroll");
        this.onHide?.();
    }

    /**
     * Clicks on the backdrop hide. Clicks on the image itself are handled
     * separately by _onImageClick.
     * @private
     */
    _onClick(e) {
        if (e.target === this.overlay) {
            this.hide();
        }
    }

    /**
     * Clicking the image hides the lightbox. Kept as its own handler so
     * image-specific behavior can be added here later, independently of
     * the backdrop handler. Stop propagation so the backdrop handler
     * never sees image clicks.
     * @private
     */
    _onImageClick(e) {
        e.stopPropagation?.();
        this.hide();
    }
}
