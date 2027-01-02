"use strict";

/**
 * Full-viewport lightbox for an embedded book image.
 *
 * Shown when a loaded image in the book text is clicked on a pointing
 * (non-touch) device. The image is duplicated and scaled to fit the viewport
 * in either direction with its aspect ratio preserved, over a backdrop darker
 * than the scrim's (80% black in both themes). Clicking
 * the backdrop or the image hides it; App.onKeyDown hides it
 * on any handled key (Escape consumes the key). Previous/next controls
 * navigate the book's images without wrapping at either end. Playback is
 * untouched.
 * Sits above every other layer, including the player and the panels.
 */
class ImageOverlay {

    /**
     * @param {Object} config - Configuration object
     * @param {HTMLElement} config.overlay - The full-viewport overlay element
     * @param {HTMLElement} config.img - The overlay's <img>
     * @param {HTMLElement} [config.previousButton] - Previous-image button
     * @param {HTMLElement} [config.nextButton] - Next-image button
     * @param {Function} [config.onShow] - Called after the overlay is shown
     * @param {Function} [config.onHide] - Called after the overlay is hidden
     * @param {Function} [config.onNavigate] - (index) => src or Promise<src>
     */
    constructor(config) {
        const requiredKeys = ["overlay", "img"];
        const err = Util.validateObject(config, requiredKeys, [
            "previousButton", "nextButton", "onShow", "onHide", "onNavigate",
        ]);
        if (err) {
            throw new Error(err);
        }

        this.overlay = config.overlay;
        this.img = config.img;
        this.previousButton = config.previousButton || null;
        this.nextButton = config.nextButton || null;
        this.onShow = config.onShow || null;
        this.onHide = config.onHide || null;
        this.onNavigate = config.onNavigate || null;
        this.index = -1;
        this.imageCount = 0;
        this.navigationRequest = 0;
        this.navigationPending = false;

        this.overlay.addEventListener("click", this._onClick.bind(this));
        this.img.addEventListener("click", this._onImageClick.bind(this));
        this.previousButton?.addEventListener("click", () => this.navigate(-1));
        this.nextButton?.addEventListener("click", () => this.navigate(1));
    }

    isShowing() {
        return ShowUtil.isShowing(this.overlay);
    }

    /**
     * Show the overlay with a duplicate of the image at `src` (an object URL
     * already loaded for the book-text placeholder). `index` and `imageCount`
     * describe the book's image order for the navigation controls.
     */
    show(src, index = 0, imageCount = 1) {
        if (!src) {
            return;
        }
        this.navigationRequest += 1;
        this.navigationPending = false;
        this.index = index;
        this.imageCount = Math.max(1, imageCount);
        this.img.src = src;
        const wasShowing = this.isShowing();
        ShowUtil.show(this.overlay, "flex");
        document.body.classList.add("bodyNoScroll");
        this._updateNavigation();
        if (!wasShowing) {
            this.onShow?.();
        }
    }

    hide() {
        if (!this.isShowing()) {
            return;
        }
        this.navigationRequest += 1;
        this.navigationPending = false;
        ShowUtil.hide(this.overlay);
        document.body.classList.remove("bodyNoScroll");
        this._updateNavigation();
        this.onHide?.();
    }

    /**
     * Navigate to an adjacent image, if one exists. The index changes only
     * after its source is available, so a slow load cannot leave the lightbox
     * showing one image while its controls describe another.
     * @param {number} direction - -1 for previous, 1 for next
     * @returns {boolean} whether the lightbox consumed the navigation attempt
     * @private
     */
    navigate(direction) {
        if (!this.isShowing()) {
            return false;
        }
        // Arrow keys remain consumed while a load is in flight. Ignoring a
        // second request avoids out-of-order image updates and duplicate loads.
        if (this.navigationPending) {
            return true;
        }
        const targetIndex = this.index + direction;
        if (targetIndex < 0 || targetIndex >= this.imageCount) {
            return false;
        }

        const request = ++this.navigationRequest;
        this.navigationPending = true;
        let result;
        try {
            result = this.onNavigate?.(targetIndex);
        } catch {
            this.navigationPending = false;
            return true;
        }
        Promise.resolve(result).then(
            (src) => this._finishNavigation(request, targetIndex, src),
            () => this._finishNavigation(request, targetIndex, null),
        );
        return true;
    }

    _finishNavigation(request, targetIndex, src) {
        if (request !== this.navigationRequest || !this.isShowing()) {
            return;
        }
        this.navigationPending = false;
        if (!src) {
            return;
        }
        this.index = targetIndex;
        this.img.src = src;
        this._updateNavigation();
    }

    _updateNavigation() {
        const showing = this.isShowing();
        if (this.previousButton) {
            this.previousButton.hidden = !showing || this.index <= 0;
        }
        if (this.nextButton) {
            this.nextButton.hidden = !showing || this.index >= this.imageCount - 1;
        }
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
