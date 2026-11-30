"use strict";

/**
 * Lazily loads images embedded in the ABR file, as their placeholders approach the viewport.
 *
 * Images are given as {id, mime, offset, length} byte locations within the source:
 * - Local File: a Blob slice, so nothing is read until the browser decodes the image
 * - RemoteFileLike (URL mode): an HTTP Range request for just the image bytes
 *
 * All object URLs are revoked and observers disconnected on reset / source change.
 */
class ImageLoader {

    // Generous margin so images are usually decoded before they scroll into view
    static ROOT_MARGIN = "1500px 0px";

    source = null;
    observer = null;
    pending = new Map(); // observed element -> { image, apply }
    objectUrls = new Set();
    generation = 0;

    /**
     * @param {File|RemoteFileLike|null} source - the audiobook file the images live in
     */
    setSource(source) {
        this.reset();
        this.source = source || null;
    }

    reset() {
        this.generation += 1;
        if (this.observer) {
            this.observer.disconnect();
            this.observer = null;
        }
        this.pending.clear();
        for (const url of this.objectUrls) {
            URL.revokeObjectURL(url);
        }
        this.objectUrls.clear();
        this.source = null;
    }

    /**
     * Loads `image` once `target` nears the viewport.
     * @param {Element} target - placeholder element (already in the document)
     * @param {Object} image - normalized image entry
     * @param {Function} apply - (objectUrl|null) => void; null on failure
     */
    observe(target, image, apply) {
        if (!this.source) {
            return;
        }
        if (typeof IntersectionObserver === "undefined") {
            this._load(image, apply);
            return;
        }
        if (!this.observer) {
            this.observer = new IntersectionObserver(this._onIntersect, { rootMargin: ImageLoader.ROOT_MARGIN });
        }
        this.pending.set(target, { image, apply });
        this.observer.observe(target);
    }

    _onIntersect = (entries, observer) => {
        for (const entry of entries) {
            if (!entry.isIntersecting) {
                continue;
            }
            observer.unobserve(entry.target);
            const job = this.pending.get(entry.target);
            this.pending.delete(entry.target);
            if (job) {
                this._load(job.image, job.apply);
            }
        }
    }

    async _load(image, apply) {
        const generation = this.generation;
        try {
            const blob = await ImageLoader.makeBlob(this.source, image);
            if (generation !== this.generation) {
                return; // File changed while loading
            }
            const url = URL.createObjectURL(blob);
            this.objectUrls.add(url);
            apply(url);
        } catch (error) {
            if (generation !== this.generation) {
                return;
            }
            console.warn("Couldn't load embedded image", image.id, error);
            apply(null);
        }
    }

    /**
     * Returns a Blob of the image bytes, typed with the overlay's mime.
     */
    static async makeBlob(source, image) {
        const end = image.offset + image.length;
        if (typeof source.readRange === "function") {
            // URL mode: fetch only this byte range
            const buffer = await source.readRange(image.offset, end);
            if (buffer.byteLength !== image.length) {
                throw new Error(`Unexpected image byte count ${buffer.byteLength} (expected ${image.length})`);
            }
            return new Blob([buffer], { type: image.mime });
        }
        // Local file: a lazy slice; no bytes are read here
        return source.slice(image.offset, end, image.mime);
    }
}
