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
    controller = null;
    locations = null;
    observer = null;
    pending = new Map(); // observed element -> { image, apply, onRemoteLoad }
    active = new Map(); // target -> job currently loading
    objectUrls = new Set();
    generation = 0;

    /**
     * @param {File|RemoteFileLike|null} source - the audiobook file the images live in
     * @param {Function|null} resolveLocations - optional shared trailing-box lookup
     */
    setSource(source, resolveLocations = null) {
        this.reset();
        this.source = source || null;
        if (this.source) {
            this.controller = new AbortController();
        }
        if (this.controller && resolveLocations) {
            const { signal } = this.controller;
            // Let the reader finish setting up text and audio before starting the index lookup.
            this.locations = Promise.resolve()
                .then(() => signal.aborted ? null : resolveLocations({ signal }))
                .catch((error) => {
                    if (!signal.aborted) {
                        console.warn("Couldn't locate embedded images", error);
                    }
                    return null;
                });
        }
    }

    reset() {
        this.generation += 1;
        this.controller?.abort();
        this.controller = null;
        this.locations = null;
        if (this.observer) {
            this.observer.disconnect();
            this.observer = null;
        }
        this.pending.clear();
        this.active.clear();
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
     * @param {Function|null} onRemoteLoad - called when a URL image starts waiting
     */
    observe(target, image, apply, onRemoteLoad = null) {
        if (!this.source) {
            return;
        }
        if (typeof IntersectionObserver === "undefined") {
            this.load(target, image, apply, onRemoteLoad);
            return;
        }
        if (!this.observer) {
            this.observer = new IntersectionObserver(this._onIntersect, { rootMargin: ImageLoader.ROOT_MARGIN });
        }
        this.pending.set(target, { image, apply, onRemoteLoad });
        this.observer.observe(target);
    }

    /**
     * Start an observed image now, or join a load already in flight for the
     * same target. This is used by lightbox navigation for off-screen images.
     */
    load(target, image, apply, onRemoteLoad = null) {
        if (!this.source) {
            apply(null);
            return;
        }
        if (this.active.has(target)) {
            return;
        }
        let job = this.pending.get(target);
        if (job) {
            this.pending.delete(target);
            this.observer?.unobserve(target);
        } else {
            job = { image, apply, onRemoteLoad };
        }
        this.active.set(target, job);
        const cleanup = () => {
            if (this.active.get(target) === job) {
                this.active.delete(target);
            }
        };
        this._load(job.image, job.apply, job.onRemoteLoad).then(cleanup, cleanup);
    }

    _onIntersect = (entries, observer) => {
        for (const entry of entries) {
            if (!entry.isIntersecting) {
                continue;
            }
            observer.unobserve(entry.target);
            const job = this.pending.get(entry.target);
            if (job) {
                this.load(entry.target, job.image, job.apply, job.onRemoteLoad);
            }
        }
    }

    async _load(image, apply, onRemoteLoad) {
        const { generation, source, locations } = this;
        const { signal } = this.controller;
        try {
            if (typeof source.readRange === "function") {
                onRemoteLoad?.();
            }
            if (image.offset === undefined) {
                const location = (await locations)?.get(image.id);
                if (generation !== this.generation) return;
                if (!location) {
                    apply(null);
                    return;
                }
                image = { ...image, ...location };
            }
            const blob = await ImageLoader.makeBlob(source, image, signal);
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
    static async makeBlob(source, image, signal) {
        const end = image.offset + image.length;
        if (typeof source.readRange === "function") {
            // Let the browser deprioritize illustrations relative to playback and metadata.
            const buffer = await source.readRange(image.offset, end, { signal, priority: "low" });
            if (buffer.byteLength !== image.length) {
                throw new Error(`Unexpected image byte count ${buffer.byteLength} (expected ${image.length})`);
            }
            return new Blob([buffer], { type: image.mime });
        }
        // Local file: a lazy slice; no bytes are read here
        return source.slice(image.offset, end, image.mime);
    }
}
