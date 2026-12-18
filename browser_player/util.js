/**
 * Utility functions for the audiobook player
 */
class Util {
    /**
     * Escapes HTML characters to prevent XSS
     */
    static escapeHtml(unsafe) {
        return unsafe
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;")    
    }

    /**
     * Generates a 32-bit hash of an object using FNV-1a algorithm.
     *
     * Objects are converted to a stable deep representation before hashing so
     * nested object keys affect identity regardless of insertion order.
     */
    static getObjectHash(obj) {
        const str = Util.stableStringify(obj);
        return Util.getStringHash(str);
    }

    static getStringHash(str) {
        // FNV-1a Hashing Algorithm
        let hash = 2166136261; // FNV offset basis
        for (let i = 0; i < str.length; i++) {
            hash ^= str.charCodeAt(i);
            // Perform 32-bit integer multiplication
            hash = Math.imul(hash, 16777619); // FNV prime
        }
        // Convert to unsigned hex string
        return (hash >>> 0).toString(16);
    }

    /**
     * Stable deep JSON serialization with sorted object keys.
     */
    static stableStringify(value) {
        return JSON.stringify(Util.toStableObject(value));
    }

    static toStableObject(value) {
        if (Array.isArray(value)) {
            return value.map((item) => Util.toStableObject(item));
        }
        if (value && typeof value === "object") {
            const result = {};
            for (const key of Object.keys(value).sort()) {
                result[key] = Util.toStableObject(value[key]);
            }
            return result;
        }
        return value;
    }

    /**
     * Returns true if device has a touch interface, hand-wavey test
     */
    static isTouchDevice() {
        return !window.matchMedia("(pointer:fine)").matches
    }

    /**
     * Returns true if device has persistent keyboard support, hand-wavey test
     */
    static hasPersistentKeyboard() {
        const hasFinePointer = window.matchMedia("(pointer: fine)").matches;
        const hasHoverSupport = window.matchMedia("(hover: hover)").matches;
        return (hasFinePointer && hasHoverSupport);
    }

    /**
     * Returns true when the focused element is one of the page's tabbable
     * controls — the elements marked .tabbableControl in the markup (see
     * index.html for the tab order). Focus on those is keyboard-only (Tab):
     * clicks and taps never focus them, so this doubles as a reliable
     * "user is tabbing through the controls" signal.
     */
    static isTabbableControlFocused() {
        const el = document.activeElement;
        return !!(el && el.closest && el.closest(".tabbableControl"));
    }

    /**
     * Wires keyboard and focus behavior for a div-based button — an element
     * that isn't a native <button>, so button behavior needs explicit
     * wiring:
     * - Enter/Space activate, like a native button. preventDefault stops
     *   Space from scrolling the page; the repeat check stops a held key
     *   from firing repeatedly; stopPropagation keeps a handled key from
     *   an ancestor div-button activating too (matters for nested
     *   controls, eg the bookmark row's delete button inside a clickable
     *   row).
     * - pointerdown preventDefault suppresses the focus a mouse or touch
     *   press would otherwise set, keeping focus on these controls
     *   keyboard-only (Tab).
     * @param {HTMLElement} el - The element acting as a button
     * @param {Function} onActivate - Activation callback (Enter/Space)
     */
    static wireDivButton(el, onActivate) {
        el.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                e.stopPropagation();
                if (!e.repeat) {
                    onActivate();
                }
            }
        });
        el.addEventListener('pointerdown', (e) => { e.preventDefault(); });
    }

    /**
     * Splits a string into leading whitespace, content, and trailing whitespace
     */
    static splitWhitespace(str) {
        // Match leading whitespace, content, and trailing whitespace
        str = str || "";
        const match = str.match(/^(\s*)(.*?)(\s*)$/);
        if (!match) {
            // This should not happen with the current regex,
            // but as a safeguard, return empty parts if match fails.
            return {
                before: "",
                content: str,
                after: ""
            };
        }
        return {
            before: match[1],
            content: match[2],
            after: match[3]
        };
    }

    /**
     * Converts milliseconds to a human-readable string (e.g., "1m30s" or "30s")
     */
    static msToString(milliseconds) {
        const totalSeconds = Math.floor(milliseconds / 1000);
        const minutes = Math.floor(totalSeconds / 60);
        const seconds = totalSeconds % 60;
        if (minutes > 0) {
            return `${minutes}m${seconds}s`;
        } else {
            return `${seconds}s`;
        }
    }

    /**
     * Returns a url-decoded url string if it is url-encoded, else identity.
     * 
     * Use case is user copy-pasting the url queryparam value in the address bar, 
     * which is in url-encoded format
     */
    static undecodeUrl(url) {
        try {
            const decoded = decodeURIComponent(url);
            // If the decoded version looks more like a URL (contains ://), use it
            if (decoded.includes('://') && !url.includes('://')) {
                url = decoded;
            }
        } catch (e) {
            // Use original value
        }
        return url;
    }

    /**
     * Verifies that only the given `requiredKeys` exist in `object`, and with non-null values.
     * With additional `optionalKeys`.`
     * Returns error message string or empty string
     */
    static validateObject(object, requiredKeys, optionalKeys=[]) {
        for (const key of requiredKeys) {
            if (object[key] === null || object[key] === undefined) {
                return `missing key in object: ${key}`;
            }
        }
        for (const key in object) {
            if (!requiredKeys.includes(key) && !optionalKeys.includes(key)) {
                return `unexpected key in object: ${key}`;
            }
        }
        return "";
    }

    /**
     * Is character a letter or number (unicode category 'L' or 'N')
     */
    static isLetterOrNumber(char) {
        return /[\p{L}\p{N}]/u.test(char);
    }
}
