"use strict";

/**
 * Manages the header / top-of-page elements: the heading, "load file"
 * and "load url" inputs, last-file-name display, and help text.
 * (The load prompt is styled state-driven via the data-book-loaded
 * root attribute; this class does not touch it.)
 */
class Header {

    /**
     * App name used for the document.title suffix in loaded states.
     * Distinct from the default heading text (captured from the markup),
     * which includes the "player" qualifier.
     */
    static APP_NAME = "tts-audiobook-tool";

    /**
     * Single source of truth for the DOM elements this class manages:
     * property name -> selector (within mainEl). Both the assignments
     * and the fail-fast validation are derived from this map.
     */
    static ELEMENT_SELECTORS = {
        fileInput: "#loadFileInput",
        loadLocalButtonLabel: "#loadLocalButtonLabel",
        urlInput: "#loadUrlInput",
        loadUrlIcon: "#loadUrlIcon",
        lastFileNameLabel: "#lastFileNameLabel",
        lastFileNameText: "#lastFileNameText",
        githubButton: "#githubCorner",
        helpHolder: "#helpHolder",
        headerTitle: "#headerTitle",
    };

    /**
     * @param {Object} config - Configuration object
     * @param {HTMLElement} config.mainEl - widget container element
     * @param {HTMLTemplateElement} config.helpTemplate - template for the help text
     * @param {Function} config.onUrlSubmit - Callback when URL is submitted (url) => void
     * @param {Function} config.onFileChange - Callback when file is selected (file) => void
     */
    constructor(config) {

        const requiredKeys = ["mainEl", "helpTemplate", "onUrlSubmit", "onFileChange"]
        const err = Util.validateObject(config, requiredKeys);
        if (err) {
            throw new Error(err)
        }

        this.mainEl = config.mainEl;

        for (const [name, selector] of Object.entries(Header.ELEMENT_SELECTORS)) {
            this[name] = this.mainEl.querySelector(selector);
            if (!this[name]) {
                throw new Error(`Missing html element: ${selector}`);
            }
        }
        
        this.helpTemplate = config.helpTemplate;
        this.onUrlSubmit = config.onUrlSubmit;
        this.onFileChange = config.onFileChange;

        // Captured from the markup so the defaults can be applied
        // programmatically (e.g., in App.reset()) while the HTML keeps
        // them for SEO etc.
        this.defaultHeaderTitle = this.headerTitle.textContent;

        this.urlInput.addEventListener('keydown', this._onLoadUrlKeyDown.bind(this));
        this.urlInput.addEventListener('blur', this._onLoadUrlBlur.bind(this));
        this.loadLocalButtonLabel.addEventListener('keydown', this._onLoadLocalKeyDown.bind(this));
        this.fileInput.addEventListener('change', this._onLoadFileChange.bind(this));
        this.fileInput.addEventListener('click', this._onLoadFileClick.bind(this));
        this.loadUrlIcon.addEventListener('click', this._onLoadUrlIconClick.bind(this));
    }

    doFileButtonClick() {
        this.fileInput.click();
        this.loadLocalButtonLabel.blur();
    }

    clearHelp() {
        this.helpHolder.innerHTML = "";
    }

    showHelpIfKeyboard() {
        this.clearHelp();
        if (Util.hasPersistentKeyboard()) {
            const help = this.helpTemplate.content.cloneNode(true);
            this.helpHolder.appendChild(help);
        }
    }
    
    // ========================================
    // Header Title Display
    // ========================================

    /**
     * Set the header heading to the given title, or restore the default
     * heading text when the title is missing/empty. Also mirrors the title
     * into the page's metadata title. Also used to revert the header to its
     * default state (e.g., on load failure).
     * @param {string|null} title
     */
    setHeaderTitle(title) {
        const normalizedTitle = typeof title === "string" ? title.trim() : "";
        const text = normalizedTitle || this.defaultHeaderTitle;
        this.headerTitle.textContent = text;
        // Suffix the app name unless the title already is the default text.
        document.title = (text === this.defaultHeaderTitle)
            ? text
            : `${text} (${Header.APP_NAME})`;
    }

    // ========================================
    // Private Methods
    // ========================================

    /**
     * Handle keydown event on URL input
     * @param {KeyboardEvent} e
     * @private
     */
    _onLoadUrlKeyDown(e) {
        if (e.key === 'Enter') {
            const url = Util.undecodeUrl(this.urlInput.value.trim())
            if (url) {
                this.urlInput.blur();
                this.onUrlSubmit(url);
            }
        } else if (e.key === 'Escape') {
            // Conventional "abandon this entry": blur returns focus to the
            // page baseline (global hotkeys work again); the blur handler
            // clears the typed value.
            this.urlInput.blur();
        }
    }

    /**
     * Handle keydown on the load-local button: Enter/Space activate it,
     * like a native button. preventDefault stops Space from scrolling the
     * page; the repeat check stops a held key from re-opening the dialog.
     * @param {KeyboardEvent} e
     * @private
     */
    _onLoadLocalKeyDown(e) {
        if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            if (!e.repeat) {
                this.doFileButtonClick();
            }
        }
    }

    /**
     * Handle blur event on URL input
     * @private
     */
    _onLoadUrlBlur() {
        this.urlInput.value = '';
    }

    /**
     * Handle change event on file input
     * @private
     */
    _onLoadFileChange() {
        const file = this.fileInput.files[0];
        if (file) {
            this.onFileChange(file);
        }
    }

    /**
     * Handle click event on file input
     * @private
     */
    _onLoadFileClick() {
        const onFocusBack = () => {
            window.removeEventListener('focus', onFocusBack);
            setTimeout(() => {
                this.loadLocalButtonLabel.blur();
            }, 1);
        };
        window.addEventListener('focus', onFocusBack);
    }

    /**
     * Handle click event on URL info icon
     * @private
     */
    _onLoadUrlIconClick() {
        this.showLoadUrlInfo();
    }

    /**
     * Show information dialog about URL loading and CORS
     */
    showLoadUrlInfo() {
        let s = "For easy sharing...\n\n";
        s += "In the address bar, append ?url= followed by your hosted file's URL to share your audiobook with others.\n\n";
        s += "The host must support HTTP byte-range requests. New M4B and M4A exports load EPUB illustrations separately from text and audio. Older exports and FLAC files with many images may take longer to open.\n\n";
        s += "CORS info:\n\n";
        s += `When hosting audio files to be used by the player, remember to set "Access-Control-Allow-Origin" appropriately.\n\n`;
        s += `Examples:\n`;
        s += `Access-Control-Allow-Origin: https://zeropointnine.github.io\n`;
        s += `Access-Control-Allow-Origin: http://192.168.1.2:8000\n`;
        s += `Access-Control-Allow-Origin: *`;
        alert(s);
    }

    // ========================================
    // Last File Name Display
    // ========================================

    showLastFileName(fileName) {
        this.lastFileNameText.replaceChildren();

        if (fileName) {
            let url = null;
            try {
                const parsedUrl = new URL(fileName);
                if (parsedUrl.protocol === "http:" || parsedUrl.protocol === "https:") {
                    url = parsedUrl.href;
                }
            } catch (_) {
                // Local file names are displayed as plain text.
            }

            if (url) {
                const playerUrl = new URL(window.location.href);
                playerUrl.search = "";
                playerUrl.hash = "";
                playerUrl.searchParams.set("url", url);

                const link = document.createElement("a");
                link.href = playerUrl.href;
                link.textContent = fileName;
                // Deliberately out of the tab order: the page's tab sequence
                // is the four .tabbableControl controls only.
                link.setAttribute("tabindex", "-1");
                this.lastFileNameText.appendChild(link);
            } else {
                this.lastFileNameText.textContent = fileName;
            }
            this.lastFileNameLabel.style.display = "block";
        } else {
            this.lastFileNameLabel.style.display = "none";
        }
    }

    hideLastFileName() {
        this.lastFileNameLabel.style.display = "none";
        this.lastFileNameText.style.display = "none";
    }
}
