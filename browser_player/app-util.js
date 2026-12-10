class AppUtil {

    /**
     * True when the string carries an absolute URL scheme with the "://"
     * authority marker, e.g. "http://host/path". A scheme can't start with
     * a digit, so dotted-quad hosts like "127.0.0.1:8000/x" count as
     * scheme-less; browsers resolve those as paths relative to the page.
     * @param {string} url
     * @returns {boolean}
     */
    static hasAbsoluteScheme(url) {
        return /^[a-z][a-z0-9+.-]*:\/\//i.test(url);
    }

    /**
     * Completes the missing http:// scheme for entries that unambiguously
     * look like a network host with a port, e.g. "127.0.0.1:8000/book.m4a".
     * Without the scheme a browser misreads the string: a dotted-quad host
     * resolves as a path relative to the player page, and a named host like
     * "localhost:3000/..." parses as a bogus "localhost:" scheme. Neither
     * names the intended file.
     *
     * The port is required on purpose: a scheme-less host without one
     * (e.g. "example.com/book.m4a") is indistinguishable from a relative
     * directory path, which can legitimately resolve against the page's
     * own server, so those entries are left untouched.
     * @param {string} url
     * @returns {string} the url with a completed scheme, or the trimmed input unchanged
     */
    static completeUrlScheme(url) {
        const trimmed = url.trim();
        return /^[\w.-]+:\d+(\/|\?|$)/.test(trimmed) ? `http://${trimmed}` : trimmed;
    }

    /**
     * Hardcoded "internal redirect" for when url looks like one of the project's "official"
     * demo sound file urls, which have been moved to a new domain
     */
    static
    transformAudioUrl(url) {

        const previous = "zeropointnine.github.io/tts-audiobook-tool/"
        if (!url.includes(previous)) {
            return url
        }

        const newBaseUrl = "https://zeropointnine.github.io/tts-audiobook-tool-sample-output/"

        const o = {
            "waves-chatterbox": "waves-chatterbox.abr.m4a",
            "waves-glm": "waves-glm.abr.m4a",
            "waves-higgs.abr": "waves-higgs.abr.m4a",
            "waves-higgs-different-voice": "waves-higgs-different-voice.abr.m4a",
            "waves-indextts2": "waves-indextts2.abr.m4a",
            "waves-indextts2-plus-emo": "waves-indextts2-plus-emo.abr.m4a",
            "waves-mira": "waves-mira.abr.m4a",
            "waves-s1-mini": "waves-s1-mini.abr.m4a",
            "waves-vibevoice-1.5b": "waves-vibevoice-1.5b.abr.m4a",
            "waves-vibevoice-1.5b-lora-klett": "waves-vibevoice-1.5b-lora-klett.abr.m4a",
            
            "waves-vibevoice-1.5b-lora-hsrjl": "waves-vibevoice-1.5b-lora-hsrjl.abr.m4a"
        };

        for (const [substring, newFilename] of Object.entries(o)) {
            if (url.includes(substring)) {
                const newUrl = `${newBaseUrl}/${newFilename}`;
                console.log('internal redirect')
                console.log("old:", url)
                console.log("new:", newUrl);
                return newUrl;
            }
        }

        return url
    }
}
