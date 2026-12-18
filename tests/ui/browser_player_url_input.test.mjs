import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const readSource = (name) => readFileSync(`${repoRoot}/browser_player/${name}`, "utf8");

// -------------------------------------------------------------------------------------------------
// AppUtil scheme helpers

const appUtilContext = vm.createContext({});
vm.runInContext(`${readSource("app-util.js")}\nglobalThis.AppUtil = AppUtil;`, appUtilContext);
const { AppUtil } = appUtilContext;

// host:port entries are unambiguous (a scheme can't start with a digit), so
// a missing http:// is completed instead of resolving as a page-relative path.
test("completeUrlScheme adds http:// to host:port entries", () => {
    assert.equal(
        AppUtil.completeUrlScheme("127.0.0.1:8000/book.m4a"),
        "http://127.0.0.1:8000/book.m4a",
    );
    assert.equal(
        AppUtil.completeUrlScheme("localhost:3000/book.m4a"),
        "http://localhost:3000/book.m4a",
    );
    assert.equal(AppUtil.completeUrlScheme("192.168.1.2:8000"), "http://192.168.1.2:8000");
    assert.equal(
        AppUtil.completeUrlScheme("  127.0.0.1:8000/book.m4a  "),
        "http://127.0.0.1:8000/book.m4a",
    );
});

// Everything else is left alone: real schemes, and scheme-less strings that
// could legitimately be paths relative to the player page's own server.
test("completeUrlScheme leaves schemed and ambiguous entries unchanged", () => {
    assert.equal(
        AppUtil.completeUrlScheme("http://127.0.0.1:8000/book.m4a"),
        "http://127.0.0.1:8000/book.m4a",
    );
    assert.equal(
        AppUtil.completeUrlScheme("https://example.com/book.m4a"),
        "https://example.com/book.m4a",
    );
    assert.equal(AppUtil.completeUrlScheme("example.com/book.m4a"), "example.com/book.m4a");
    assert.equal(AppUtil.completeUrlScheme("audio/book.m4a"), "audio/book.m4a");
});

test("hasAbsoluteScheme requires a scheme followed by the authority marker", () => {
    assert.equal(AppUtil.hasAbsoluteScheme("http://x/y"), true);
    assert.equal(AppUtil.hasAbsoluteScheme("https://x/y"), true);
    assert.equal(AppUtil.hasAbsoluteScheme("file:///tmp/x"), true);
    // Dotted-quad and localhost forms parse as schemes grammatically, but
    // only as non-special schemes no fetch can honor; treat as scheme-less.
    assert.equal(AppUtil.hasAbsoluteScheme("127.0.0.1:8000/x"), false);
    assert.equal(AppUtil.hasAbsoluteScheme("localhost:8000/x"), false);
    assert.equal(AppUtil.hasAbsoluteScheme("audio/x.m4a"), false);
});

// -------------------------------------------------------------------------------------------------
// loadAppMetadata failure messaging for scheme-less entries

const metadataContext = vm.createContext({
    console: { error() {} },
    TextDecoder,
    Uint8Array,
    URL,
    atob: globalThis.atob,
});
vm.runInContext(`${readSource("app-util.js")}\nglobalThis.AppUtil = AppUtil;`, metadataContext);
vm.runInContext(`${readSource("util.js")}\nglobalThis.Util = Util;`, metadataContext);
vm.runInContext(
    `${readSource("metadata-util.js")}\nObject.assign(globalThis, { MetadataUtil, RemoteFileLike });`,
    metadataContext,
);
const { MetadataUtil, RemoteFileLike } = metadataContext;

// A dead or wrong host surfaces as a failed Range fetch inside loadAppMetadata.
const deadHostFetch = () => { metadataContext.fetch = async () => ({ status: 404, body: null }); };

// A scheme-less entry that fails to load gets guidance about the missing
// scheme instead of the generic read-failure text.
test("scheme-less url failures name the missing scheme", async () => {
    deadHostFetch();
    const remote = new RemoteFileLike("example.com/book.m4a");
    const result = await MetadataUtil.loadAppMetadata(remote, "example.com/book.m4a");
    assert.equal(result, MetadataUtil.SCHEMELESS_URL_FAILURE_MESSAGE);
});

// Schemed entries keep the generic message: their failure has other causes
// (dead link, no Range support, CORS), which the info dialog already covers.
test("schemed url failures keep the generic read-failure message", async () => {
    deadHostFetch();
    const remote = new RemoteFileLike("http://example.com/book.m4a");
    const result = await MetadataUtil.loadAppMetadata(remote, "http://example.com/book.m4a");
    assert.equal(result, MetadataUtil.READ_FAILURE_MESSAGE);
});

// -------------------------------------------------------------------------------------------------
// App wiring: both url entry points complete the scheme before opening

const appContext = vm.createContext({ console });
vm.runInContext(`${readSource("app-util.js")}\nglobalThis.AppUtil = AppUtil;`, appContext);
vm.runInContext(`${readSource("app.js")}\nglobalThis.App = App;`, appContext);
appContext.ShowUtil = { show() {}, hide() {} };
const openedUrls = [];
const alerts = [];
appContext.alert = (message) => alerts.push(message);
appContext.MetadataUtil = {
    detectContainer: async () => "mp4",
    openUrlSource: async (url) => { openedUrls.push(url); return { fake: true }; },
    loadAppMetadata: async () => "some failure",
};

// The url input box and the ?url= param both funnel through
// loadAudioFileOrUrl, so scheme completion applies to whichever supplied it.
test("loadAudioFileOrUrl completes the scheme before opening the url", async () => {
    const app = Object.create(appContext.App.prototype);
    app.loadRequestId = 0;
    app.isStarted = false;
    app.toast = { isShowingPlayPrompt: () => false };
    app.header = { showHelpIfKeyboard() {} };
    // loadAudioFileOrUrl retracts the player via the visibility controller
    // (hide() also re-establishes the holder's inert state).
    app.playerVisibility = { hide() {} };
    app.syncAddressBar = () => {};
    await app.loadAudioFileOrUrl(null, "127.0.0.1:8000/book.m4a");
    assert.deepEqual(openedUrls, ["http://127.0.0.1:8000/book.m4a"]);
});