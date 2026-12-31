import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import test, { beforeEach } from "node:test";

const values = new Map();
const logs = [];
const context = vm.createContext({
    console: { log: (message) => logs.push(message) },
    localStorage: {
        getItem: (key) => values.get(key) ?? null,
        setItem: (key, value) => values.set(key, String(value)),
        removeItem: (key) => values.delete(key),
    },
});
for (const [file, type] of [
    ["util", "Util"], ["metadata-util", "MetadataUtil"], ["storage-controller", "StorageController"],
    ["audio-player", "AudioPlayer"], ["book-text", "BookText"], ["app", "App"],
]) {
    const source = readFileSync(new URL(`../../browser_player/${file}.js`, import.meta.url), "utf8");
    vm.runInContext(`${source}\nglobalThis.${type} = ${type};`, context);
}
const { MetadataUtil, StorageController, AudioPlayer, BookText, App } = context;

function open(timings, texts = ["A", "B", "C", "D"]) {
    const textSegments = timings.map(([start, end], i) => ({
        text: texts[i], time_start: start, time_end: end,
    }));
    const identity = MetadataUtil.makePlaybackIdentity(textSegments);
    const app = Object.create(App.prototype);
    app.appMetadata = { textSegments, identity };
    app.storageController = new StorageController({ positionId: identity.positionId, bookmarkId: identity.textId });
    app.bookText = Object.create(BookText.prototype);
    app.bookText._populateText = () => {};
    app.bookText.init(textSegments);
    app.audio = { currentTime: 0, paused: true, played: { length: 0 } };
    app.isStarted = true;
    return app;
}

const partial = [[0, 1], [0, 0], [1, 2], [0, 0]];
const complete = [[0, 1], [1, 2], [2, 4], [4, 5]];

beforeEach(() => {
    values.clear();
    logs.length = 0;
});

test("a retimed export inherits the text leaf, not the old time or playable ordinal", () => {
    const old = open(partial);
    old.storePosition(1.25);
    assert.equal(old.storageController.loadResumeLeaf(), 2);

    const updated = open(complete);
    updated.restorePlaybackPosition();
    assert.equal(updated.audio.currentTime, 2);
    assert.equal(updated.bookText._instantScrollPending, true);
    assert.equal(updated.storageController.loadPosition(), null);
    assert.deepEqual(logs, ["[resume] inherited leaf 2"]);
});

test("identical timestamps on different leaves are not an exact match", () => {
    open(partial).storePosition(1.25);
    // Move both playable slots to different leaves without changing timestamps.
    const updated = open([[0, 0], [0, 1], [0, 0], [1, 2]]);
    updated.restorePlaybackPosition();
    assert.equal(updated.audio.currentTime, 0);
    assert.deepEqual(logs, ["[resume] inherited leaf 2; resumed at earlier playable leaf 1"]);
    assert.equal(updated.storageController.loadResumeLeaf(), 2);
});

test("an exact position, including zero, takes priority over the shared leaf", () => {
    for (const seconds of [1.25, 0]) {
        open(partial).storePosition(seconds);
        open(complete).storePosition(4.5);
        const reopened = open(partial);
        reopened.restorePlaybackPosition();
        assert.equal(reopened.audio.currentTime, seconds);
        assert.equal(reopened.storageController.loadResumeLeaf(), 3);
    }
    assert.deepEqual(logs, ["[resume] exact position restored", "[resume] exact position restored"]);
});

test("an export with no playable leaf at or before the marker does not seek ahead", () => {
    open(partial).storePosition(1.25);
    const laterAudioOnly = open([[0, 0], [0, 0], [0, 0], [8, 10]]);
    laterAudioOnly.restorePlaybackPosition();
    assert.equal(laterAudioOnly.audio.currentTime, 0);
    assert.equal(laterAudioOnly.bookText._instantScrollPending, false);
    assert.deepEqual(logs, ["[resume] did not inherit leaf 2 (no playable leaf at or before it)"]);
});

test("no saved position is shared across different text fingerprints", () => {
    open(partial).storePosition(1.25);
    const changed = open(partial, ["A", "B", "Changed C", "D"]);
    changed.restorePlaybackPosition();
    assert.equal(changed.audio.currentTime, 0);
    assert.deepEqual(logs, ["[resume] no position to restore"]);
});

test("an idle restored file does not overwrite the marker, but actual playback does", () => {
    open(partial).storePosition(1.25);
    const updated = open([[5, 7], [0, 0], [0, 0], [7, 9]]);
    updated.restorePlaybackPosition();
    assert.equal(updated.audio.currentTime, 5);
    updated.playerVisibility = { updateVisibility() {} };
    updated.navigationPanel = { updateCurrentSection() {} };
    updated.bookText.updateHighlight = () => {};
    updated.lastStorePositionTime = 0;
    updated.poll();
    updated.audio.paused = false;
    updated.poll(); // Playback requested but no audio has played yet.
    assert.equal(updated.storageController.loadPosition(), null);
    assert.equal(updated.storageController.loadResumeLeaf(), 2);

    updated.audio.played = { length: 1 };
    updated.audio.currentTime = 5.25;
    updated.poll();
    assert.equal(updated.storageController.loadPosition(), 5.25);
    assert.equal(updated.storageController.loadResumeLeaf(), 0);
    assert.equal(logs.length, 1);
});

test("explicit seeks save the new leaf even while paused", () => {
    const app = open(complete);
    app.seekTo(2);
    assert.equal(app.storageController.loadResumeLeaf(), 2);

    const player = Object.create(AudioPlayer.prototype);
    player.audio = app.audio;
    player.audio.duration = 5;
    player._clientXToPercent = () => 0.82;
    player.onSeek = () => app.storePosition();
    player._onProgressBarClick({ clientX: 42 });
    assert.equal(app.storageController.loadResumeLeaf(), 3);
});

test("old timestamp-only history does not seed an exact or inherited position", () => {
    const app = open(complete);
    const { identity } = app.appMetadata;
    const oldPositionId = context.Util.getObjectHash({
        kind: "browser-player-position-timeline-v1",
        textIdentity: MetadataUtil.makeTextIdentity(app.appMetadata.textSegments),
        playableStartIndex: 0, playableEndIndex: 4, duration: 5,
    });
    values.set(`abrPlayer:v3:position:${oldPositionId}`, "1.25");
    values.set(`abrPlayer:v3:position-history:${identity.textId}`, '[{"count":4,"position":1.25}]');
    app.restorePlaybackPosition();
    assert.equal(app.audio.currentTime, 0);
    assert.deepEqual(logs, ["[resume] no position to restore"]);
});
