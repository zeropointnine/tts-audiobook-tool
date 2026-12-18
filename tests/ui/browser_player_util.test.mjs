import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const readSource = (name) => readFileSync(`${repoRoot}/browser_player/${name}`, "utf8");

const context = vm.createContext({});
vm.runInContext(`${readSource("util.js")}\nglobalThis.Util = Util;`, context);

// Minimal element stand-in: records listeners and lets tests dispatch events.
function fakeElement() {
    const el = {
        listeners: {},
        addEventListener(type, fn) { (el.listeners[type] = el.listeners[type] || []).push(fn); },
        dispatch(type, event) { for (const fn of el.listeners[type] || []) fn(event); },
    };
    return el;
}

const fakeEvent = (props = {}) => ({
    prevented: false,
    stopped: false,
    preventDefault() { this.prevented = true; },
    stopPropagation() { this.stopped = true; },
    ...props,
});

// Div-based buttons (the menu panel and the floating toggles) need explicit
// keyboard wiring: Enter/Space activate like a native button — with
// preventDefault (no page scroll on Space), a repeat guard, and propagation
// stopped so an ancestor div-button can't activate too — while pointer
// presses must never set focus (the keyboard-only focus convention).
test("wireDivButton: Enter/Space activate once and stop there; pointerdown suppresses focus", () => {
    const el = fakeElement();
    let activations = 0;
    context.Util.wireDivButton(el, () => activations += 1);

    const enter = fakeEvent({ key: "Enter" });
    el.dispatch("keydown", enter);
    assert.equal(activations, 1);
    assert.equal(enter.prevented, true);
    // A handled key stops at this control: nested inside a clickable row
    // (eg the bookmark delete button), the row must not activate as well.
    assert.equal(enter.stopped, true);

    const space = fakeEvent({ key: " " });
    el.dispatch("keydown", space);
    assert.equal(activations, 2);
    assert.equal(space.prevented, true);
    assert.equal(space.stopped, true);

    // Held key: repeats are consumed (no page scroll) but don't re-fire.
    const held = fakeEvent({ key: "Enter", repeat: true });
    el.dispatch("keydown", held);
    assert.equal(activations, 2);
    assert.equal(held.prevented, true);
    assert.equal(held.stopped, true);

    // Unrelated keys pass through untouched.
    const other = fakeEvent({ key: "a" });
    el.dispatch("keydown", other);
    assert.equal(activations, 2);
    assert.equal(other.prevented, false);
    assert.equal(other.stopped, false);

    // Pointer presses never set focus.
    const pointer = fakeEvent();
    el.dispatch("pointerdown", pointer);
    assert.equal(pointer.prevented, true);
});