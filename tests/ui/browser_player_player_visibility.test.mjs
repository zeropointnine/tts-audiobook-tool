import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import test from "node:test";

const repoRoot = fileURLToPath(new URL("../../", import.meta.url));
const readSource = (name) => readFileSync(`${repoRoot}/browser_player/${name}`, "utf8");

// Minimal element stand-in: ShowUtil touches style/classList/reflow, the
// controller adds focus listeners, and tests drive contains()/dispatch().
function fakeElement() {
    return {
        style: {},
        children: [],
        listeners: {},
        classList: {
            classes: new Set(),
            add(c) { this.classes.add(c); },
            remove(c) { this.classes.delete(c); },
            contains(c) { return this.classes.has(c); },
        },
        addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
        removeEventListener() {},
        contains(target) { return this === target || this.children.includes(target); },
        dispatch(type) { for (const fn of this.listeners[type] || []) fn({}); },
        offsetHeight: 0,
    };
}

const context = vm.createContext({
    console,
    // matchMedia defaults below; setup() re-points it per device type.
    window: { matchMedia: () => ({ matches: true }), addEventListener: () => {} },
    document: { elementsFromPoint: () => [], activeElement: null },
});
for (const [file, name] of [
    ["util.js", "Util"],
    ["show-util.js", "ShowUtil"],
    ["player-visibility-controller.js", "PlayerVisibilityController"],
]) {
    vm.runInContext(`${readSource(file)}\nglobalThis.${name} = ${name};`, context);
}

// Desktop controller by default; touch: true flips matchMedia so
// Util.isTouchDevice() reports a touch device.
function setup({ touch = false } = {}) {
    context.window.matchMedia = () => ({ matches: !touch });
    const overlay = fakeElement();
    const holder = fakeElement();
    const buttonA = fakeElement();
    const buttonB = fakeElement();
    holder.children.push(buttonA, buttonB);
    context.document.activeElement = null;
    context.document.elementsFromPoint = () => [];
    const controller = new context.PlayerVisibilityController({
        playerOverlay: overlay,
        playerHolder: holder,
        player: { isPinned: () => false },
    });
    return { controller, overlay, holder, buttonA, buttonB };
}

const isShowing = (holder) => holder.classList.contains("showing");

// The auto-hidden player slides off-screen instead of becoming display:none,
// so its buttons stay tabbable while hidden: focusing one reveals the
// player, and focus leaving it (with no hover) retracts it again.
test("focusin reveals the player; focusout retracts it", () => {
    const { holder, buttonA } = setup();
    context.document.activeElement = buttonA; // Tab landed on an off-screen button
    holder.dispatch("focusin");
    assert.equal(isShowing(holder), true);

    context.document.activeElement = null; // focus left the player
    holder.dispatch("focusout");
    assert.equal(isShowing(holder), false);
});

// hide() is the single retract path (poll mouse-leave, unpin, load-time
// retract): focus inside the player keeps it visible, so a focused control
// is never stranded off-screen.
test("hide() keeps the player visible while a control inside is focused", () => {
    const { controller, holder, buttonA } = setup();
    context.document.activeElement = buttonA;
    controller.show();
    controller.hide();
    assert.equal(isShowing(holder), true);
});

test("hide() retracts when focus is outside the holder", () => {
    const { controller, holder } = setup();
    context.document.activeElement = null;
    controller.show();
    controller.hide();
    assert.equal(isShowing(holder), false);
});

// focusout must tell a real exit from focus moving between the player's own
// controls, and hover keeps the player visible regardless.
test("focusout within the player does not retract", () => {
    const { controller, holder, buttonB } = setup();
    controller.show();
    context.document.activeElement = buttonB; // button-to-button move
    holder.dispatch("focusout");
    assert.equal(isShowing(holder), true);
});

test("focusout with the mouse over the player does not retract", () => {
    const { controller, overlay, holder } = setup();
    controller.show();
    context.document.activeElement = null;
    context.document.elementsFromPoint = () => [overlay];
    holder.dispatch("focusout");
    assert.equal(isShowing(holder), true);
});

// Touch players never auto-hide — focus leaving one keeps it visible.
test("touch devices do not auto-hide on focusout", () => {
    const { controller, holder } = setup({ touch: true });
    controller.show();
    context.document.activeElement = null;
    holder.dispatch("focusout");
    assert.equal(isShowing(holder), true);
});