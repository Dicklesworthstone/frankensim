// The detail of every live instrument on this site: soundboard coordinates and drum grids.
//
// "Full" is what every page plays, on every computer. "Light" is a coarser model that a visitor may
// ask for, to wait less before a score or to hold more notes under the keys. The speed of the computer
// never chooses, and nothing changes the detail while music plays (owner's plan, "one declared rung"),
// so the same page plays the same samples everywhere.

import { el } from "../util";

export type Detail = "full" | "light";
export type KitPieceId = "kick" | "snare" | "snare-off" | "tom-12" | "tom-14" | "hihat" | "hihat-closed" | "crash" | "ride";

/**
 * Soundboard coordinates of the piano: under live keys, and for a score that is computed ahead. Live keys
 * play on 48, which is closer to the studio render in octave balance than 64 (0.79 against 1.17 dB;
 * 32: 1.52, 96: 0.50) and leaves more of the computer for notes.
 */
export const KEYBOARD_BOARDS: Record<Detail, 32 | 48> = { full: 48, light: 32 };
export const SCORE_BOARDS: Record<Detail, 48 | 96> = { full: 96, light: 48 };

/**
 * Grid coarsenings of each drum piece against the offline render's grid, finest first. The first one the
 * engine can build plays; the rest are there for a load or material its physics refuses on that grid.
 *
 * How far each piece may go was measured on single strokes against the 1x grid. The kick's octave
 * balance is one plateau from 3x to 8x (13.9-14.2 dB; its 1-2 kHz beater click is gone from 3x on), so
 * it plays on 6x. The snare has two plateaus, 4-6x (7.0-8.0 dB) and 7-10x (9.0-9.4), so 6x is the
 * cheapest of the fine one; with its wires off it gains down to 4x (2.0 dB, against 4.1 at 5x). The rack
 * tom is as close at 5x as at 4x (1.3 and 2.0 dB), the floor tom needs 4x (5x moves its 63-500 Hz bands
 * 1.0 dB further). Cymbals lose their high end first: a closed hat keeps -18 dB of its energy above
 * 4 kHz at 4x and -91 dB at 6x, and the crash and ride improve at every step down to 3x (crash 14.6 dB
 * at 4x and 10.2 at 3x, ride 12.4 and 7.2). The hats skip 5x and 8x, where a closed stroke keeps a tone
 * near 250 Hz ringing for seconds; 4.5x (9.8 dB) has neither that tone nor the 558 Hz line of 5x.
 */
const LIGHT: Record<KitPieceId, readonly number[]> = {
  kick: [8], snare: [8, 7], "snare-off": [8, 7], "tom-12": [6, 7], "tom-14": [6, 7],
  hihat: [7, 6], "hihat-closed": [7, 6], crash: [6], ride: [6],
};
/**
 * For strokes played now. Chosen so that every piece on its own kept ahead of real time with the engine of
 * 2026-10-15. The engine of 2026-12-22 costs more: on one core of an Apple M5 Ultra, the snare with its wires
 * takes 10.5 times real time at 6x and 4.2 at 8x, the hi-hat 8.9 at 4.5x and 4.9 at 7x (the contact solve
 * of fs-vkplate). The page times each piece and says when one is too slow.
 */
export const KIT_GRIDS: Record<Detail, Record<KitPieceId, readonly number[]>> = {
  full: {
    kick: [6, 7, 8], snare: [6, 7, 8], "snare-off": [6, 7, 8], "tom-12": [5, 6], "tom-14": [4, 5, 6],
    hihat: [4.5, 6, 7], "hihat-closed": [4.5, 6, 7], crash: [4, 5, 6], ride: [4, 5, 6],
  },
  light: LIGHT,
};
/** For a score computed ahead: it may take longer than it plays. */
export const SCORE_GRIDS: Record<Detail, Record<KitPieceId, readonly number[]>> = {
  full: {
    kick: [6, 7, 8], snare: [6, 7, 8], "snare-off": [4, 5, 6], "tom-12": [5, 6], "tom-14": [4, 5, 6],
    hihat: [4, 4.5, 6], "hihat-closed": [4, 4.5, 6], crash: [3, 3.5, 4], ride: [3, 3.5, 4],
  },
  light: LIGHT,
};

/** A Full / Light choice for one instrument. `onChange` runs when the visitor changes it. */
export function detailChoice(label: string, onChange: (d: Detail) => void): { element: HTMLElement; readonly value: Detail; set(d: Detail): void } {
  let value: Detail = "full";
  const button = (d: Detail, text: string, title: string): HTMLElement => {
    const b = el("button", { type: "button", "aria-pressed": String(d === value), "data-detail": d, title }, text);
    b.addEventListener("click", () => { if (d !== value) { set(d); onChange(d); } });
    return b;
  };
  const buttons = [
    button("full", "Full", "The detail this page plays on every computer"),
    button("light", "Light", "A coarser model: less to compute, and a little duller"),
  ];
  const element = el("div", { class: "seg live detail-choice", role: "group", "aria-label": label }, ...buttons);
  function set(d: Detail): void {
    value = d;
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.detail === d));
  }
  return { element, get value() { return value; }, set };
}
