import { describe, expect, test } from "bun:test";
import { BOX, CAP, HAND_PTS, PART, TAG_N, blockAt, capIn, coverOf, fixError, handSeen, inFrame, segBox, segSeg, type Fixed, type Moment } from "./cameraCover";

/** An axis-aligned box. */
const box = (cx: number, cy: number, cz: number, hx: number, hy: number, hz: number) => [cx, cy, cz, 1, 0, 0, 0, 1, 0, 0, 0, 1, hx, hy, hz];
const none: Fixed = { boxes: new Float32Array(0), n: 0 };
const moment = (caps: number[][], boxes: number[][], hands: number[], at: number[]): Moment => ({
  caps: new Float32Array(caps.flat()),
  nCap: caps.length,
  boxes: new Float32Array(boxes.flat()),
  nBox: boxes.length,
  hands: new Float32Array(hands),
  at: Int8Array.from(at),
});
/** A view-projection that sees everything in front of it (w = 1) within ±1 across and up, and z in ±1. */
const open = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

describe("segSeg", () => {
  test("two crossing segments meet", () => {
    const q = segSeg(-1, 0, 0, 1, 0, 0, 0, -1, 0, 0, 1, 0);
    expect(q.d2).toBeCloseTo(0, 12);
    expect(q.s).toBeCloseTo(0.5, 12);
  });
  test("parallel segments: their gap", () => {
    const q = segSeg(0, 0, 0, 1, 0, 0, 0, 0.3, 0, 1, 0.3, 0);
    expect(q.d2).toBeCloseTo(0.09, 12);
  });
  test("past an end: the end's distance", () => {
    const q = segSeg(0, 0, 0, 1, 0, 0, 2, 1, 0, 3, 1, 0);
    expect(q.d2).toBeCloseTo(1 + 1, 12);
    expect(q.s).toBe(1);
  });
});

describe("segBox", () => {
  const b = new Float32Array(box(0, 0, 0, 1, 1, 1));
  test("through the middle: enters a quarter of the way", () => {
    expect(segBox(-2, 0, 0, 2, 0, 0, b, 0)).toBeCloseTo(0.25, 6);
  });
  test("past it: never enters", () => {
    expect(segBox(-2, 1.5, 0, 2, 1.5, 0, b, 0)).toBe(-1);
  });
  test("ending inside still enters; starting inside enters at once", () => {
    expect(segBox(-2, 0, 0, 0, 0, 0, b, 0)).toBeCloseTo(0.5, 6);
    expect(segBox(0, 0, 0, 3, 0, 0, b, 0)).toBe(0);
  });
  test("short of it: never enters", () => {
    expect(segBox(-3, 0, 0, -1.5, 0, 0, b, 0)).toBe(-1);
  });
  test("a turned box: a line past its corner as an upright box misses it", () => {
    const c = Math.SQRT1_2;
    // Turned 45° about y: its corner reaches √2 along x.
    const t = new Float32Array([0, 0, 0, c, 0, -c, 0, 1, 0, c, 0, c, 1, 1, 1]);
    expect(segBox(-3, 0, 1.3, 3, 0, 1.3, t, 0)).toBeGreaterThan(0);
    expect(segBox(-3, 0, 1.5, 3, 0, 1.5, t, 0)).toBe(-1);
  });
});

describe("capIn", () => {
  // A capsule along x from 0 to 1, radius 0.1.
  const C = [0, 0, 0, 1, 0, 0, 0.1] as const;
  const at = (o: number[], u: number[]) => capIn(o[0]!, o[1]!, o[2]!, u[0]!, u[1]!, u[2]!, ...C);
  test("square on to its round side: in at the radius", () => {
    expect(at([0.5, -2, 0], [0, 1, 0])).toBeCloseTo(1.9, 9);
  });
  test("along its axis: in at the near end's round", () => {
    expect(at([-2, 0, 0], [1, 0, 0])).toBeCloseTo(1.9, 9);
    expect(at([3, 0, 0], [-1, 0, 0])).toBeCloseTo(1.9, 9);
  });
  test("aslant: in where the round side is, not where it comes nearest", () => {
    const u = [Math.SQRT1_2, Math.SQRT1_2, 0];
    // Through (0.5, 0): in where y = -0.1, at x = 0.4, from (-0.5, -1).
    expect(at([-0.5, -1, 0], u)).toBeCloseTo(0.9 * Math.SQRT2, 9);
  });
  test("past it, or from inside", () => {
    expect(at([0.5, -2, 0.2], [0, 1, 0])).toBe(-1);
    expect(at([0.5, 0, 0], [0, 1, 0])).toBe(0);
    // Past an end: the end's round, not the side's.
    expect(at([1.05, -2, 0], [0, 1, 0])).toBeCloseTo(2 - Math.sqrt(0.01 - 0.0025), 9);
  });
});

describe("inFrame", () => {
  test("inside and out", () => {
    expect(inFrame(open, 0.5, -0.5, 0)).toBe(true);
    expect(inFrame(open, 1.5, 0, 0)).toBe(false);
    expect(inFrame(open, 0, 0, 1.5)).toBe(false);
  });
  test("behind the camera (w ≤ 0) is out", () => {
    // w = -z: in front for z < 0.
    const persp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0];
    expect(inFrame(persp, 0, 0, -2)).toBe(true);
    expect(inFrame(persp, 0, 0, 2)).toBe(false);
  });
});

describe("blockAt", () => {
  const torso = [0, 0, 0, 0, 1, 0, 0.2, 1 * TAG_N + PART.torsoL];
  test("a body in the way blocks, one aside does not", () => {
    const m = moment([torso], [], [], []);
    expect(blockAt([-2, 0.5, 0], 2, 0.5, 0, m, none, -1, -1)).toBeGreaterThan(0);
    expect(blockAt([-2, 0.5, 1], 2, 0.5, 1, m, none, -1, -1)).toBe(-1);
  });
  test("the hand's own capsule never blocks; its forearm only short of the wrist", () => {
    const hand = [1.9, 0.5, 0, 2.1, 0.5, 0, 0.04, 0 * TAG_N + PART.handL];
    const fore = [1.7, 0.5, 0, 1.97, 0.5, 0, 0.04, 0 * TAG_N + PART.foreL];
    const m = moment([hand, fore], [], [], []);
    // From the side, to the wrist: the forearm's end only touches the line's last few centimetres.
    expect(blockAt([1.98, 2.5, 0], 1.98, 0.5, 0, m, none, PART.handL, PART.foreL)).toBe(-1);
    // Straight down the forearm from behind the elbow, it hides the wrist.
    expect(blockAt([-2, 0.5, 0], 1.98, 0.5, 0, m, none, PART.handL, PART.foreL)).toBeGreaterThan(0.9);
    // Seen past the forearm from further off: it stands in the way well short of the wrist.
    expect(blockAt([1, 0.5, 0], 2.3, 0.5, 0, m, none, PART.handL, -1)).toBeGreaterThan(0);
  });
  test("the nearest of several", () => {
    const m = moment([torso], [box(-1, 0.5, 0, 0.1, 0.1, 0.1)], [], []);
    const s = blockAt([-2, 0.5, 0], 2, 0.5, 0, m, none, -1, -1, true);
    expect(s).toBeCloseTo((1 - 0.1) / 4, 6);
  });
  test("a fixed box blocks too", () => {
    const fixed: Fixed = { boxes: new Float32Array(box(0, 0.5, 0, 0.1, 0.1, 0.1)), n: 1 };
    expect(blockAt([-2, 0.5, 0], 2, 0.5, 0, moment([], [], [], []), fixed, -1, -1)).toBeGreaterThan(0);
  });
});

describe("handSeen", () => {
  // Cook 0's left hand: three points along x near 0.
  const pts = [0, 0, 0, 0.05, 0, 0, 0.1, 0, 0];
  const cam = { at: [0.05, 0, -0.9] as const, vp: open };
  test("clear: seen", () => {
    const m = moment([], [], [...pts, ...pts], [0, 0]);
    expect(handSeen(cam, m, none, 0)).toBe(true);
  });
  test("two points hidden: not seen; one hidden: still seen", () => {
    const wall = (hx: number) => box(0, 0, -0.5, hx, 0.3, 0.02);
    expect(handSeen(cam, moment([], [wall(0.07)], [...pts, ...pts], [0, 0]), none, 0)).toBe(false);
    const small = moment([], [box(0.1, 0, -0.1, 0.012, 0.02, 0.02)], [...pts, ...pts], [0, 0]);
    expect(handSeen(cam, small, none, 0)).toBe(true);
  });
  test("out of frame: not seen", () => {
    const far = pts.map((v, i) => (i % 3 === 0 ? v + 3 : v));
    expect(handSeen(cam, moment([], [], [...far, ...far], [0, 0]), none, 0)).toBe(false);
  });
  test("HAND_PTS points to a hand", () => {
    expect(pts.length).toBe(HAND_PTS * 3);
  });
});

describe("fixError", () => {
  const s = 1e-3;
  test("at right angles and equal distances: a pixel's footprint", () => {
    expect(fixError([-1, 0, 0], [0, 0, -1], [0, 0, 0], s)).toBeCloseTo(s, 9);
  });
  test("narrow: far worse, about √2 / θ times", () => {
    const th = 0.05;
    const e = fixError([-Math.sin(th / 2), 0, -Math.cos(th / 2)], [Math.sin(th / 2), 0, -Math.cos(th / 2)], [0, 0, 0], s);
    expect(e / s).toBeCloseTo(Math.SQRT2 / th, 1);
  });
  test("in line: no fix", () => {
    expect(fixError([0, 0, -1], [0, 0, -2], [0, 0, 0], s)).toBe(Infinity);
  });
  test("grows with distance", () => {
    expect(fixError([-2, 0, 0], [0, 0, -2], [0, 0, 0], s)).toBeCloseTo(2 * s, 9);
  });
});

describe("coverOf", () => {
  // Two hands; hand 0 at the range (1), hand 1 at the table (2) then idle.
  const m = (a0: number, a1: number) => moment([], [], new Array(2 * HAND_PTS * 3).fill(0), [a0, a1]);
  const ms = [m(1, 2), m(1, 2), m(1, 2), m(1, -1), m(1, 2)];
  test("shares, by station", () => {
    const A = [0b01, 0b00, 0b00, 0b00, 0b11];
    const B = [0b01, 0b10, 0b00, 0b00, 0b00];
    const c = coverOf(ms, 2, A, B, () => 0.002);
    expect(c.all).toEqual({ hand: 9, either: 4, both: 1 });
    expect(c.at[1]).toEqual({ hand: 5, either: 2, both: 1 });
    expect(c.at[2]).toEqual({ hand: 4, either: 2, both: 0 });
    expect(c.err).toBe(0.002);
    expect(c.errN).toBe(1);
  });
  test("the longest unseen stretch: hand 0 from moment 1 for three", () => {
    const c = coverOf(ms, 2, [0b11, 0, 0, 0, 0b11], null, () => 0);
    expect(c.longest).toEqual({ n: 3, hand: 0, at: 1, from: 1 });
    expect(c.all.both).toBe(0);
    expect(c.err).toBe(Infinity);
  });
  test("a hand off work breaks its stretch", () => {
    // Hand 1 unseen at 1, 2, then idle at 3, unseen at 4: two stretches, of 2 and 1 (after 0).
    const c = coverOf(ms, 2, [0b11, 0b01, 0b01, 0b01, 0b01], null, () => 0);
    expect(c.longest).toEqual({ n: 2, hand: 1, at: 2, from: 1 });
  });
  test("the middle error", () => {
    const c = coverOf([m(0, 0), m(0, 0)], 2, [0b11, 0b11], [0b11, 0b01], (i, k) => [0.003, 0.001, 0.002][i * 2 + k]!);
    expect(c.errN).toBe(3);
    expect(c.err).toBe(0.002);
  });
  test("CAP and BOX sizes", () => {
    expect(CAP).toBe(8);
    expect(BOX).toBe(15);
  });
});
