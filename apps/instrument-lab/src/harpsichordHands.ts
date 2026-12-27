import type { ContactGrip } from "./anatomy/manual.js";
import type { Take, Probes } from "./harpsichord";

export type HandMode = "hands" | "tendons" | "bare";
type Live = {
  contact: Float32Array; grips: Map<number, ContactGrip>; palms: number[][];
  travel: Playing["travel"]; time: number;
};
type Gesture = Take["events"][number];
type Aim = { at: number; tip: number[]; palm: number[] };
type Finger = { land: number[]; data: number[] };
export type Playing = {
  mode: HandMode;
  angles: Float32Array;
  palms: number[][];
  fingers: (Finger | undefined)[];
  travel: { before?: Aim; after?: Aim }[];
  time: number;
};

// Match k208_touch.strips. An integer time is stored relative to flexion
// (+) or extension (-). Zero denotes padding, never a measured rest.
const units = [320000, 16000, 2e6, 2e5, 2e5, 2e5, 8e6, 5000, 1000, 1000, 5e5];
// Palm recoil, mm upwards, and summed reaction in N. The four channels
// share the epoch of the first audio sample. They cover rests too.
export function supportAt(p: Probes, side: number, time: number) {
  const a = p.backing;
  if (!a) return;
  const tick = Math.max(0, Math.min(a.length / 4 - 1, time * 1000));
  const i = Math.floor(tick), weight = tick - i;
  const read = (j: number) => (a[j]! + (weight ? weight * (a[j + 4]! - a[j]!) : 0)) / 1000;
  return [-read(4 * i + 2 * side), read(4 * i + 2 * side + 1)] as const;
}

export function contactAt(t: Take, p: Probes, i: number, time: number) {
  const event = t.events[i]!, on = Math.round(t.rate * event.on);
  const age = time * t.rate - on, held = Math.round(t.rate * event.off) - on;
  if (!t.gripRows || age < 0 || age > held + 3072) return;
  const page = Math.floor(i / 32);
  if (p.pages.get("finger/" + page % 3) !== "finger-" + page) return;
  const base = (i % 96) * t.gripRows * 12;
  const tick = (row: number) => {
    const code = p.finger[base + row * 12]!;
    return code === 0 ? Infinity : code > 0 ? (code - 1) * 48 : held + (-code - 1) * 48;
  };
  let lo = 0, hi = t.gripRows;
  while (hi - lo > 1) {
    const mid = (lo + hi) >>> 1;
    if (tick(mid) > age) hi = mid;
    else lo = mid;
  }
  const weight = hi < t.gripRows ? (age - tick(lo)) / (tick(hi) - tick(lo)) : 0;
  return units.map((scale, j) => {
    const at = base + lo * 12 + j + 1, a = p.finger[at]!;
    return (weight ? a + weight * (p.finger[at + 12]! - a) : a) / scale;
  });
}

// The search stores each wrist transfer once per rolled chord. Keep
// an index into the score so a seek gives the same pose as playback.
function group(t: Take) {
  const hands = [0, 1].map(() => [] as Gesture[]);
  const fingers = Array.from({ length: 10 }, () => [] as number[]);
  t.events.forEach((e, i) => {
    const hand = e.hand ? 0 : 1, line = hands[hand]!;
    if (line.at(-1)?.arrival !== e.arrival) line.push(e);
    fingers[e.finger! + 5 * hand]!.push(i);
  });
  return { hands, fingers };
}
const lines = new WeakMap<Take, ReturnType<typeof group>>();
function plan(t: Take) {
  if (!lines.has(t)) lines.set(t, group(t));
  return lines.get(t)!;
}
function wrist(line: Gesture[], s: number) {
  const next = line.findIndex(e => e.arrival! > s);
  if (next <= 0) return line.at(next)!.palm!;
  const a = line[next - 1]!, b = line[next]!;
  if (s <= b.depart!) return a.palm!;
  const f = (s - b.depart!) / (b.arrival! - b.depart!);
  return a.palm!.map((x, j) => x + f*f*(3-2*f) * (b.palm![j]! - x));
}

export function scoreHands(t: Take, p: Probes, time: number, mode: HandMode): Playing | undefined {
  if (!p.pivot || !t.levers) return;
  const sample = Math.min(p.pivot.length / 56 - 1, Math.floor((t.rate*time + 1e-6)/800) - 1);
  const zero = t.pivotZero ?? 0;
  const angles = Float32Array.from({ length: 56 }, (_, k) =>
    ((p.pivot![sample*56+k] ?? zero) - zero) / 2550);
  const frame: Playing = { time, angles, mode, palms: [], fingers: [], travel: [] };
  if (mode === "bare") return frame;
  const { hands, fingers } = plan(t);
  frame.palms = hands.map((line, side) => {
    const centre = wrist(line, time);
    const load = supportAt(p, side, time);
    return load ? [centre[0]!, centre[1]!, centre[2]! + load[0]] : centre;
  });
  for (const [id, notes] of fingers.entries()) {
    const i = notes.findIndex(at => t.events[at]!.on > time);
    const prior = notes.at(i < 0 ? -1 : i - 1);
    const before = i === 0 || prior === undefined ? undefined : t.events[prior]!;
    const after = i < 0 ? undefined : t.events[notes[i]!]!;
    const released = before ? before.off + before.lift! : -Infinity;
    frame.travel[id] = {
      before: before && { at: released, palm: wrist(hands[id < 5 ? 0 : 1]!, released), tip: before.land! },
      after: after && { at: after.on, palm: after.palm!, tip: after.land! },
    };
    if (!before) continue;
    // A finger can already be on another key while the first returns.
    for (let j = (i < 0 ? notes.length : i) - 1; j >= 0; j--) {
      const index = notes[j]!, e = t.events[index]!;
      if (time > e.off + .065) break;
      const data = contactAt(t, p, index, time);
      if (!data) continue;
      angles[e.key - t.card.first_key] = data[0]!;
      if (index === prior && time < released) frame.fingers[id] = { data, land: e.land! };
    }
  }
  return frame;
}

export function liveHands(live: Live | undefined, mode: HandMode): Playing | undefined {
  if (!live) return;
  const { contact, grips, palms } = live;
  const moved = contact.length === 56 * 12 + 4 ? palms.map((palm, i) =>
    [palm[0]!, palm[1]!, palm[2]! - 1000 * contact[56 * 12 + 2 * i]!]) : palms;
  const state: Playing = {
    mode, angles: new Float32Array(56), palms: moved, fingers: [], travel: live.travel, time: live.time,
  };
  for (let k = 0; k < 56; k++) {
    const start = k * 12, id = contact[start + 11]! - 1;
    state.angles[k] = contact[start]!;
    const grip = grips.get(k + 36);
    if (!grip || id < 0 || grip.id !== id) continue;
    if (grip.isolated && contact[start + 7]! > 0) state.mode = "bare";
    if (!grip.isolated && contact[start + 2]! > 0) {
      state.fingers[id] = { data: Array.from(contact.subarray(start, start + 11)), land: grip.land };
    }
  }
  return state;
}
