import type { Note } from "./score.ts";

export const TRAVEL = .605;
export const clamp = (v: number, low = 0, high = 1) => Math.max(low, Math.min(v, high));
export const mix = (a: number, b: number, f: number) => a + f * (b - a);
export const smooth = (x: number) => clamp(x) ** 2 * (3 - 2 * clamp(x));
export const CONCERT_A = 440;
export const hz = (midi: number) => CONCERT_A * 2 ** ((midi - 69) / 12);

// Intonation marks in mm. These are the player's corrections to equal
// temperament after blowing the simulated instrument in isolation. A
// closed E3–F3 and A3–Bb3 do not lie on geometrically identical rails.
function adjust(m: number, h: number) {
  if (h === 2) return m < 46 ? -21 : 0;
  if (h === 3) return m <= 48 ? -18 : m <= 50 ? -10 : m === 53 ? 5 : -1;
  if (h === 4) return m <= 55 ? 0 : m === 56 ? 5 : m === 58 ? 8 : 4;
  if (h === 5) return m <= 57 ? 1 : m <= 60 ? 8 : m === 61 ? 14 : 19;
  if (h === 6) return m <= 62 ? 20 : [15, 25, 32][m - 63] ?? 30;
  if (h === 7) return m <= 63 ? 12 : m <= 64 ? 20 : m === 65 ? 31 : 22;
  return m >= 69 ? 8 : 21;
}

export type Position = {
  midi: number; partial: number; metres: number; number: number;
  /** Outside stop of a short turn before a long inward register change. */
  turn?: boolean;
};
export function positions(midi: number): Position[] {
  const found: Position[] = [];
  // A closed B-flat column has an effective length of about 2.96 m.
  // Draw out both legs. Only the lips select the register on that tube.
  for (let h = 2; h <= 10; h++) {
    const ratio = h * hz(34) / hz(midi);
    if (ratio < .98 || ratio > 1.422) continue;
    const x = 1.48 * (ratio - 1) + adjust(midi, h) * .001;
    if (x < -.024 || x > TRAVEL + .026) continue;
    found.push({ midi, partial: h, metres: clamp(x, 0, TRAVEL), number: 1 + Math.round(12 * Math.log2(ratio)) });
  }
  return found;
}

// The minimum-jerk curve has peak speed 1.875 d/T and peak acceleration
// 10/sqrt(3) d/T². Reserve time for both, even on a short reach.
export function moveTime(d: number, acceleration = 59) {
  return Math.max(.041, Math.sqrt(5.774 * d / acceleration), 1.875 * d / 3.75);
}

function transition(a: Note, b: Note, left: Position, right: Position) {
  const d = Math.abs(left.metres - right.metres);
  const register = Math.abs(left.partial - right.partial);
  const pause = b.start - a.end;
  if (pause > .27) return .06 * d;
  // For route planning use the shortest feasible transfer with
  // acceleration and braking. The arm rounds those corners below.
  const time = d < 3.75 ** 2 / 59 ? 2 * Math.sqrt(d / 59) : d / 3.75 + 3.75 / 59;
  const budget = pause + .5 * Math.min(.23, a.end - a.start) + .4 * Math.min(.16, b.end - b.start);
  const strain = Math.max(0, time - budget) / .018;
  const slur = b.touch === "~";
  // A change of harmonic lets a player slur. In the same register,
  // bringing the slide across a wide interval would smear the turn.
  const smear = slur && register === 0 ? d * 6 : 0;
  const reach = (slur ? 1.8 : 1) * d / (.05 + Math.min(.24, budget));
  return strain * strain + reach + smear + .1 * register + (a.midi === b.midi && register ? 2 : 0);
}

// Global choice matters: taking the longer way to the first note can
// put the whole of a shake on the same inch of the slide.
export function route(notes: readonly Note[]) {
  // A written alternate fixes one stop. Still plan the approach and exit
  // with it in the line, including notes either side of a bar boundary.
  const options = notes.map(n => positions(n.midi).filter(p => n.partial === undefined || p.partial === n.partial));
  const from: number[][] = [];
  let cost: number[] = [];
  for (let i = 0; i < notes.length; i++) {
    const row = options[i]!;
    if (!row.length) {
      const n = notes[i]!;
      throw Error("Outside the straight tenor at " + n.start + " s: " + n.pitch + (n.partial ? "@" + n.partial : ""));
    }
    const back: number[] = [];
    const next = row.map((p, k) => {
      let best = i ? Infinity : 0, first = 0;
      for (let j = 0; j < cost.length; j++) {
        const c = cost[j]! + transition(notes[i - 1]!, notes[i]!, options[i - 1]![j]!, p);
        if (c < best) { best = c; first = j; }
      }
      back.push(first);
      // Avoid playing against the far stop with no room to correct a
      // sharp pitch when a nearer register makes the run as easy.
      const far = .20 * smooth((p.metres - (TRAVEL - .04)) / .03);
      return best + .14 * k + .23 * (p.metres / TRAVEL) ** 2 + far + .18 * Math.max(0, p.partial - 8);
    });
    from.push(back);
    cost = next;
  }
  const chosen = new Array<Position>(notes.length);
  let best = cost.indexOf(Math.min(...cost));
  for (let i = notes.length - 1; i >= 0; i--) {
    chosen[i] = options[i]![best]!;
    best = from[i]![best]!;
  }
  // A shake between harmonics of one slide position is a lip trill.
  // Set the tube between the intonation marks and let the wrist
  // shade the notes, instead of chasing each mark with the whole arm.
  for (let start = 0; start + 2 < notes.length;) {
    let end = start;
    while (notes[end + 1]?.touch === "~" && chosen[end + 1]!.number === chosen[start]!.number &&
      notes[end + 1]!.start - notes[end]!.end <= .02 && (end === start ||
      notes[end]!.end - notes[end]!.start < .18)) end++;
    if (end >= start + 2 && chosen[start]!.partial !== chosen[start + 1]!.partial) {
      const centre = (chosen[start]!.metres + chosen[start + 1]!.metres) / 2;
      for (let k = start; k <= end; k++) {
        const p = chosen[k]!;
        p.metres = mix(centre, p.metres, .3);
      }
    }
    start = end + 1;
  }
  // On a quick reversal, the turn starts affecting pitch before the
  // stream has stopped. Reach a little beyond the stationary mark and
  // make the return decisively, under the blade. Leave room at the stop.
  for (let i = 1; i < chosen.length - 1; i++) {
    const prev = chosen[i - 1]!, tip = chosen[i]!, next = chosen[i + 1]!;
    const n = notes[i]!;
    if (n.end - n.start <= .17 && n.start - notes[i - 1]!.end < .02 &&
        notes[i + 1]!.start - n.end < .02 && notes[i + 1]!.touch !== "~" &&
        tip.partial > next.partial && tip.metres > prev.metres && tip.metres - next.metres > .21) {
      tip.turn = true;
      tip.metres = Math.min(TRAVEL, tip.metres + .016);
    }
  }
  return chosen;
}

export type Stroke = { start: number; duration: number; from: number; delta: number };

export function strokes(notes: Note[], chosen: Position[]) {
  const path: Stroke[] = [];
  let last = 0;
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i]!, goal = chosen[i]!.metres, delta = goal - last;
    if (i && !delta) continue;
    const prev = notes[i - 1];
    const pause = n.start - (prev?.end ?? 0);
    const room = prev ? Math.min(prev.end - prev.start, n.end - n.start) : 0;
    const into = chosen[i]!.turn, back = chosen[i - 1]?.turn;
    const duration = moveTime(Math.abs(delta), into || back ? 79 : 59) * (1 + .23 * smooth((room - .2) / .32))
      + Math.min(.24, .5 * pause);
    // On a quick turn let the hand leave the old stop a little later.
    // Otherwise the first half of the return can take the bottom note
    // almost a semitone sharp before the tongue has caught the stream.
    const carry = prev && pause < .02 ? smooth((.235 - (prev.end - prev.start)) / .08) : 0;
    const returnStroke = prev?.touch === "~" && prev.end - prev.start <= .075 &&
      chosen[i - 1]!.partial < chosen[i]!.partial;
    // Low notes need several more milliseconds for the jet to feed a
    // full cycle. Get the wrist across ahead of the release of the blade.
    const ready = n.touch === "~" ? returnStroke ? .012 : .022
      : .043 - (.021 - .01 * smooth((60 - n.midi) / 3)) * carry;
    const hold = back ? .012 : into ? .004 : 0;
    let start = n.start - ready + hold - duration * .53 - Math.min(.18, pause * .39);
    const before = path.at(-1);
    if (before && before.start + before.duration > start) {
      // Borrow time on both sides of a fast turn. Shortening only
      // the first stroke would require a very large braking force.
      const prior = path.at(-2);
      const spare = before.start - (prior ? prior.start + prior.duration : 0);
      const overlap = before.start + before.duration - start;
      before.start -= Math.min(spare, .5 * overlap, .024);
      start = before.start + before.duration;
    }
    path.push({ start, duration, from: last, delta });
    last = goal;
  }
  return path;
}

// Targets for the force-limited arm, not a prescription of the motion.
export function hand(s: Stroke, t: number) {
  const u = clamp((t - s.start) / s.duration), v = 1 - u;
  return [
    s.from + s.delta * u ** 3 * (10 + u * (6 * u - 15)),
    s.delta * 30 * u * u * v * v / s.duration,
    s.delta * 60 * u * v * (1 - 2 * u) / s.duration ** 2,
  ];
}
