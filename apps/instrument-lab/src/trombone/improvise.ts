// A visitor can't anticipate the next note the way a player reading a
// score can. Start the reach at the key press, and keep the tongue up
// while the arm crosses a large interval. All times here are intentions.
// The actual gesture, speaking time, pressure and pitch come from the body
// and the air column in fs-valve-column-live.
import { clamp, mix, positions, smooth, TRAVEL, type Position } from "./positions.ts";
import { blend, setFor, support, type Set } from "./player.ts";
import { ORDER } from "./solver.ts";
import type { Expression } from "../live/monophonicMidi.ts";

export const LOW = 40, HIGH = 72;
export const pitches = Array.from({ length: HIGH - LOW + 1 }, (_, i) => i + LOW);
export const nameOf = (m: number) => ["C", "D♭", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"][m % 12]! + (Math.floor(m / 12) - 1);
export const regular: Expression = {
  velocity: .63, pressure: 0, expression: 1, bend: 0, timbre: 0, soft: 0, modulation: 0,
};

export type Touch = {
  air: number; tension: number; width: number; sway: number;
  slide?: number; fixed: boolean; slur: boolean;
};
export const natural: Touch = { air: 1, tension: 1, width: 1, sway: 0, fixed: false, slur: false };
export type Key = { note: number; partial?: number; touch: Expression };
export type Command = { press: Key; joined: boolean } | { lift: number } | { change: Expression } | { controls: Touch } | { quiet: true };

// The player's intention. Allow time to brake, including on a reversal
// part way through a reach. First choose the direction from the point
// where the hand could come to rest. Then solve for the speed that
// lets it arrive with zero velocity (accelerate, coast, brake).
const ACC = 34, SPEED = 3.6, ROUND = .022;
function reach(start: number, from: number, speed: number, to: number) {
  const delta = to - from;
  const sign = delta < speed * Math.abs(speed) / (2 * ACC) ? -1 : 1;
  const peak = Math.min(SPEED, Math.sqrt(Math.max(0, sign * delta * ACC + .5 * speed ** 2)));
  const push = Math.max(0, (peak - sign * speed) / ACC);
  const coast = peak < SPEED ? 0 : Math.max(0, (sign * delta - (peak ** 2 - .5 * speed ** 2) / ACC) / peak);
  const brake = push + coast;
  return { start, from, speed, to, a: sign * ACC, push, brake, duration: brake + peak / ACC };
}
type Curve = ReturnType<typeof reach>;

// Position, speed and the area under the position curve from the
// start of this reach. The closed form also applies on the return.
function at(p: Curve, time: number) {
  const { from, speed, a, duration, push, brake } = p;
  const t = time - p.start, u = Math.min(t, duration);
  const v = Math.max(0, u - push), w = Math.max(0, u - brake);
  const area = u * (from + u * speed / 2) + a * (u ** 3 - v ** 3 - w ** 3) / 6;
  if (t >= duration) return [p.to, 0, area + (t - duration) * p.to] as const;
  return [from + u * speed + .5 * a * (u * u - v * v - w * w), speed + a * (u - v - w), area] as const;
}

// Alternate positions buy a shorter reach. Keep the familiar short
// position where the two would cost much the same.
function place(key: Key, from: number): Position {
  if (!Number.isInteger(key.note) || key.note < LOW || key.note > HIGH) throw Error("Outside the keyboard");
  const stops = positions(key.note);
  const exact = stops.find(p => p.partial === key.partial);
  if (exact) return exact;
  const cost = (p: Position) => Math.abs(p.metres - from) + .24 * p.metres + .028 * p.partial;
  return stops.reduce((a, b) => cost(a) <= cost(b) ? a : b);
}

function posture(m: number): Set {
  const a = setFor(m);
  a.pa *= support(m);
  return a;
}
const standard = (p: Position) => clamp(p.metres + (p.midi === 72 ? .031 : p.midi > 68 ? .008
  : p.midi === 40 ? -.013 : p.partial === 3 && p.midi < 52 ? .013 : 0), 0, TRAVEL);

function strength(note: number, e: Expression) {
  const min = note <= 46 || note >= 71 ? .78 : .63;
  const key = mix(min, 1.275, clamp(e.velocity));
  const breath = e.breath ?? 1;
  return clamp(key * (1 + .24 * e.pressure) * (1 - .23 * e.soft) * e.expression * breath, 0, 1.36);
}

export class Improviser {
  load: number;
  row = new Float64Array(ORDER);
  touch: Touch = natural;
  slot = place({ note: 62, partial: 5, touch: regular }, 0);
  key = regular;
  path = reach(-1, standard(this.slot), 0, standard(this.slot));
  private previous: Curve[] = [];
  private was = posture(this.slot.midi);
  private next = this.was;
  private onset = -5;
  private release = -4;
  private taper = .054;
  private lead = 0;
  private articulated = true;
  private connecting = false;
  private descend = false;
  private refill = false;
  private locked = 1;
  private home = this.slot;
  private bentAt = -1;
  private changeDown = -1;

  constructor(load: number) { this.load = load; }
  get held() { return this.release === Infinity; }
  // Finish one short vowel before starting a second consonant. Holding
  // a different key is a slur and never waits for a repeated attack.
  earliest(e: Command) {
    return "press" in e && e.press.note === this.home.midi ? this.onset + this.lead + .061 : 0;
  }
  idle(t: number) { return t > this.release + 1.6 && t > this.path.start + this.path.duration + .6; }

  // Round changes of acceleration by averaging the last 22 ms of
  // intention. Keep the part of the old reach still inside the window,
  // even if a controller sends a fresh target every millisecond.
  private wrist(t: number) {
    const p = this.path;
    if (t >= p.start + p.duration + ROUND) return [p.to, 0, 0] as const;
    const [x, v, area] = at(p, t);
    let segment = p, integral = area;
    for (let k = this.previous.length - 1; segment.start > t - ROUND && k >= 0; k--) {
      const prior = this.previous[k]!;
      integral += at(prior, segment.start)[2];
      segment = prior;
    }
    const [before, speed, first] = at(segment, t - ROUND);
    return [(integral - first) / ROUND, (x - before) / ROUND, (v - speed) / ROUND] as const;
  }

  private follow(x: number) {
    if (this.touch.fixed) return this.locked;
    if (this.touch.slide == null && !this.key.bend) return 1;
    return (1.48 + standard(this.slot)) / (1.48 + clamp(x, 0, TRAVEL));
  }

  private reach(t: number) {
    const { home, key, touch } = this, [from, speed] = at(this.path, t);
    const target = clamp(home.midi + key.bend, LOW, HIGH);
    const aim = (p: Position) => (1.48 + (touch.slide ?? standard(p))) * 2 ** ((p.midi - target) / 12) - 1.48;
    // A bend can run out of rail, particularly after the player chose
    // a long alternate position for a quick approach. Change partial
    // when needed. A wide MPE sweep also changes the lip posture.
    let stop = this.slot;
    if (touch.slide == null && (aim(stop) < 0 || aim(stop) > TRAVEL || Math.abs(stop.midi - target) > 2.5)) {
      const candidates = positions(home.midi).filter(p => aim(p) >= 0 && aim(p) <= TRAVEL);
      const options = candidates.length && Math.abs(home.midi - target) <= 2.5
        ? candidates : positions(Math.round(target));
      const cost = (p: Position) => Math.abs(aim(p) - from) + Math.abs(aim(p) - clamp(aim(p), 0, TRAVEL)) * 10;
      stop = options.reduce((a, b) => cost(a) <= cost(b) ? a : b);
    }
    if (!key.bend && stop.midi !== home.midi) stop = home;
    if (stop.midi !== this.slot.midi) {
      this.was = this.settings(t);
      this.next = posture(stop.midi);
      this.bentAt = t;
    }
    if (stop.partial < this.slot.partial) this.changeDown = t;
    this.slot = stop;
    const x = clamp(aim(stop), 0, TRAVEL);
    if (Math.abs(x - this.path.to) > 1e-7) {
      if (t > this.path.start) this.previous.push(this.path);
      while (this.previous.length > 1 && this.previous[1]!.start <= t - ROUND) this.previous.shift();
      this.path = reach(t, from, speed, x);
    }
    return Math.max(0, this.path.start + this.path.duration + ROUND / 2 - t);
  }

  private prepare(t: number, connected: boolean, joined: boolean) {
    this.onset = t;
    this.release = Infinity;
    this.articulated = !joined;
    this.connecting = connected;
    const reach = this.reach(t);
    // Let the last part of the reach sound. On a glissando the tongue
    // stays clear and the lip follows the hand.
    this.lead = joined ? 0 : Math.max(connected ? .038 : .017, .78 * reach - .017);
  }

  tell(t: number, cmd: Command) {
    if ("quiet" in cmd) {
      this.release = Math.min(this.release, t);
      this.taper = .027;
      this.refill = false;
      this.onset = Math.min(this.onset, t - 1);
    } else if ("controls" in cmd) {
      if (cmd.controls.fixed && !this.touch.fixed) this.locked = this.follow(this.wrist(t)[0]);
      this.touch = cmd.controls;
      this.reach(t);
    } else if ("change" in cmd) {
      this.key = cmd.change;
      this.reach(t);
    } else if ("lift" in cmd) {
      if (!this.held) return;
      this.release = Math.max(t, this.onset + this.lead + .031);
      this.taper = .087 - .05 * clamp(cmd.lift);
    } else {
      const before = this.slot;
      const live = t < this.release + .043;
      this.was = this.settings(t);
      this.home = this.slot = place(cmd.press, at(this.path, t)[0]);
      this.locked = 1;
      this.changeDown = -1;
      this.next = posture(this.slot.midi);
      this.key = cmd.press.touch;
      this.descend = before.partial > this.slot.partial;
      this.prepare(t, live, live && before.midi !== this.slot.midi &&
        (cmd.joined || this.touch.slur || !!this.key.legato));
    }
  }

  // Use the observed lung volumes to decide when to draw breath. Holding
  // a key through the breath starts a fresh attack on the same note.
  observe(t: number, full: number) {
    if (!this.held) this.refill = false;
    else if (!this.refill && full < .135) {
      this.refill = true;
    } else if (this.refill && full > .89) {
      this.refill = false;
      this.prepare(t, false, false);
    }
  }

  private settings(t: number) {
    const start = Math.max(this.bentAt, this.onset + Math.max(0, this.lead - .031));
    const u = smooth((t - start) / (this.articulated ? .029 : .024));
    return u === 1 ? this.next : blend(this.was, this.next, u);
  }

  // Values at the *end* of this row. The engine interpolates orders in
  // between, integrating the tongue, grip and lungs on its own clock.
  write(t: number, count: number) {
    const c = this.touch, k = this.key, pos = this.slot;
    const [x, v, a] = this.wrist(t);
    const age = t - this.onset, start = age - this.lead, after = t - this.release;
    const set = this.settings(t), m = pos.midi;
    const onset = this.articulated ? smooth(start / .013) : 1;
    const close = this.connecting ? smooth(age / .010) : 1;
    const finish = smooth(after / this.taper);
    const tongue = Math.max(close * (1 - onset), smooth((after - this.taper) / .022));
    const sway = Math.sin(2 * Math.PI * 4.85 * age) * smooth(age / .12) * clamp(c.sway + k.modulation);
    // A free slide normally carries the lip's preferred pitch along.
    // With 'Same lips' the air is free to win or lose that resonance.
    const ratio = this.follow(x);
    const stiff = set.spring * (c.tension * ratio) ** 2 * (1 + .068 * sway);
    const aperture = set.gap * clamp(c.width * (1 + .3 * k.timbre), .45, 1.65);
    const power = strength(m, k);
    const depth = clamp(c.air * power, 0, 1.38);
    const support = this.connecting && this.articulated ? 1 - .72 * smooth(age / .011) * (1 - smooth((start + .022) / .024))
      : this.connecting ? 1 - (this.descend ? .49 : .16) * smooth(age / .011) * (1 - smooth((age - .011) / .028))
        : smooth((start + .017) / .016);
    const kick = this.articulated ? 1 + .12 * smooth((start + .016) / .016) * (1 - smooth((start - .009) / .044)) : 1;
    const shake = 1 - .29 * (k.tremolo ?? 0) * (1 - Math.cos(2 * Math.PI * 6.2 * age));
    // Yield the air when a wheel gesture runs off the long end of a
    // position. Otherwise the preceding, higher harmonic can persist.
    const turn = (t - this.changeDown) / .027;
    const yieldAir = 1 - .49 * smooth(4 * turn) * (1 - smooth(turn - .6));
    const effort = set.pa * depth * kick * support * shake * (1 - finish) * (1 - .035 * sway) * yieldAir;
    const inhale = this.refill || (after > this.taper + .015 && after < 1.55);
    this.row.set([count, inhale ? -2280 : effort, inhale ? 0 : tongue, 0, set.throat,
      set.mass, stiff, set.reach, aperture, x, v, a, this.load]);
    return this.row;
  }
}
