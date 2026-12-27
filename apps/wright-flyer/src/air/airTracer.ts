// Answers the page's questions about the air, from the engine's own `FlyerAirView`.
// It remembers the last steps of the flight, so that the smoke, the puff's track and the probe's
// history are the same whether a view was on all along or was switched on in a pause or a replay.

import type { FlyerAirView } from "../wasm-pkg/fs_flyer_wasm.js";
import { designValues, sameDesign } from "../design.ts";
import {
  AIR,
  type AirAnswer,
  type AirAsk,
  type Aircraft,
  type Probe,
  type ProbeReading,
  REMEMBERED_STEPS,
  SEEN,
  SMOKE_STEPS,
  type Vec3,
  WAKE_DRAWN_M,
  type WindBox,
} from "./airProtocol.ts";

type AirViewCtor = new (scenario: number, design: Float64Array) => FlyerAirView;

/** Streamlines: this many steps of this length [m]. */
const LINE_STEPS = 50;
const LINE_STEP_M = 0.3;
/** Smoke and streamlines start this far ahead of each strip of the wings, and this far above it [m]. */
const RAKE_AHEAD_M = 2.5;
const RAKE_ABOVE_M = 0.15;
/** Places in the wind box: along the flight, across the wings, up. */
const BOX_GRID = [5, 9, 4] as const;
/** The longest track kept of a puff, in steps: ten seconds. */
const TRACK_STEPS = 300;

/** A world vector in body axes, by the record's orientation `[w, x, y, z]`. */
function toBody(record: Float64Array, v: Vec3): Vec3 {
  const [w, x, y, z] = record.subarray(AIR.orientation, AIR.orientation + 4) as unknown as [number, number, number, number];
  // The inverse turn: the vector part changes sign.
  const [a, b, c] = [-x, -y, -z];
  const t: Vec3 = [2 * (b * v[2] - c * v[1]), 2 * (c * v[0] - a * v[2]), 2 * (a * v[1] - b * v[0])];
  return [
    v[0] + w * t[0] + (b * t[2] - c * t[1]),
    v[1] + w * t[1] + (c * t[0] - a * t[2]),
    v[2] + w * t[2] + (a * t[1] - b * t[0]),
  ];
}

const vec = (words: ArrayLike<number>, at: number): Vec3 => [words[at]!, words[at + 1]!, words[at + 2]!];

export class AirTracer {
  private readonly View: AirViewCtor;
  private aircraft: Aircraft | null = null;
  /** Shows the moment that is drawn. */
  private view: FlyerAirView | null = null;
  /** Steps through the flight, carrying what drifts with the air. */
  private carrier: FlyerAirView | null = null;
  /** The last steps, oldest first. */
  private steps: Float64Array[] = [];
  /** The seeds of the smoke and the streamlines, from the centre of gravity in body axes [m]. */
  private rake: Float64Array = new Float64Array(0);
  /** Puffs newest first, one of each seed at a time; null while there is no smoke. */
  private smoke: { at: Float64Array; rows: number } | null = null;
  private track: number[] | null = null;
  private probe: Probe | null = null;
  private history: number[] = [];

  constructor(View: AirViewCtor) {
    this.View = View;
  }

  answer(ask: AirAsk): AirAnswer {
    const began = performance.now();
    this.take(ask);
    const { view, steps } = this;
    const now = steps.at(-1);
    if (view === null || now === undefined) throw new Error("no step of a flight has been shown");
    const { views } = ask;
    const streamlines = views.streamlines ? this.streamlines(view) : null;
    const wind = views.wind === null ? null : this.windBox(view, views.wind);
    const smoke = this.smoke === null ? null : { at: this.smoke.at.slice(0, 3 * this.seeds() * this.smoke.rows), seeds: this.seeds() };
    const probe = views.probe === null ? null : this.read(view, views.probe);
    const velocity = vec(now, AIR.velocity);
    const blowing = vec(now, AIR.wind);
    return {
      id: ask.id,
      ms: performance.now() - began,
      points: ((streamlines?.at.length ?? 0) + (wind?.at.length ?? 0) + (smoke?.at.length ?? 0)) / 3 + (probe === null ? 0 : 1),
      timeS: now[AIR.timeS]!,
      airspeedMps: Math.hypot(...velocity.map((v, i) => blowing[i]! - v)),
      windMps: Math.hypot(...blowing),
      wingCheck: Array.from(view.wing_check()) as [number, number],
      forces: views.forces ? view.forces() : null,
      wind,
      streamlines,
      vortices: views.vortices ? view.vortex_lines(WAKE_DRAWN_M) : null,
      smoke,
      track: this.track === null ? null : Float64Array.from(this.track),
      probe,
    };
  }

  dispose(): void {
    this.view?.free();
    this.carrier?.free();
    this.view = null;
    this.carrier = null;
  }

  private seeds(): number {
    return this.rake.length / 3;
  }

  /** Take in the new steps, and let what drifts drift with them. */
  private take(ask: AirAsk): void {
    const { aircraft, records, views } = ask;
    if (this.aircraft?.scenario !== aircraft.scenario || !sameDesign(this.aircraft.design, aircraft.design)) {
      this.dispose();
      this.view = new this.View(aircraft.scenario, designValues(aircraft.design));
      this.carrier = new this.View(aircraft.scenario, designValues(aircraft.design));
      this.aircraft = { ...aircraft };
      this.rake = new Float64Array(0);
      this.steps = [];
    }
    const view = this.view!;
    const carrier = this.carrier!;
    if (ask.fresh) {
      this.steps = [];
      this.smoke = null;
      this.track = null;
      this.history = [];
      this.probe = null;
    }
    const known = this.steps.length;
    this.steps.push(...records);
    const now = this.steps.at(-1);
    if (now === undefined) return;
    if (records.length > 0) view.show(now);
    if (this.rake.length === 0) this.rake = this.placeRake(view, now);

    // What drifts goes from step to step.
    if (!views.smoke) this.smoke = null;
    const catchUp = views.smoke && this.smoke === null;
    if (catchUp) this.smoke = { at: new Float64Array(3 * this.seeds() * SMOKE_STEPS), rows: 0 };
    const from = catchUp ? Math.max(0, this.steps.length - SMOKE_STEPS) : known;
    for (let i = from; i < this.steps.length; i += 1) {
      carrier.show(this.steps[i]!);
      if (this.track !== null && i >= known) this.carryTrack(carrier);
      if (this.smoke !== null) this.carrySmoke(carrier, this.smoke);
    }

    this.steps.splice(0, Math.max(0, this.steps.length - REMEMBERED_STEPS));
    this.remember(view, views.probe, records);
    if (ask.letGo && views.probe !== null) {
      // The puff starts here and now; the next step carries it off.
      carrier.show(now);
      this.track = [...this.place(view, views.probe)];
    }
  }

  private carrySmoke(carrier: FlyerAirView, smoke: { at: Float64Array; rows: number }): void {
    const row = this.rake.length;
    if (smoke.rows > 0) {
      const puffs = smoke.at.subarray(0, row * smoke.rows);
      if (!carrier.carry(puffs)) smoke.rows = 0;
    }
    smoke.at.copyWithin(row, 0, row * (SMOKE_STEPS - 1));
    smoke.at.set(carrier.to_world(this.rake), 0);
    smoke.rows = Math.min(SMOKE_STEPS, smoke.rows + 1);
  }

  private carryTrack(carrier: FlyerAirView): void {
    const track = this.track!;
    const puff = Float64Array.from(track.slice(-3));
    if (!carrier.carry(puff)) {
      this.track = null;
    } else if (track.length < 3 * TRACK_STEPS) {
      track.push(...puff);
    }
  }

  /** Seeds ahead of the strips of the two wings, a row a strip. The canard is ahead of them and the rudders are behind. */
  private placeRake(view: FlyerAirView, now: Float64Array): Float64Array {
    const strips = (now.length - AIR.strips) / 4;
    const forces = view.forces();
    const cg = vec(now, AIR.position);
    const seeds: number[] = [];
    for (let k = 0; k < strips; k += 1) {
      // Two arrows a strip, lift and drag, at the strip's middle.
      const at = vec(forces, 14 * k + 1);
      const arm = toBody(now, [at[0] - cg[0], at[1] - cg[1], at[2] - cg[2]]);
      // To the millimetre: the same seeds whichever moment of the flight they were worked out from.
      if (Math.abs(arm[0]) < 2) seeds.push(...[arm[0] + RAKE_AHEAD_M, arm[1], arm[2] - RAKE_ABOVE_M].map((x) => Math.round(1000 * x) / 1000));
    }
    return Float64Array.from(seeds);
  }

  private streamlines(view: FlyerAirView): { at: Float64Array; speed: Float64Array; each: number } {
    const at = view.streamlines(view.to_world(this.rake), LINE_STEP_M, LINE_STEPS);
    const velocity = view.velocities(at, SEEN.aboard);
    const speed = new Float64Array(at.length / 3);
    for (let i = 0; i < speed.length; i += 1) speed[i] = Math.hypot(...vec(velocity, 3 * i));
    return { at, speed, each: LINE_STEPS + 1 };
  }

  private windBox(view: FlyerAirView, box: WindBox): { at: Float64Array; velocity: Float64Array } {
    const [along, across, up] = BOX_GRID;
    const place = (i: number, n: number, half: number): number => ((2 * i) / (n - 1) - 1) * half;
    const arms: number[] = [];
    for (let i = 0; i < along; i += 1) {
      for (let j = 0; j < across; j += 1) {
        for (let k = 0; k < up; k += 1) {
          arms.push(
            box.centre[0] + place(i, along, box.halfM / 2),
            box.centre[1] + place(j, across, box.halfM),
            box.centre[2] + place(k, up, box.halfM / 3),
          );
        }
      }
    }
    // Only the places above the sand.
    const all = view.to_world(Float64Array.from(arms));
    const kept: number[] = [];
    for (let p = 0; p < all.length; p += 3) if (all[p + 2]! < 0) kept.push(...vec(all, p));
    const at = Float64Array.from(kept);
    return { at, velocity: view.velocities(at, SEEN[box.seen]) };
  }

  /** Where the probe is in the world, never under the sand. */
  private place(view: FlyerAirView, probe: Probe): Vec3 {
    const at = probe.rides ? vec(view.to_world(Float64Array.from(probe.at)), 0) : ([...probe.at] as Vec3);
    return [at[0], at[1], Math.min(at[2], 0)];
  }

  /** Keep the probe's history: the new steps for a probe that stayed where it was, all of them for one that was moved. */
  private remember(view: FlyerAirView, probe: Probe | null, records: Float64Array[]): void {
    if (probe === null) {
      this.probe = null;
      this.history = [];
      return;
    }
    const moved = this.probe === null || this.probe.rides !== probe.rides || this.probe.at.some((x, i) => x !== probe.at[i]);
    if (moved) this.history = [];
    const steps = moved ? this.steps : records;
    for (const step of steps) {
      view.show(step);
      const at = Float64Array.from(this.place(view, probe));
      this.history.push(step[AIR.timeS]!, ...view.velocities(at, SEEN.ground));
    }
    this.history.splice(0, Math.max(0, this.history.length - 4 * REMEMBERED_STEPS));
    this.probe = { at: [...probe.at], rides: probe.rides };
  }

  private read(view: FlyerAirView, probe: Probe): ProbeReading {
    const at = this.place(view, probe);
    const words = view.probe(...at);
    return {
      at,
      wind: vec(words, 0),
      wings: vec(words, 3),
      propellers: vec(words, 6),
      spreading: words[9]!,
      history: Float64Array.from(this.history),
    };
  }
}
