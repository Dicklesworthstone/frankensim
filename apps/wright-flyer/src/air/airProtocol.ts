// What the page asks of the air around the Flyer, and what the air worker answers.
// Every number in an answer comes out of the engine's `FlyerAirView`, which reads the records the
// flying aircraft leaves at each step. Places and vectors are the engine's: north, east, down.

import type { Design } from "../design.ts";

export type Vec3 = [number, number, number];

/** Who sees the air move, in the engine's numbering (`air::Seen`). */
export const SEEN = { ground: 0, aboard: 1, added: 2 } as const;
export type Seen = keyof typeof SEEN;

/** What a force arrow stands for, in the engine's numbering (`air::Arrow`). */
export const ARROW = { lift: 0, drag: 1, thrust: 2, weight: 3, ground: 4, struts: 5, net: 6, moment: 7 } as const;

/** Where the words of an air record stand that this page reads itself (`air::AIR_HEAD`). */
export const AIR = { timeS: 0, position: 1, orientation: 4, velocity: 8, wind: 14, strips: 31 } as const;

/** The aircraft whose air is asked for: its shape follows from the launch and its design. */
export interface Aircraft {
  scenario: number;
  design: Design;
}

export interface WindBox {
  /** The middle of the box from the centre of gravity: forward, right, down [m]. It rides with the aircraft. */
  centre: Vec3;
  /** Half the box's width across the wings [m]; it is half as long and a third as high. */
  halfM: number;
  seen: Seen;
}

export interface Probe {
  /** Forward, right, down from the centre of gravity when it rides along; north, east, down in the world when it stays. */
  at: Vec3;
  rides: boolean;
}

/** The pictures that are switched on. */
export interface Views {
  forces: boolean;
  streamlines: boolean;
  vortices: boolean;
  smoke: boolean;
  wind: WindBox | null;
  probe: Probe | null;
}

export interface AirAsk {
  id: number;
  aircraft: Aircraft;
  /** The steps the worker has not seen, oldest first. The last one it has seen is the moment it draws. */
  records: Float64Array[];
  /** These steps do not follow what came before: a new flight, or a jump in a replay. */
  fresh: boolean;
  views: Views;
  /** Let one puff go at the probe, and follow it. */
  letGo: boolean;
}

/** The velocity of the air at the probe, by what causes it [m/s]. */
export interface ProbeReading {
  /** Where the probe is in the world [m]. */
  at: Vec3;
  wind: Vec3;
  wings: Vec3;
  propellers: Vec3;
  /** How fast the flow the wings make spreads apart there [1/s]: zero but for round-off. */
  spreading: number;
  /** The last seconds at the probe, four numbers a step: time [s], then the velocity [m/s]. */
  history: Float64Array;
}

export interface AirAnswer {
  id: number;
  /** How long the worker took [ms], and how many points it evaluated or drew. */
  ms: number;
  points: number;
  timeS: number;
  /** The speed of the air past the aircraft, before the wings bend it [m/s]. */
  airspeedMps: number;
  /** The speed of the wind over the ground [m/s]. */
  windMps: number;
  /** What the drawn vortices of the wings carry in the drawn air, and what the solver put there [N]. */
  wingCheck: [number, number];
  /** Seven numbers an arrow: `ARROW`, where it acts, the vector [N; N m for the moment]. */
  forces: Float64Array | null;
  /** Points, and the velocity at each. */
  wind: { at: Float64Array; velocity: Float64Array } | null;
  /** Lines of `each` points, and the speed past the aircraft at each point. */
  streamlines: { at: Float64Array; speed: Float64Array; each: number } | null;
  /** Eight numbers a line: 1 for a leg of the wake, its two ends, its circulation [m^2/s]. */
  vortices: Float64Array | null;
  /** Puffs, newest first, `seeds` of one age together. */
  smoke: { at: Float64Array; seeds: number } | null;
  /** Where the puff let go at the probe has been, oldest first. */
  track: Float64Array | null;
  probe: ProbeReading | null;
}

export type AirReply = AirAnswer | { id: number; fault: string };

/** Steps the worker remembers: the probe's history. Five seconds at the page's 30 steps a second. */
export const REMEMBERED_STEPS = 150;
/** Steps of smoke behind each seed: a little over a second, some fifteen metres of air in flight. */
export const SMOKE_STEPS = 36;
/** How far the drawn legs of the wake reach [m]. The engine's own go on without end. */
export const WAKE_DRAWN_M = 25;
