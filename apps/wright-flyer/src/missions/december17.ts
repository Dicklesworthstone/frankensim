// The four flights of 17 December 1903 against the page's own engine (bead frankensim-rc-1109-root-3gc12.29.27).
//
// What nobody wrote down that day is drawn from a range, the engine flies the launch, and the distances and times it
// gives are scored against the recorded ones. The ranges below come from sources about the day, the aircraft or people
// in general, never from a flight of this engine, and they and the score were fixed before the first run. Nothing here
// is tuned to the record.
//
// Two kinds of pilot fly every day. The registered ones were chosen first. On the engine of that time they all came
// down before the shortest real flight ended, so the practised ones were added, to learn whether the machine or the
// pilot is at fault. One thing was corrected after the first run: pilots aimed from the pitch on the rail as if it were
// that of level flight (`trimPitchRad`).
//
// Repro: node scripts/december17.mjs

import { decodeSnapshot, SCENARIO, SNAPSHOT_F64S, STEP_S, windFromMph, windInAddress, type FlightSnapshot, type Launch } from "../kernel/protocol.ts";
import { type Design, DESIGN_1903, designValues } from "../design.ts";
import { deepestPart, outlineOf } from "../flightView.ts";
import { flightSeed } from "./flights.ts";

/** Orville Wright, "How We Made the First Flight" (1913), in The Early History of the Airplane, gutenberg.org/ebooks/25420. */
const ORVILLE_1913 = "Orville Wright, How We Made the First Flight, 1913 (gutenberg.org/ebooks/25420)";
const DIARY = "Orville Wright's diary, 17 December 1903";

/** One recorded flight and the wind it met. */
export interface RecordedFlight {
  readonly id: 1 | 2 | 3 | 4;
  readonly pilot: "Orville" | "Wilbur";
  /** When it left, by the clock that morning. */
  readonly left: string;
  /** Over the ground from where the machine rose [m]. */
  readonly distanceM: number;
  readonly durationS: number;
  readonly recorded: string;
  /** The mean headwind [m/s], anywhere in this range with equal chance. */
  readonly windMps: readonly [number, number];
}

// The first flight left at 10:35, the last at 12:00. Before the first, the brothers' hand anemometer read 11 to 12 m/s
// and the government's 27 mph (12.07 m/s); the diary has the hand reading, corrected, at "a little over 20 miles"
// (9.0 m/s). Before the last the hand instrument read 9 to 10 m/s and just after it a little over 8, and the
// government's 24 mph (10.7 m/s). Flights two (11:20) and three (11:40) lie between, in proportion to the clock.
const FIRST_WIND = [9.0, 12.07] as const;
const LAST_WIND = [8.0, 10.73] as const;
const windAt = (minutesAfterFirst: number): readonly [number, number] => {
  const part = minutesAfterFirst / 85;
  return [FIRST_WIND[0] + part * (LAST_WIND[0] - FIRST_WIND[0]), FIRST_WIND[1] + part * (LAST_WIND[1] - FIRST_WIND[1])];
};

export const RECORDED: readonly RecordedFlight[] = [
  {
    id: 1, pilot: "Orville", left: "10:35", distanceM: 36.6, durationS: 12, windMps: windAt(0),
    recorded: `120 ft from where it rose, 12 s, the watch not stopped promptly (${ORVILLE_1913}; ${DIARY})`,
  },
  {
    id: 2, pilot: "Wilbur", left: "11:20", distanceM: 53.3, durationS: 12, windMps: windAt(45),
    recorded: `about 175 ft, not measured (${DIARY}); less than a second longer than the first and about 75 ft farther (${ORVILLE_1913})`,
  },
  {
    id: 3, pilot: "Orville", left: "11:40", distanceM: 61.0, durationS: 15, windMps: windAt(65),
    recorded: `a little over 200 ft, 15 s (${ORVILLE_1913}); the diary gives neither`,
  },
  {
    id: 4, pilot: "Wilbur", left: "12:00", distanceM: 259.7, durationS: 59, windMps: windAt(85),
    recorded: `852 ft, 59 s, measured (${DIARY})`,
  },
];

/** A visitor's launch into a recorded flight's wind: the middle of its range, in the slider's half miles an hour, with gusts of its own. */
export function visitorLaunch(flight: RecordedFlight): Omit<Launch, "assist"> {
  const middleMph = Number(windInAddress((flight.windMps[0] + flight.windMps[1]) / 2));
  return { scenario: "kittyHawkDec17", headwindMps: windFromMph(Math.round(2 * middleMph) / 2), gustSeed: flightSeed(flight.id), design: DESIGN_1903 };
}

/** What else is unknown about the day, each with equal chance over its range. */
export const UNKNOWN = {
  /** The track was laid facing the wind; how squarely is not recorded [degrees]. */
  windOffTrackDeg: { range: [-5, 5], basis: "estimate" },
  /** Strength of the gusts along the wind over the mean wind. */
  gustShare: { range: [0.1, 0.16], basis: "neutral wind 3 m over flat sand of 0.2 to 5 mm roughness, 1 / ln(z / z0) (Davenport-Wieringa classes)" },
  /** Length of a gust along the wind [m]. */
  gustLengthM: { range: [20, 60], basis: "estimate for the lowest metres over open ground" },
  /**
   * Engine power over the 12 hp of the card. Warm, it gave 12 hp (Orville Wright, 1913) and was warmed for some minutes
   * before the first flight. Flight propeller speeds between 330 and 357 rpm are on record, and power goes with the cube.
   */
  power: { range: [0.79, 1], basis: "12 hp warm (Orville Wright, 1913) and propellers at 330 to 357 rpm (data/wright-flyer/flyer-reference.json)" },
  /** Which of the three registered pilots flies: 0, 1 or 2. */
  pilot: { range: [0, 3], basis: "fs-mbd pilot_family_v1, members 0 to 2, registered before any comparison with a flight" },
  /** How far the pitch the pilot holds lies from the aircraft's trim [degrees]. */
  aimDeg: { range: [-2, 2], basis: "estimate" },
} as const;

/** Sideways and vertical gusts against those along the wind, and their durations: the page's own gust card. */
const GUST_SHAPE = { strength: [1, 1.2 / 1.8, 0.4 / 1.8], duration: [1, 2.0 / 2.5, 1.0 / 2.5] } as const;

/** Not drawn, and why. */
export const FIXED = [
  "Air density: the record (33 to 37 F, 30.1 inHg) moves it by 0.6 %, less than a tenth of a metre a second of wind.",
  "Mass and balance: the 750 lb and the centre of gravity of the engine's card.",
  "The gust is the same over the whole aircraft.",
  "The pilot holds the nose and the wings and does not watch his height.",
] as const;

/** A pilot's elevator: angle per angle of the nose, per angular speed of it [s], and his reaction time [s]. */
export interface PitchGains {
  readonly kTheta: number;
  readonly kQ: number;
  readonly reactionS: number;
}

/** The registered pilots of `fs_mbd::crossover_pilot::pilot_family_v1`, members 0 to 2. */
export const REGISTERED_PILOTS: readonly PitchGains[] = [
  { kTheta: 1.6, kQ: 1.2, reactionS: 0.1 },
  { kTheta: 2.4, kQ: 1.8, reactionS: 0.1 },
  { kTheta: 1.0, kQ: 0.8, reactionS: 0.15 },
];
/**
 * The same three with the elevator gains that keep this machine up longest, on practice days that the comparison never
 * uses (`drawDay` sample 3, twelve days for each of sixteen pairs: `kTheta` 0.3, 0.6, 1.0 and 1.6 with `kQ` 0.15, 0.3,
 * 0.5 and 0.75 of it; the longest mean flight wins). They have learned this model and are not fitted to the record, and
 * another engine means that they have to practise again.
 */
export const PRACTISED_PILOTS: readonly PitchGains[] = [
  { kTheta: 1.6, kQ: 0.8, reactionS: 0.1 },
  { kTheta: 1.6, kQ: 0.8, reactionS: 0.1 },
  { kTheta: 1.6, kQ: 0.8, reactionS: 0.15 },
];
const PILOT_ROLL = { kPhi: 0.5, kP: 0.3, warpLimitRad: 0.148 };
const MUSCLE_LAG_S = 0.08;

/** One day drawn from the ranges. */
export interface Day {
  headwindMps: number;
  windOffTrackDeg: number;
  gustShare: number;
  gustLengthM: number;
  gustSeed: bigint;
  power: number;
  pilot: number;
  aimDeg: number;
}

const MASK = 0xffff_ffff_ffff_ffffn;

/** SplitMix64 of a counter: the same words give the same number on every computer. */
function word(...key: number[]): bigint {
  let z = 0x1903_1217n;
  for (const k of key) {
    z = (z ^ BigInt(k)) & MASK;
    z = (z + 0x9e37_79b9_7f4a_7c15n) & MASK;
    z = ((z ^ (z >> 30n)) * 0xbf58_476d_1ce4_e5b9n) & MASK;
    z = ((z ^ (z >> 27n)) * 0x94d0_49bb_1331_11ebn) & MASK;
    z ^= z >> 31n;
  }
  return z;
}

/** Day number `day` of a flight. A `sample` of its own gives days that no other sample has. */
export function drawDay(flight: RecordedFlight, day: number, sample = 0): Day {
  let n = 0;
  const between = ([low, high]: readonly [number, number] | readonly number[]): number =>
    low! + (high! - low!) * (Number(word(sample, flight.id, day, n++) >> 11n) / 2 ** 53);
  return {
    headwindMps: between(flight.windMps),
    windOffTrackDeg: between(UNKNOWN.windOffTrackDeg.range),
    gustShare: between(UNKNOWN.gustShare.range),
    gustLengthM: between(UNKNOWN.gustLengthM.range),
    power: between(UNKNOWN.power.range),
    pilot: Math.floor(between(UNKNOWN.pilot.range)),
    aimDeg: between(UNKNOWN.aimDeg.range),
    gustSeed: word(sample, flight.id, day, 99),
  };
}

/** What the pilot would answer to what he saw at `timeS`. */
interface Glance {
  timeS: number;
  canard: number;
  warp: number;
}

/** A registered pilot at the lever and the hip cradle: sees pitch and roll late, and answers through the lag of an arm. */
export class Pilot {
  readonly #gains: PitchGains;
  readonly #aimRad: number;
  readonly #seen: Glance[] = [];
  #canard = 0;
  #warp = 0;

  constructor(gains: PitchGains, aimRad: number) {
    this.#gains = gains;
    this.#aimRad = aimRad;
  }

  /** The canard angle about its trim and the wing warp [rad] for the next step. */
  answer(s: Pick<FlightSnapshot, "timeS" | "eulerRad" | "omegaBody">): { canardRad: number; warpRad: number } {
    const g = this.#gains;
    this.#seen.push({
      timeS: s.timeS,
      canard: -g.kTheta * (s.eulerRad[1] - this.#aimRad) - g.kQ * s.omegaBody[1],
      warp: -PILOT_ROLL.kPhi * s.eulerRad[0] - PILOT_ROLL.kP * s.omegaBody[0],
    });
    const then = s.timeS - g.reactionS;
    while (this.#seen.length > 1 && this.#seen[1]!.timeS <= then) this.#seen.shift();
    const [a, b] = this.#seen as [Glance, Glance | undefined];
    if (a.timeS <= then) {
      const part = b === undefined ? 0 : (then - a.timeS) / (b.timeS - a.timeS);
      const late = { canard: a.canard + part * ((b?.canard ?? a.canard) - a.canard), warp: a.warp + part * ((b?.warp ?? a.warp) - a.warp) };
      const follow = 1 - Math.exp(-STEP_S / MUSCLE_LAG_S);
      this.#canard += follow * (late.canard - this.#canard);
      this.#warp += follow * (late.warp - this.#warp);
    }
    const limit = PILOT_ROLL.warpLimitRad;
    return { canardRad: this.#canard, warpRad: Math.max(-limit, Math.min(limit, this.#warp)) };
  }
}

/** An aircraft other than the page's, to show that the score can tell the difference. */
export interface Aircraft {
  design: Design;
  /** The pilot's throttle. */
  power: number;
}
export const PAGE_AIRCRAFT: Aircraft = { design: DESIGN_1903, power: 1 };

export type EndReason = "touched the sand" | "never left the sand" | "still flying" | "engine refused";

/** One simulated flight, measured as the brothers measured theirs: from where the machine rose to where it came down. */
export interface SimulatedFlight {
  distanceM: number;
  durationS: number;
  end: EndReason;
  highestM: number;
  /** How far along the rail it rose [m], or the rail's end. */
  runM: number;
  /** What the engine said when it refused. */
  refusal: string | null;
}

/** The longest a flight is followed [s]: twice the longest one of that day. */
export const LIMIT_S = 120;

type Engine = Pick<typeof import("../wasm-pkg/fs_flyer_wasm.js"), "FlyerDynamicAircraft">;

/** The pitch of level flight on the card's power [rad]: the one the engine starts its scenario in the air with. */
export function trimPitchRad(engine: Engine, design: Design): number {
  const level = engine.FlyerDynamicAircraft.with_design(SCENARIO.airborneTrim, 0, designValues(design));
  try {
    const words = new Float64Array(SNAPSHOT_F64S);
    level.snapshot_into(words);
    return decodeSnapshot(words).eulerRad[1];
  } finally {
    level.free();
  }
}

/** Flies one day of a flight on the page's engine. */
export function fly(engine: Engine, day: Day, pilots = REGISTERED_PILOTS, aircraft: Aircraft = PAGE_AIRCRAFT, limitS = LIMIT_S): SimulatedFlight {
  const wind = day.headwindMps;
  const sim = engine.FlyerDynamicAircraft.with_design(SCENARIO.kittyHawkDec17, wind, designValues(aircraft.design));
  const outline = outlineOf(aircraft.design);
  try {
    const along = day.gustShare * wind;
    const [sx, sy, sz] = GUST_SHAPE.strength.map((k) => k * along) as [number, number, number];
    const [tx, ty, tz] = GUST_SHAPE.duration.map((k) => (k * day.gustLengthM) / wind) as [number, number, number];
    sim.set_gusts(day.gustSeed, sx, sy, sz, tx, ty, tz);
    const words = new Float64Array(SNAPSHOT_F64S);
    const read = (): FlightSnapshot => {
      sim.snapshot_into(words);
      return decodeSnapshot(words);
    };
    let s = read();
    const off = (day.windOffTrackDeg * Math.PI) / 180;
    // On the rail the nose points lower than in level flight.
    const pilot = new Pilot(pilots[day.pilot]!, trimPitchRad(engine, aircraft.design) + (day.aimDeg * Math.PI) / 180);
    let rose: { timeS: number; x: number; y: number } | null = null;
    let highestM = 0;
    const flown = (end: EndReason, refusal: string | null = null): SimulatedFlight => ({
      distanceM: rose === null ? 0 : Math.hypot(s.posNed[0] - rose.x, s.posNed[1] - rose.y),
      durationS: rose === null ? 0 : s.timeS - rose.timeS,
      end,
      highestM,
      runM: rose?.x ?? s.posNed[0],
      refusal,
    });
    while (s.timeS < limitS) {
      const { canardRad, warpRad } = pilot.answer(s);
      try {
        sim.set_controls(canardRad, warpRad, day.power * aircraft.power, -wind * Math.cos(off), wind * Math.sin(off), 0);
        sim.advance(STEP_S, 1);
      } catch (error) {
        return flown("engine refused", String(error));
      }
      s = read();
      if (s.outcome === "on-rail") continue;
      rose ??= { timeS: s.timeS, x: s.posNed[0], y: s.posNed[1] };
      highestM = Math.max(highestM, -s.posNed[2]);
      if (s.skidInContact || (deepestPart(s, outline)?.depthM ?? 0) > 0) return flown("touched the sand");
    }
    return flown(rose === null ? "never left the sand" : "still flying");
  } finally {
    sim.free();
  }
}

/** A flight as the score sees it: distance and time, each as a multiple of the recorded one. */
type Point = readonly [number, number];
export const relative = (f: Pick<SimulatedFlight, "distanceM" | "durationS">, to: Pick<RecordedFlight, "distanceM" | "durationS">): Point =>
  [f.distanceM / to.distanceM, f.durationS / to.durationS];
const apart = (a: Point, b: Point): number => Math.hypot(a[0] - b[0], a[1] - b[1]);

/**
 * The energy score of a set of simulated flights against one that took place (Gneiting and Raftery 2007, eq. 22), with
 * the unbiased mean over pairs: 0 is perfect and smaller is better. Its standard error is the jackknife's over the days.
 */
export function energyScore(simulated: readonly Point[], happened: Point): { score: number; standardError: number } {
  const n = simulated.length;
  if (n < 3) throw new RangeError("the score needs at least three flights");
  const away = simulated.map((p) => apart(p, happened));
  const toOthers = simulated.map((p) => simulated.reduce((sum, q) => sum + apart(p, q), 0));
  const sumAway = away.reduce((a, b) => a + b, 0);
  const sumPairs = toOthers.reduce((a, b) => a + b, 0);
  const of = (away_: number, pairs: number, m: number): number => away_ / m - pairs / (2 * m * (m - 1));
  const without = simulated.map((_, i) => of(sumAway - away[i]!, sumPairs - 2 * toOthers[i]!, n - 1));
  const mean = without.reduce((a, b) => a + b, 0) / n;
  const spread = without.reduce((sum, v) => sum + (v - mean) ** 2, 0);
  return { score: of(sumAway, sumPairs, n), standardError: Math.sqrt(((n - 1) / n) * spread) };
}

/** The value a share `q` of the numbers lies below, between neighbours in proportion. */
export function quantile(values: readonly number[], q: number): number {
  const sorted = [...values].sort((a, b) => a - b);
  const at = q * (sorted.length - 1);
  const low = Math.floor(at);
  return sorted[low]! + (at - low) * ((sorted[low + 1] ?? sorted[low]!) - sorted[low]!);
}

/** One flight's row in the table. */
export interface FlightSummary {
  id: number;
  recordedDistanceM: number;
  recordedDurationS: number;
  windMps: readonly [number, number];
  days: number;
  /** Tenth, middle and ninetieth percentile. */
  distanceM: [number, number, number];
  durationS: [number, number, number];
  longestS: number;
  /** Share of the simulated flights shorter than the recorded one. */
  shorter: number;
  /** Share of the simulated flights that ended sooner. */
  sooner: number;
  ends: Record<EndReason, number>;
  score: number;
  standardError: number;
}

export function summarize(flight: RecordedFlight, flights: readonly SimulatedFlight[]): FlightSummary {
  const three = (values: number[]): [number, number, number] => [quantile(values, 0.1), quantile(values, 0.5), quantile(values, 0.9)];
  const share = (test: (f: SimulatedFlight) => boolean): number => flights.filter(test).length / flights.length;
  const ends: Record<EndReason, number> = { "touched the sand": 0, "never left the sand": 0, "still flying": 0, "engine refused": 0 };
  for (const f of flights) ends[f.end] += 1;
  return {
    id: flight.id,
    recordedDistanceM: flight.distanceM,
    recordedDurationS: flight.durationS,
    windMps: flight.windMps,
    days: flights.length,
    distanceM: three(flights.map((f) => f.distanceM)),
    durationS: three(flights.map((f) => f.durationS)),
    longestS: Math.max(...flights.map((f) => f.durationS)),
    shorter: share((f) => f.distanceM < flight.distanceM),
    sooner: share((f) => f.durationS < flight.durationS),
    ends,
    ...energyScore(flights.map((f) => relative(f, flight)), [1, 1]),
  };
}
