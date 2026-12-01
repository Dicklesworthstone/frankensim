// The engine snapshot the page reads. `FlyerFlightSystem::snapshot_into`
// (crates/fs-flyer-wasm/src/system.rs) writes `SNAPSHOT_F64S` words in the order
// below. The page shows what it is given: it works out no physical quantity of
// its own, so a change there is a change here, in one place.

/** Number of `f64` words in one snapshot. */
export const SNAPSHOT_F64S = 48;

/** Word index of each field. */
export const K = {
  timeS: 0,
  posX: 1,
  posY: 2,
  posZ: 3,
  velX: 4,
  velY: 5,
  velZ: 6,
  roll: 7,
  pitch: 8,
  yaw: 9,
  p: 10,
  q: 11,
  r: 12,
  omegaProp: 13,
  airspeed: 14,
  alpha: 15,
  lift: 16,
  drag: 17,
  thrust: 18,
  latticeWeight: 19,
  onRail: 20,
  railReleased: 21,
  skidInContact: 22,
  railNormal: 23,
  skidNormal: 24,
  skidFriction: 25,
  slidingDistance: 26,
  airframeEnergy: 27,
  ledgerResidual: 28,
  entropy: 29,
  atmosphereHeat: 30,
  groundHeat: 31,
  canardApplied: 32,
  warpCommanded: 33,
  canardCommanded: 34,
  windX: 35,
  windY: 36,
  windZ: 37,
  propTorque: 38,
  mass: 39,
  weight: 40,
  assistActive: 41,
  newtonIterations: 42,
  dtAccepted: 43,
  outcome: 44,
  beta: 45,
  steps: 46,
  shortenings: 47,
} as const;

/** Launch scenarios, in the engine's numbering (`FlyerScenario`). */
export const SCENARIO = {
  /** Sourced 1903-12-17 Kitty Hawk: the 60 ft rail. */
  kittyHawkDec17: 0,
  /** 1904 Huffman Prairie: the derrick catapult, a 30 m rail and a near-calm wind. */
  huffman1904Catapult: 1,
  /** Level flight at the design's trim point, 15 m up. */
  airborneTrim: 2,
} as const;

export type ScenarioKey = keyof typeof SCENARIO;

/**
 * What each launch scenario is, for the page's own text and diorama. The rail
 * lengths and winds restate the engine's cards (`FlyerDynamicCard`); the card the
 * engine sends with `ready` stays the authority for every number the page shows.
 */
export const SCENARIO_INFO = {
  kittyHawkDec17: {
    title: "Kill Devil Hills · 17 December 1903",
    blurb: "the 60 ft launch rail",
    site: "kdh",
    railLengthM: 18.288,
    headwindMps: 12.07,
  },
  huffman1904Catapult: {
    title: "Huffman Prairie · 1904",
    blurb: "the derrick catapult and a 30 m rail",
    site: "huffman",
    railLengthM: 30.0,
    headwindMps: 2.0,
  },
  airborneTrim: {
    title: "In the air over Kitty Hawk",
    blurb: "level flight at the design's trim point, 15 m up",
    site: "kdh",
    railLengthM: 18.288,
    headwindMps: 0,
  },
} as const;

/** What the aircraft is doing, in the engine's numbering (`Outcome`). */
export type Outcome = "on-rail" | "airborne" | "on-skids" | "stopped";

/** What the next engine is built with. */
export interface Launch {
  scenario: ScenarioKey;
  headwindMps: number;
  assist: boolean;
  gustSeed: bigint | null;
}

/** An unsigned 64-bit seed for the engine; null denotes steady wind. */
export function parseGustSeed(text: string | null): bigint | null {
  if (text === null || !/^\d{1,20}$/.test(text)) return null;
  const seed = BigInt(text);
  return seed <= 0xffff_ffff_ffff_ffffn ? seed : null;
}

/** Estimated coastal preset from FlyerGustSpec::kitty_hawk_dec17_estimated.
 * Each launch owns a fresh engine; steady wind needs no gust setter. */
export function configureGusts(
  aircraft: Pick<import("../wasm-pkg/fs_flyer_wasm.js").FlyerDynamicAircraft, "set_gusts">,
  seed: bigint | null,
): void {
  if (seed === null) return;
  if (typeof aircraft.set_gusts !== "function") {
    throw new Error("This engine package does not support seeded gusts. Choose steady wind or rebuild the WASM package.");
  }
  aircraft.set_gusts(seed, 1.8, 1.2, 0.4, 2.5, 2.0, 1.0);
}

/** The most wind a launch may be given, in miles per hour: the top of the Conditions panel's slider, which a link must not exceed. */
const MAX_WIND_MPH = 35;

const MPS_TO_MPH = 2.2369362920544;

/** Read a shareable launch from the address: `?launch=<scenario>&wind=<mph>&assist=0`. */
export function launchFromParams(params: URLSearchParams): Launch {
  const asked = params.get("launch");
  const scenario = asked !== null && Object.prototype.hasOwnProperty.call(SCENARIO, asked)
    ? (asked as ScenarioKey)
    : "kittyHawkDec17";
  const askedWind = params.get("wind");
  const wind = askedWind === null || askedWind.trim() === "" ? Number.NaN : Number(askedWind);
  const headwindMps =
    Number.isFinite(wind) && wind >= 0 && wind <= MAX_WIND_MPH
      ? wind / MPS_TO_MPH
      : SCENARIO_INFO[scenario].headwindMps;
  return { scenario, headwindMps, assist: params.get("assist") !== "0", gustSeed: parseGustSeed(params.get("gust")) };
}

const OUTCOMES: readonly Outcome[] = ["on-rail", "airborne", "on-skids", "stopped"];

/** One engine snapshot, copied out of the transferred words. */
export interface FlightSnapshot {
  timeS: number;
  /** CG in world NED [m]: x forward, y right, z down. */
  posNed: [number, number, number];
  /** CG velocity in world NED [m/s]. */
  velNed: [number, number, number];
  /** Attitude ZYX Euler angles [rad]: roll, pitch, yaw. */
  eulerRad: [number, number, number];
  /** Body angular velocity [rad/s]: p roll, q pitch, r yaw. */
  omegaBody: [number, number, number];
  omegaProp: number;
  airspeed: number;
  alpha: number;
  beta: number;
  lift: number;
  drag: number;
  thrust: number;
  /** 1 while the lattice solves the loads, below 1 in the fixed low-speed closure's blend. */
  latticeWeight: number;
  onRail: boolean;
  railReleased: boolean;
  skidInContact: boolean;
  railNormal: number;
  skidNormal: number;
  skidFriction: number;
  slidingDistance: number;
  airframeEnergy: number;
  ledgerResidual: number;
  entropy: number;
  atmosphereHeat: number;
  groundHeat: number;
  canardApplied: number;
  warpCommanded: number;
  canardCommanded: number;
  /** World NED wind [m/s]. */
  windNed: [number, number, number];
  propTorque: number;
  mass: number;
  weight: number;
  assistActive: boolean;
  newtonIterations: number;
  dtAccepted: number;
  outcome: Outcome;
  steps: number;
  shortenings: number;
}

/**
 * Copy the engine's words into a snapshot. Throws a `RangeError` on a wrong
 * length, a non-finite word or an unknown outcome code: a snapshot the engine
 * did not write is never shown.
 */
export function decodeSnapshot(words: ArrayLike<number>): FlightSnapshot {
  if (words.length !== SNAPSHOT_F64S) {
    throw new RangeError(`snapshot needs ${SNAPSHOT_F64S} words, got ${words.length}`);
  }
  const w = (i: number): number => {
    const value = words[i] as number;
    if (!Number.isFinite(value)) {
      throw new RangeError(`snapshot word ${i} is not finite: ${value}`);
    }
    return value;
  };
  const outcome = OUTCOMES[w(K.outcome)];
  if (outcome === undefined) {
    throw new RangeError(`snapshot outcome code ${words[K.outcome]} is unknown`);
  }
  const flag = (i: number): boolean => w(i) !== 0;
  return {
    timeS: w(K.timeS),
    posNed: [w(K.posX), w(K.posY), w(K.posZ)],
    velNed: [w(K.velX), w(K.velY), w(K.velZ)],
    eulerRad: [w(K.roll), w(K.pitch), w(K.yaw)],
    omegaBody: [w(K.p), w(K.q), w(K.r)],
    omegaProp: w(K.omegaProp),
    airspeed: w(K.airspeed),
    alpha: w(K.alpha),
    beta: w(K.beta),
    lift: w(K.lift),
    drag: w(K.drag),
    thrust: w(K.thrust),
    latticeWeight: w(K.latticeWeight),
    onRail: flag(K.onRail),
    railReleased: flag(K.railReleased),
    skidInContact: flag(K.skidInContact),
    railNormal: w(K.railNormal),
    skidNormal: w(K.skidNormal),
    skidFriction: w(K.skidFriction),
    slidingDistance: w(K.slidingDistance),
    airframeEnergy: w(K.airframeEnergy),
    ledgerResidual: w(K.ledgerResidual),
    entropy: w(K.entropy),
    atmosphereHeat: w(K.atmosphereHeat),
    groundHeat: w(K.groundHeat),
    canardApplied: w(K.canardApplied),
    warpCommanded: w(K.warpCommanded),
    canardCommanded: w(K.canardCommanded),
    windNed: [w(K.windX), w(K.windY), w(K.windZ)],
    propTorque: w(K.propTorque),
    mass: w(K.mass),
    weight: w(K.weight),
    assistActive: flag(K.assistActive),
    newtonIterations: w(K.newtonIterations),
    dtAccepted: w(K.dtAccepted),
    outcome,
    steps: w(K.steps),
    shortenings: w(K.shortenings),
  };
}

/** Step length the page steps the engine with [s]: on the kernel's own damped-launch runs a 1/30 s step lands within about 1% of a 1/120 s step over 14 s. */
export const STEP_S = 1 / 30;

/** Messages main thread -> worker. */
export type EngineRequest =
  | { type: "start"; runId: number; scenario: number; headwindMps: number; assist: boolean; gustSeed: bigint | null }
  | { type: "input"; canardOffsetRad: number; warpRad: number }
  | { type: "assist"; on: boolean }
  | { type: "pause"; on: boolean };

/** Messages worker -> main thread. `words` rides along as its own transfer. */
export type EngineReply =
  | { type: "ready"; scenario: number; stepS: number; cardJson: string; trimCanardRad: number }
  | { type: "frame"; stepMs: number }
  | { type: "refusal"; message: string }
  | { type: "fatal"; message: string };

/** Run identity travels with every reply, including refusals and queued first frames. */
export type EngineMessage = EngineReply & { runId: number; words?: Float64Array };
