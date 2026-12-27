// The engine snapshot the page reads. `FlyerFlightSystem::snapshot_into`
// (crates/fs-flyer-wasm/src/system.rs) writes `SNAPSHOT_F64S` words in the order
// below. The page shows what it is given: it works out no physical quantity of
// its own, so a change there is a change here, in one place.

import { type Design, designFromParams } from "../design.ts";
import type { WasmPreference, WasmVariant } from "./wasmVariant.ts";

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
    // 21 mph: what the brothers read at the camp, "all against twenty one mile wind" (telegram). The Weather
    // Bureau's instrument at the village, higher and miles away, read 27.
    headwindMps: 9.387_84,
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

/** Propeller-wash to wing coupling mode, matching `FlyerSlipstreamCoupling`. */
export type SlipstreamMode = "reciprocal" | "prescribed" | "disabled";

export const SLIPSTREAM_MODE: Record<SlipstreamMode, number> = {
  disabled: 0,
  prescribed: 1,
  reciprocal: 2,
};

/** What the next engine is built with. */
export interface Launch {
  scenario: ScenarioKey;
  headwindMps: number;
  assist: boolean;
  gustSeed: bigint | null;
  /** The aircraft: that of 1903, or one a visitor changed. */
  design: Design;
  /** Propeller-wash coupling mode (defaults to `"reciprocal"`, two-way lossless power map). */
  slipstream?: SlipstreamMode;
  /** Pilot engine throttle in `[0, 1]` (defaults to `1`, full power). */
  throttle?: number;
  /** Enable the 1-DOF overbalanced mechanical canard linkage (40% chord hinge, cable stretch, friction). */
  mechanicalCanard?: boolean;
  /** Enable Kitty Hawk log-law vertical wind shear + wall-blocked Mann turbulence (length scale 15 m). */
  boundaryLayerWind?: boolean;
  /** Enable physical wingtip, canard & swept propeller sand-strike impulses + impact report. */
  airframeStrikes?: boolean;
  /** Enable 1903 4-cylinder engine torque curve, 95% chain efficiency & bearing viscous drag. */
  realisticEngine?: boolean;
  /** Enable 6-DOF entrained fluid added mass (fs-mbd::added_mass AnalyticStrip). */
  addedMass?: boolean;
}

/** The pilot's lever at full travel moves the canard this far about its trim setting [rad]. A control mapping, not physics. */
export const CANARD_OFFSET_FULL_RAD = 0.2;
/** A control's travel from the middle to its stop, in whole steps. The page sends whole numbers, so a flight flown again from its record gets the same angles to the last bit. */
export const CONTROL_STEPS = 1000;

/** The pilot's two controls, each a whole number from `-CONTROL_STEPS` to `CONTROL_STEPS`. */
export interface PilotInput {
  /** Positive is the lever pulled back: canard up, nose up. */
  canard: number;
  /** Positive is the cradle to the right: right wing down. */
  warp: number;
}

/** Everything the engine is told for one step that is not fixed at the launch. */
export interface StepInput extends PilotInput {
  assist: boolean;
}

/** The control angles the engine takes: canard offset about trim [rad], warp command [rad]. The hip cradle at full travel warps the wing to the aircraft's stop. */
export function controlAngles(input: PilotInput, warpStopRad: number): { canardOffsetRad: number; warpRad: number } {
  // Adding 0 turns -0, which a record does not keep, into 0: the engine would tell them apart.
  return {
    canardOffsetRad: (input.canard / CONTROL_STEPS) * CANARD_OFFSET_FULL_RAD + 0,
    warpRad: (input.warp / CONTROL_STEPS) * warpStopRad + 0,
  };
}

/** A name for one build of the engine: a 32-bit FNV-1a hash of its bytes, as eight hex digits. */
export function engineVersion(wasm: Uint8Array): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < wasm.length; i += 1) {
    hash = Math.imul(hash ^ wasm[i]!, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

/** An unsigned 64-bit seed for the engine; null denotes steady wind. */
export function parseGustSeed(text: string | null): bigint | null {
  if (text === null || !/^\d{1,20}$/.test(text)) return null;
  const seed = BigInt(text);
  return seed <= 0xffff_ffff_ffff_ffffn ? seed : null;
}

/** The wind the gust preset below is made for [m/s]: 27 mph. */
export const GUST_PRESET_WIND_MPS = 12.07;

/** Estimated coastal preset from FlyerGustSpec::kitty_hawk_dec17_estimated, made for a wind of `GUST_PRESET_WIND_MPS`.
 * Gusts grow with the wind that makes them, so the strengths scale with this launch's wind and calm air has none.
 * Each launch owns a fresh engine; steady wind needs no gust setter. */
export function configureGusts(
  aircraft: Pick<import("../wasm-pkg/fs_flyer_wasm.js").FlyerDynamicAircraft, "set_gusts">,
  seed: bigint | null,
  headwindMps: number,
): void {
  if (seed === null || headwindMps === 0) return;
  if (typeof aircraft.set_gusts !== "function") {
    throw new Error("This engine package does not support seeded gusts. Choose steady wind or rebuild the WASM package.");
  }
  const part = headwindMps / GUST_PRESET_WIND_MPS;
  aircraft.set_gusts(seed, 1.8 * part, 1.2 * part, 0.4 * part, 2.5, 2.0, 1.0);
}

/** The most wind a launch may be given, in miles per hour: the top of the Conditions panel's slider, which a link must not exceed. */
const MAX_WIND_MPH = 35;

const MPS_TO_MPH = 2.2369362920544;

/** A headwind [m/s] from miles per hour, and back as the address writes it: `21`, not the `20.99999999999998` of the plain product. */
export const windFromMph = (mph: number): number => mph / MPS_TO_MPH;
export const windInAddress = (headwindMps: number): string => String(Number((headwindMps * MPS_TO_MPH).toPrecision(12)));

/** Read a shareable launch from the address: `?launch=<scenario>&wind=<mph>&assist=0`, and the aircraft's changes (`designFromParams`). */
export function launchFromParams(params: URLSearchParams): Launch {
  const asked = params.get("launch");
  const scenario = asked !== null && Object.prototype.hasOwnProperty.call(SCENARIO, asked)
    ? (asked as ScenarioKey)
    : "kittyHawkDec17";
  const askedWind = params.get("wind");
  const wind = askedWind === null || askedWind.trim() === "" ? Number.NaN : Number(askedWind);
  const headwindMps =
    Number.isFinite(wind) && wind >= 0 && wind <= MAX_WIND_MPH
      ? windFromMph(wind)
      : SCENARIO_INFO[scenario].headwindMps;
  const launch: Launch = {
    scenario,
    headwindMps,
    assist: params.get("assist") !== "0",
    gustSeed: parseGustSeed(params.get("gust")),
    design: designFromParams(params),
  };
  const wash = params.get("wash");
  if (wash === "prescribed" || wash === "disabled") {
    launch.slipstream = wash;
  }
  const throttleRaw = params.get("throttle");
  if (throttleRaw !== null && throttleRaw.trim() !== "") {
    const pct = Number(throttleRaw);
    if (Number.isFinite(pct) && pct >= 0 && pct <= 100 && pct !== 100) {
      launch.throttle = pct / 100;
    }
  }
  if (params.get("canardMech") === "1") {
    launch.mechanicalCanard = true;
  }
  if (params.get("blWind") === "1") {
    launch.boundaryLayerWind = true;
  }
  if (params.get("strikes") === "1") {
    launch.airframeStrikes = true;
  }
  if (params.get("realEng") === "1") {
    launch.realisticEngine = true;
  }
  if (params.get("addedMass") === "1") {
    launch.addedMass = true;
  }
  return launch;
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

/**
 * Fly the 1903 launch for its first second, all of it on the rail, and say what is wrong with the engine that did
 * it; null when it works. Throws what the engine throws.
 */
export function engineFault(
  Aircraft: new (scenario: 0, headwindMps: number) => Pick<
    import("../wasm-pkg/fs_flyer_wasm.js").FlyerDynamicAircraft,
    "advance" | "snapshot_into" | "free"
  >,
): string | null {
  const sim = new Aircraft(SCENARIO.kittyHawkDec17, SCENARIO_INFO.kittyHawkDec17.headwindMps);
  try {
    sim.advance(STEP_S, Math.round(1 / STEP_S));
    const words = new Float64Array(SNAPSHOT_F64S);
    sim.snapshot_into(words);
    const s = decodeSnapshot(words);
    if (Math.abs(s.timeS - 1) > 1e-9) return `its first second lasted ${s.timeS} s`;
    if (!s.onRail || s.posNed[0] < 0.1 || s.posNed[0] > 3) return `after one second it is at ${s.posNed[0]} m`;
    if (Math.abs(s.ledgerResidual) > 1e-6) return `its energy account is off by ${s.ledgerResidual} J`;
    return null;
  } finally {
    sim.free();
  }
}

/** How long the machine stays down before its pilot shuts the engine off [s]: longer than a skip over the sand. */
export const ENGINE_OFF_AFTER_S = 1;

/**
 * The pilot's hand on the engine: full power until the machine has been on its skids for `ENGINE_OFF_AFTER_S`
 * without leaving them, then none for the rest of the run. Left running, the propellers push it along the sand
 * for as long as anyone watches. Call it with every snapshot; it returns the throttle for the next step.
 */
export function pilotThrottle(): (words: ArrayLike<number>) => number {
  let downSinceS: number | null = null;
  let throttle = 1;
  return (words) => {
    const timeS = words[K.timeS] as number;
    if (OUTCOMES[words[K.outcome] as number] !== "on-skids") downSinceS = null;
    else downSinceS ??= timeS;
    if (downSinceS !== null && timeS - downSinceS >= ENGINE_OFF_AFTER_S) throttle = 0;
    return throttle;
  };
}

/** Messages main thread -> worker. */
export type EngineRequest =
  | {
      type: "start";
      runId: number;
      scenario: number;
      headwindMps: number;
      assist: boolean;
      gustSeed: bigint | null;
      design: Design;
      slipstream?: SlipstreamMode;
      throttle?: number;
      mechanicalCanard?: boolean;
      boundaryLayerWind?: boolean;
      airframeStrikes?: boolean;
      realisticEngine?: boolean;
      addedMass?: boolean;
      wasmPreference?: WasmPreference;
      /** The inputs of a recorded flight, one a step: the engine takes these and not the pilot's. Past their end the last one holds. */
      script: StepInput[] | null;
    }
  | ({ type: "input" } & PilotInput)
  | { type: "assist"; on: boolean }
  | { type: "throttle"; value: number }
  | { type: "leverReleased"; released: boolean }
  | { type: "engineCutout"; cut: boolean }
  | { type: "pause"; on: boolean };

/** Messages worker -> main thread. The snapshot's `words` and the record of its `air` ride along, transferred. */
export type EngineReply =
  | {
      type: "ready";
      scenario: number;
      stepS: number;
      cardJson: string;
      trimCanardRad: number;
      engine: string;
      wasmVariant?: WasmVariant;
      canardHingeNm?: number;
      canardPilotN?: number;
      leverReleased?: boolean;
      impactSummary?: string;
      impactBladeStruck?: boolean;
    }
  /** One accepted step, with the input it was taken on. */
  | {
      type: "frame";
      stepMs: number;
      input: StepInput;
      canardHingeNm?: number;
      canardPilotN?: number;
      leverReleased?: boolean;
      impactSummary?: string;
      impactBladeStruck?: boolean;
    }
  /** The step the engine refused, with the input it was given. */
  | { type: "refusal"; message: string; input: StepInput }
  /** The engine would not build the aircraft: why. Another design can still fly. */
  | { type: "unflyable"; message: string }
  | { type: "fatal"; message: string };

/** Run identity travels with every reply, including refusals and queued first frames. */
export type EngineMessage = EngineReply & { runId: number; words?: Float64Array; air?: Float64Array };
