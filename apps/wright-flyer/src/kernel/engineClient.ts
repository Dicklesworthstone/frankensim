// Engine client: the page's handle on the engine Worker. It decodes each frame
// and keeps the facts of the run so far, all of them read off engine snapshots;
// it computes nothing physical itself.

import type { FlightRecord } from "../flightRecord.ts";
import { deepestPart, type Outline, outlineOf } from "../flightView.ts";
import { type FlightSnapshot, type EngineMessage, type EngineRequest, decodeSnapshot, type Launch, type Outcome, type PilotInput, SNAPSHOT_F64S, type StepInput } from "./protocol.ts";
import { type ScenarioKey, SCENARIO } from "./protocol.ts";
import { parseWasmPreference, type WasmVariant } from "./wasmVariant.ts";

/** What the run has shown so far, read off the engine's snapshots. */
export interface RunFacts {
  /** Largest lift on the launch rail [N] and the airspeed and time it left the rail. */
  peakLiftOnRailN: number;
  peakThrustOnRailN: number;
  railExitAirspeedMps: number;
  /** Time the aircraft left the rail [s]; null while it is on the rail and for a launch that never used one. */
  railExitTimeS: number | null;
  /** Largest altitude [m] and the largest sink rate [m/s] in the air. */
  peakAltitudeM: number;
  peakSinkRateMps: number;
  /** First skid contact with the sand, with the sink rate of the last frame before contact [m/s]. */
  touchdown: { timeS: number; sinkRateMps: number; xM: number } | null;
  /** Farthest point downrange [m]. */
  farthestM: number;
  /** Whether, off the rail and off the sand, the lift ever carried the aircraft's weight: flight, by two of the engine's own numbers. */
  sustainedFlight: boolean;
  /** Largest lift while off the rail and off the sand [N]. */
  peakLiftAirborneN: number;
  /** Largest angle of attack, either way, while off the rail and off the sand [rad]. */
  peakAlphaAirborneRad: number;
  /** Largest speed through the air [m/s]. */
  peakAirspeedMps: number;
  last: FlightSnapshot | null;
  /** The engine's sentence on the first part other than the skids to touch the sand, when the launch counts such strikes. */
  strike: string | null;
  /** How the run ended, when it has. */
  ended:
    | { outcome: Outcome; timeS: number }
    | { refusal: string; timeS: number }
    | { outOfSite: true; timeS: number }
    | { blownBack: true; timeS: number }
    | { struck: string; timeS: number }
    | null;
}

export function emptyFacts(): RunFacts {
  return {
    peakLiftOnRailN: 0,
    peakThrustOnRailN: 0,
    railExitAirspeedMps: 0,
    railExitTimeS: null,
    peakAltitudeM: 0,
    peakSinkRateMps: 0,
    touchdown: null,
    farthestM: 0,
    sustainedFlight: false,
    peakLiftAirborneN: 0,
    peakAlphaAirborneRad: 0,
    peakAirspeedMps: 0,
    last: null,
    strike: null,
    ended: null,
  };
}

export interface CardInfo {
  massKg: number;
  ixxKgM2: number;
  iyyKgM2: number;
  izzKgM2: number;
  rhoKgM3: number;
  railLengthM: number;
  railCgHeightM: number;
  canardStopRad: number;
  catapult: boolean;
  /** Null when an older engine card omits its ground-effect switch. */
  groundEffect: boolean | null;
  /** Angle of attack where the wing sections' attached flow begins to give way [rad]. Null when an older engine card omits it. */
  stallStartRad: number | null;
  /** The pitch assist: elevator it adds per radian the nose is off and per radian a second it turns, and the most it adds [rad]. Null when an older engine card omits it. */
  assist: { perRad: number; perRadS: number; mostRad: number } | null;
}

export interface ReadyInfo {
  scenario: ScenarioKey;
  stepS: number;
  card: CardInfo;
  trimCanardRad: number;
  first: FlightSnapshot;
  wasmVariant?: WasmVariant;
}

export interface LinkageProbes {
  canardHingeNm?: number;
  canardPilotN?: number;
  leverReleased?: boolean;
  impactSummary?: string;
  impactBladeStruck?: boolean;
}

export interface EngineEvents {
  onReady(info: ReadyInfo): void;
  /** One accepted step, with the input it was taken on. */
  onSnapshot(snapshot: FlightSnapshot, facts: RunFacts, stepMs: number, input: StepInput, linkage?: LinkageProbes): void;
  /** The flight is over: at rest, refused by the engine, in the sand, or past the ground the page covers (`record.facts.ended`). */
  onEnd(record: FlightRecord): void;
  onFatal(message: string): void;
  /** The engine will not fly this launch's aircraft, and says why. Another one can still be started. */
  onUnflyable(message: string): void;
}

const SCENARIO_KEYS = Object.keys(SCENARIO) as ScenarioKey[];

/**
 * The edge of the ground the diorama covers [m]: downrange from the rail head,
 * back behind it, to either side, and up. Past it the page stops the run and says
 * so. A display limit: the model itself has no range.
 */
export const OUT_OF_SITE_M = { downrange: 1500, back: 300, lateral: 800, up: 300 } as const;

/** True once the aircraft has left the ground the diorama covers. */
export function outOfSite(s: FlightSnapshot): boolean {
  return (
    s.posNed[0] > OUT_OF_SITE_M.downrange ||
    s.posNed[0] < -OUT_OF_SITE_M.back ||
    Math.abs(s.posNed[1]) > OUT_OF_SITE_M.lateral ||
    -s.posNed[2] > OUT_OF_SITE_M.up
  );
}

/**
 * How far back from its starting place the machine may roll on its truck before the page ends the run [m]. A limit of
 * the page: the engine's rail has no beginning. A gust can push a launch at full throttle back and let it fly after
 * all, by up to 12.5 m in 200 launches hands off (21 to 35 mph, 40 gust seeds).
 */
export const RAIL_BACK_M = 20;

/** True once the wind has pushed the machine, still on its truck, that far back. */
export function blownBack(s: FlightSnapshot): boolean {
  return s.onRail && s.posNed[0] < -RAIL_BACK_M;
}

/**
 * How deep a part other than the skids may be in the sand before the page ends the run [m]. The engine pushes back on
 * the skids only, so past a graze the rest of the motion would be wrong.
 */
export const STRUCK_DEPTH_M = 0.5;

/** The part of the aircraft that has gone into the sand, or null. */
export function struckPart(s: FlightSnapshot, outline: Outline): string | null {
  const deepest = deepestPart(s, outline);
  return deepest !== null && deepest.depthM > STRUCK_DEPTH_M ? deepest.part : null;
}

/** Parse the engine's card JSON; unknown numbers fail loudly. */
export function parseCard(json: string): CardInfo {
  const raw = JSON.parse(json) as Record<string, unknown>;
  const num = (key: string, from: Record<string, unknown> = raw): number => {
    const value = from[key];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new RangeError(`card field ${key} is not a finite number: ${String(value)}`);
    }
    return value;
  };
  const numeric = {
    massKg: num("mass_kg"),
    ixxKgM2: num("ixx_kg_m2"),
    iyyKgM2: num("iyy_kg_m2"),
    izzKgM2: num("izz_kg_m2"),
    rhoKgM3: num("rho_kg_m3"),
    railLengthM: num("rail_length_m"),
    railCgHeightM: num("rail_cg_height_m"),
    canardStopRad: num("canard_stop_rad"),
  };
  const catapult = raw.catapult;
  if (typeof catapult !== "boolean") {
    throw new RangeError("card field catapult is not a boolean");
  }
  const groundEffect = raw.ground_effect;
  if (groundEffect !== undefined && typeof groundEffect !== "boolean") {
    throw new RangeError("card field ground_effect is not a boolean");
  }
  const stallStartRad = raw.stall_start_rad === undefined ? null : num("stall_start_rad");
  const gains = raw.assist as Record<string, unknown> | undefined;
  const assist =
    gains === undefined ? null : { perRad: num("per_rad", gains), perRadS: num("per_rad_s", gains), mostRad: num("most_rad", gains) };
  return { ...numeric, catapult, groundEffect: groundEffect ?? null, stallStartRad, assist };
}

/**
 * A receipt of every snapshot the engine sent, word for word: two 32-bit hashes over the bits
 * of every word. The same launch on the same engine gives the same digest on every device and
 * every run, so two boots can be compared, and launches that differ in anything do not.
 */
export class SnapshotDigest {
  private a = 0x811c9dc5;
  private b = 0x9e3779b9;
  private count = 0;

  /** Fold one snapshot in by its bits: two words that print alike and differ in a low bit still part ways here. */
  add(words: Float64Array): void {
    const bits = new Uint32Array(words.buffer, words.byteOffset, words.byteLength >>> 2);
    for (let i = 0; i < bits.length; i += 1) {
      const v = bits[i]!;
      this.a = Math.imul(this.a ^ v, 0x01000193) >>> 0;
      this.b = (Math.imul(this.b ^ v, 0x85ebca6b) + Math.imul(this.a, 0xc2b2ae35)) >>> 0;
    }
    this.count += words.length;
  }

  /** The two hashes as sixteen hex digits. */
  get hex(): string {
    return this.a.toString(16).padStart(8, "0") + this.b.toString(16).padStart(8, "0");
  }

  /** Words folded in so far: `SNAPSHOT_F64S` a snapshot. */
  get words(): number {
    return this.count;
  }
}

/** Fold one more accepted snapshot into the run's facts. */
export function accumulate(facts: RunFacts, s: FlightSnapshot): RunFacts {
  const sinkRate = s.velNed[2];
  const wasRailReleased = facts.last?.railReleased ?? true;
  const next: RunFacts = {
    ...facts,
    last: s,
    peakAltitudeM: Math.max(facts.peakAltitudeM, -s.posNed[2]),
    peakSinkRateMps: Math.max(facts.peakSinkRateMps, sinkRate),
    farthestM: Math.max(facts.farthestM, s.posNed[0]),
    peakLiftAirborneN:
      s.outcome === "airborne" ? Math.max(facts.peakLiftAirborneN, s.lift) : facts.peakLiftAirborneN,
    peakAlphaAirborneRad:
      s.outcome === "airborne" ? Math.max(facts.peakAlphaAirborneRad, Math.abs(s.alpha)) : facts.peakAlphaAirborneRad,
    peakAirspeedMps: Math.max(facts.peakAirspeedMps, s.airspeed),
    sustainedFlight: facts.sustainedFlight || (s.outcome === "airborne" && s.lift >= s.weight),
    ended: null,
  };
  if (s.onRail) {
    next.peakLiftOnRailN = Math.max(facts.peakLiftOnRailN, s.lift);
    next.peakThrustOnRailN = Math.max(facts.peakThrustOnRailN, s.thrust);
    next.railExitAirspeedMps = s.airspeed;
  } else if (s.railReleased && facts.railExitTimeS === null && !wasRailReleased) {
    // Recorded when railReleased flips false -> true, even if the skids lifted smoothly
    // off the rail (onRail = false) a few frames before clearing the launch truck.
    // A launch that starts in the air already has railReleased = true on its first
    // snapshot, so it never reports a rail exit.
    next.railExitTimeS = s.timeS;
  }
  if (s.skidInContact && facts.touchdown === null) {
    // The engine cuts its step at the first touch: the frame before contact
    // still carries the arrival velocity, while this one is already damped by the sand.
    next.touchdown = { timeS: s.timeS, sinkRateMps: facts.last?.velNed[2] ?? sinkRate, xM: s.posNed[0] };
  }
  if (s.outcome === "stopped") {
    next.ended = { outcome: "stopped", timeS: s.timeS };
  }
  return next;
}

export class EngineClient {
  private worker: Worker;
  private events: EngineEvents;
  private facts: RunFacts = emptyFacts();
  /** True once the worker is gone for good: every later start fails at once. */
  private dead = false;
  private runId = 0;
  private phase: "idle" | "starting" | "running" = "idle";
  /** The flight's receipt so far, from the first snapshot on. */
  private digest = new SnapshotDigest();
  private launch: Launch | null = null;
  private outline: Outline = {};
  /** The flight so far, from `ready` on. */
  private record: FlightRecord | null = null;

  constructor(events: EngineEvents) {
    this.events = events;
    this.worker = new Worker(new URL("./engineWorker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<EngineMessage>) => {
      try {
        this.receive(event.data);
      } catch (err) {
        // A frame the page cannot read would otherwise throw 30 times a second while the HUD stands still.
        this.fail(`The engine sent something this page could not read: ${err instanceof Error ? err.message : String(err)}`);
      }
    };
    this.worker.onerror = (event) => {
      this.fail(`The engine worker stopped: ${event.message || "unknown error"}`);
    };
  }

  /** The worker can run no more: release it and say so once. */
  private fail(message: string): void {
    if (this.dead) {
      return;
    }
    this.dead = true;
    this.worker.terminate();
    this.events.onFatal(message);
  }

  /** Close the flight's record and hand it over. Frames still on their way belong to no flight. */
  private end(): void {
    this.phase = "idle";
    const record = this.record;
    if (record !== null) {
      this.worker.postMessage({ type: "pause", on: true } satisfies EngineRequest);
      this.events.onEnd({ ...record, facts: this.facts, digest: this.digest.hex });
    }
  }

  private receive(msg: EngineMessage): void {
    if (this.dead || msg.runId !== this.runId || this.phase === "idle") {
      return;
    }
    switch (msg.type) {
      case "fatal":
        // The worker is still alive (a start can be refused for one condition and
        // succeed for another), so only the page gives up here.
        this.phase = "idle";
        this.events.onFatal(msg.message);
        return;
      case "unflyable":
        this.phase = "idle";
        this.events.onUnflyable(msg.message);
        return;
      case "refusal":
        if (this.phase !== "running") {
          return;
        }
        this.record?.inputs.push(msg.input);
        this.facts = { ...this.facts, ended: { refusal: msg.message, timeS: this.facts.last?.timeS ?? 0 } };
        this.end();
        return;
      case "ready": {
        if (this.phase !== "starting") {
          return;
        }
        if (msg.words === undefined || msg.air === undefined) {
          this.fail("The engine sent a ready message without a first frame.");
          return;
        }
        const scenario = SCENARIO_KEYS[msg.scenario];
        if (scenario === undefined || this.launch === null) {
          this.fail(`The engine reported an unknown scenario ${msg.scenario}.`);
          return;
        }
        // Both are read before anything is kept, so a bad card leaves the run's facts untouched.
        const first = decodeSnapshot(msg.words);
        const card = parseCard(msg.cardJson);
        this.digest.add(msg.words);
        this.facts = accumulate(emptyFacts(), first);
        this.phase = "running";
        this.record = {
          launch: this.launch,
          engine: msg.engine,
          stepS: msg.stepS,
          card,
          trimCanardRad: msg.trimCanardRad,
          snapshots: [first],
          air: [msg.air],
          inputs: [],
          facts: this.facts,
          digest: this.digest.hex,
        };
        this.events.onReady({
          scenario,
          stepS: msg.stepS,
          card,
          trimCanardRad: msg.trimCanardRad,
          first,
          wasmVariant: msg.wasmVariant,
        });
        return;
      }
      case "frame": {
        if (this.phase !== "running") {
          return;
        }
        if (msg.words === undefined || msg.air === undefined) {
          this.fail("The engine sent a frame without its snapshot.");
          return;
        }
        const snapshot = decodeSnapshot(msg.words);
        this.digest.add(msg.words);
        this.facts = accumulate(this.facts, snapshot);
        if (msg.impactSummary?.startsWith("First strike")) {
          this.facts = { ...this.facts, strike: msg.impactSummary.replaceAll("N*m", "N·m") };
        }
        if (this.facts.ended === null) {
          if (this.launch?.airframeStrikes) {
            if (msg.impactBladeStruck) {
              this.facts = { ...this.facts, ended: { struck: "propeller", timeS: snapshot.timeS } };
            }
          } else {
            const struck = struckPart(snapshot, this.outline);
            if (struck !== null) {
              this.facts = { ...this.facts, ended: { struck, timeS: snapshot.timeS } };
            }
          }
          if (this.facts.ended === null && blownBack(snapshot)) {
            this.facts = { ...this.facts, ended: { blownBack: true, timeS: snapshot.timeS } };
          } else if (this.facts.ended === null && outOfSite(snapshot)) {
            this.facts = { ...this.facts, ended: { outOfSite: true, timeS: snapshot.timeS } };
          }
        }
        this.record?.snapshots.push(snapshot);
        this.record?.air.push(msg.air);
        this.record?.inputs.push(msg.input);
        this.events.onSnapshot(snapshot, this.facts, msg.stepMs, msg.input, {
          canardHingeNm: msg.canardHingeNm,
          canardPilotN: msg.canardPilotN,
          leverReleased: msg.leverReleased,
          impactSummary: msg.impactSummary,
          impactBladeStruck: msg.impactBladeStruck,
        });
        if (this.facts.ended !== null) {
          this.end();
        }
        return;
      }
      default:
        return;
    }
  }

  /**
   * Build the aircraft and start stepping. Any run in progress is dropped, with its frames still in flight.
   * With a `script` the engine takes those recorded inputs and not the pilot's.
   */
  start(launch: Launch, script: StepInput[] | null = null): void {
    if (this.dead) {
      this.events.onFatal("The engine stopped earlier on this page. Reload the page to fly again.");
      return;
    }
    this.facts = emptyFacts();
    this.digest = new SnapshotDigest();
    this.launch = launch;
    this.outline = outlineOf(launch.design);
    this.record = null;
    this.runId += 1;
    this.phase = "starting";
    const {
      scenario,
      headwindMps,
      assist,
      gustSeed,
      design,
      slipstream,
      throttle,
      mechanicalCanard,
      boundaryLayerWind,
      airframeStrikes,
      realisticEngine,
      addedMass,
    } = launch;
    const wasmPreference =
      typeof window !== "undefined" ? parseWasmPreference(window.location.search) : "auto";
    this.worker.postMessage({
      type: "start",
      runId: this.runId,
      scenario: SCENARIO[scenario],
      headwindMps,
      assist,
      gustSeed,
      design,
      slipstream,
      throttle,
      mechanicalCanard,
      boundaryLayerWind,
      airframeStrikes,
      realisticEngine,
      addedMass,
      wasmPreference,
      script,
    } satisfies EngineRequest);
  }

  /** The flight so far, or null before its first state. Its lists grow with every step; its facts and its receipt are whole only at its end. */
  flight(): FlightRecord | null {
    return this.record;
  }

  /** The receipt of every snapshot so far this flight (see `SnapshotDigest`). */
  receipt(): string {
    return this.digest.hex;
  }

  /** Snapshots so far this flight: one with `ready`, then one a step. */
  snapshotCount(): number {
    return this.digest.words / SNAPSHOT_F64S;
  }

  /** The pilot's controls, applied from the next engine step. */
  input({ canard, warp }: PilotInput): void {
    this.worker.postMessage({ type: "input", canard, warp } satisfies EngineRequest);
  }

  setAssist(on: boolean): void {
    this.worker.postMessage({ type: "assist", on });
  }

  setThrottle(value: number): void {
    this.worker.postMessage({ type: "throttle", value } satisfies EngineRequest);
  }

  setLeverReleased(released: boolean): void {
    this.worker.postMessage({ type: "leverReleased", released } satisfies EngineRequest);
  }

  setEngineCutout(cut: boolean): void {
    this.worker.postMessage({ type: "engineCutout", cut } satisfies EngineRequest);
  }

  setPaused(on: boolean): void {
    this.worker.postMessage({ type: "pause", on });
  }

  dispose(): void {
    this.dead = true;
    this.worker.terminate();
  }
}
