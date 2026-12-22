// Engine client: the page's handle on the engine Worker. It decodes each frame
// and keeps the facts of the run so far, all of them read off engine snapshots;
// it computes nothing physical itself.

import { type FlightSnapshot, type EngineMessage, type EngineRequest, decodeSnapshot, type Outcome, SNAPSHOT_F64S } from "./protocol.ts";
import { type ScenarioKey, SCENARIO } from "./protocol.ts";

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
  last: FlightSnapshot | null;
  /** How the run ended, when it has. */
  ended:
    | { outcome: Outcome; timeS: number }
    | { refusal: string; timeS: number }
    | { outOfSite: true; timeS: number }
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
    last: null,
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
}

export interface ReadyInfo {
  scenario: ScenarioKey;
  stepS: number;
  card: CardInfo;
  trimCanardRad: number;
  first: FlightSnapshot;
}

export interface EngineEvents {
  onReady(info: ReadyInfo): void;
  onSnapshot(snapshot: FlightSnapshot, facts: RunFacts, stepMs: number): void;
  onRefusal(message: string, facts: RunFacts): void;
  onFatal(message: string): void;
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
/** Parse the engine's card JSON; unknown numbers fail loudly. */
export function parseCard(json: string): CardInfo {
  const raw = JSON.parse(json) as Record<string, unknown>;
  const num = (key: string): number => {
    const value = raw[key];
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
  return { ...numeric, catapult, groundEffect: groundEffect ?? null, stallStartRad };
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
      case "refusal":
        if (this.phase !== "running") {
          return;
        }
        this.phase = "idle";
        this.facts = { ...this.facts, ended: { refusal: msg.message, timeS: this.facts.last?.timeS ?? 0 } };
        this.events.onRefusal(msg.message, this.facts);
        return;
      case "ready": {
        if (this.phase !== "starting") {
          return;
        }
        if (msg.words === undefined) {
          this.fail("The engine sent a ready message without a first frame.");
          return;
        }
        const scenario = SCENARIO_KEYS[msg.scenario];
        if (scenario === undefined) {
          this.fail(`The engine reported an unknown scenario ${msg.scenario}.`);
          return;
        }
        // Both are read before anything is kept, so a bad card leaves the run's facts untouched.
        const first = decodeSnapshot(msg.words);
        const card = parseCard(msg.cardJson);
        this.digest.add(msg.words);
        this.facts = accumulate(emptyFacts(), first);
        this.phase = "running";
        this.events.onReady({ scenario, stepS: msg.stepS, card, trimCanardRad: msg.trimCanardRad, first });
        return;
      }
      case "frame": {
        if (this.phase !== "running") {
          return;
        }
        if (msg.words === undefined) {
          this.fail("The engine sent a frame without its snapshot.");
          return;
        }
        const snapshot = decodeSnapshot(msg.words);
        this.digest.add(msg.words);
        this.facts = accumulate(this.facts, snapshot);
        this.events.onSnapshot(snapshot, this.facts, msg.stepMs);
        return;
      }
      default:
        return;
    }
  }

  /** Build the aircraft and start stepping. Any run in progress is dropped, with its frames still in flight. */
  start(scenario: ScenarioKey, headwindMps: number, assist: boolean, gustSeed: bigint | null = null): void {
    if (this.dead) {
      this.events.onFatal("The engine stopped earlier on this page. Reload the page to fly again.");
      return;
    }
    this.facts = emptyFacts();
    this.digest = new SnapshotDigest();
    this.runId += 1;
    this.phase = "starting";
    this.worker.postMessage({ type: "start", runId: this.runId, scenario: SCENARIO[scenario], headwindMps, assist, gustSeed } satisfies EngineRequest);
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
  input(canardOffsetRad: number, warpRad: number): void {
    this.worker.postMessage({ type: "input", canardOffsetRad, warpRad });
  }

  setAssist(on: boolean): void {
    this.worker.postMessage({ type: "assist", on });
  }

  setPaused(on: boolean): void {
    this.worker.postMessage({ type: "pause", on });
  }

  dispose(): void {
    this.dead = true;
    this.worker.terminate();
  }
}
