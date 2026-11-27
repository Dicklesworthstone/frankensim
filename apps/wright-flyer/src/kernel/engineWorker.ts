// The engine Worker. It builds the kernel-composed 6-DOF Wright Flyer in wasm,
// steps it at a fixed rate and posts every accepted state to the page. It is the
// only place the page touches the engine; the page sets inputs and reads probes.
//
// wasm pkg: built by `npm run wasm` into src/wasm-pkg (gitignored, a derived
// artifact: crates/fs-flyer-wasm is the source of truth).

// The package is imported as a namespace: a stale build that lacks an export is
// then reported below, instead of failing this whole module before it runs.
import init, * as pkg from "../wasm-pkg/fs_flyer_wasm.js";
import type { FlyerDynamicAircraft, FlyerScenario } from "../wasm-pkg/fs_flyer_wasm.js";
import { type EngineReply, type EngineRequest, SNAPSHOT_F64S, STEP_S } from "./protocol.ts";

interface StartMessage {
  type: "start";
  scenario: number;
  headwindMps: number;
  assist: boolean;
}
type EngineFrame = EngineReply & { words?: Float64Array };
type AircraftCtor = new (scenario: FlyerScenario, headwindMps: number) => FlyerDynamicAircraft;

const AIRCRAFT_METHODS: readonly (keyof FlyerDynamicAircraft)[] = [
  "advance",
  "snapshot_into",
  "set_controls",
  "set_assist",
  "card_json",
];

function post(reply: EngineReply, words?: Float64Array): void {
  const message: EngineFrame = words === undefined ? reply : { ...reply, words };
  (self as unknown as Worker).postMessage(message, words === undefined ? [] : [words.buffer]);
}

/** The aircraft class the page drives, or what the loaded package lacks. */
function aircraftClass(): AircraftCtor | string {
  const ctor = (pkg as unknown as Record<string, unknown>).FlyerDynamicAircraft;
  if (typeof ctor !== "function") {
    return `no FlyerDynamicAircraft (it exports ${Object.keys(pkg).join(", ") || "nothing"})`;
  }
  const proto = ctor.prototype as Partial<Record<string, unknown>>;
  const missing = AIRCRAFT_METHODS.filter((name) => typeof proto[name] !== "function");
  if (Object.getOwnPropertyDescriptor(ctor.prototype, "trim_canard_rad") === undefined) {
    missing.push("trim_canard_rad");
  }
  return missing.length === 0 ? (ctor as AircraftCtor) : `a FlyerDynamicAircraft without ${missing.join(", ")}`;
}

let aircraft: FlyerDynamicAircraft | null = null;
let canardOffsetRad = 0;
let warpRad = 0;
let windX = 0;
let windY = 0;
let windZ = 0;
let timer: number | null = null;
let paused = false;
/** Smoothed wall time of one engine step [ms]; starts at the measured V8 figure. */
let stepMs = 35;
/** Counts the starts requested. A start still waiting for the wasm package is dropped when a newer one arrives. */
let generation = 0;
/** The package load, shared by every start: `init` does not join concurrent calls. Null again after a failure, so a later start can retry. */
let wasmReady: Promise<unknown> | null = null;
/** Pause and assist requests that arrive while an aircraft is being built; applied when it exists. */
let pendingPause: boolean | null = null;
let pendingAssist: boolean | null = null;

function stop(): void {
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
  aircraft?.free();
  aircraft = null;
}

/** Arm the step loop if it is not armed and there is an aircraft to step. */
function schedule(delayMs: number): void {
  if (timer === null && aircraft !== null) {
    timer = setTimeout(loop, delayMs);
  }
}

/** One engine step and one posted frame, then the next step as soon as real time allows. */
function loop(): void {
  timer = null;
  const sim = aircraft;
  if (sim === null || paused) {
    return;
  }
  const t0 = performance.now();
  try {
    sim.set_controls(canardOffsetRad, warpRad, 1.0, windX, windY, windZ);
    sim.advance(STEP_S, 1);
  } catch (err) {
    // A step the kernel refused ends the run; the page keeps the last accepted frame.
    stop();
    post({ type: "refusal", message: err instanceof Error ? err.message : String(err) });
    return;
  }
  const words = new Float64Array(SNAPSHOT_F64S);
  try {
    sim.snapshot_into(words);
  } catch (err) {
    stop();
    post({ type: "fatal", message: err instanceof Error ? err.message : String(err) });
    return;
  }
  stepMs = 0.9 * stepMs + 0.1 * (performance.now() - t0);
  post({ type: "frame", stepMs }, words);
  // Real time while the engine keeps up; as fast as it can otherwise (the page
  // shows the rate it actually achieved). A paused run is not rescheduled: it
  // rests until `pause(false)` arms it again.
  schedule(Math.max(0, STEP_S * 1000 - stepMs));
}

function setPaused(on: boolean): void {
  if (aircraft === null) {
    pendingPause = on;
    return;
  }
  paused = on;
  if (on) {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  } else {
    schedule(0);
  }
}

const SCENARIOS: readonly number[] = [0, 1, 2];

async function start(msg: StartMessage): Promise<void> {
  const gen = ++generation;
  stop();
  // From here every message is for the new run, and the new aircraft opens with neutral controls.
  canardOffsetRad = 0;
  warpRad = 0;
  pendingPause = null;
  pendingAssist = null;
  paused = false;
  try {
    if (wasmReady === null) {
      wasmReady = init().catch((err: unknown) => {
        wasmReady = null;
        throw err;
      });
    }
    await wasmReady;
    // A newer start came in while the package loaded: this one builds nothing.
    if (gen !== generation) {
      return;
    }
    const found = aircraftClass();
    if (typeof found !== "function") {
      post({ type: "fatal", message: `The wasm package is stale: ${found}. Run npm run wasm.` });
      return;
    }
    if (!SCENARIOS.includes(msg.scenario)) {
      post({ type: "fatal", message: `Unknown launch scenario ${msg.scenario}.` });
      return;
    }
    const sim = new found(msg.scenario as FlyerScenario, msg.headwindMps);
    sim.set_assist(pendingAssist ?? msg.assist);
    windX = -msg.headwindMps;
    windY = 0;
    windZ = 0;
    aircraft = sim;
    paused = pendingPause ?? false;
    const words = new Float64Array(SNAPSHOT_F64S);
    sim.snapshot_into(words);
    post(
      {
        type: "ready",
        scenario: msg.scenario,
        stepS: STEP_S,
        cardJson: sim.card_json(),
        trimCanardRad: sim.trim_canard_rad,
      },
      words,
    );
    schedule(0);
  } catch (err) {
    if (gen !== generation) {
      return;
    }
    stop();
    post({ type: "fatal", message: err instanceof Error ? err.message : String(err) });
  }
}

self.addEventListener("message", (event: MessageEvent<EngineRequest>) => {
  const msg = event.data;
  switch (msg.type) {
    case "start":
      void start(msg);
      return;
    case "input":
      canardOffsetRad = msg.canardOffsetRad;
      warpRad = msg.warpRad;
      return;
    case "assist":
      if (aircraft === null) {
        pendingAssist = msg.on;
      } else {
        aircraft.set_assist(msg.on);
      }
      return;
    case "pause":
      setPaused(msg.on);
      return;
    default:
      return;
  }
});

self.addEventListener("unhandledrejection", (event) => {
  post({ type: "fatal", message: `Unhandled rejection in the engine worker: ${String(event.reason)}` });
});
