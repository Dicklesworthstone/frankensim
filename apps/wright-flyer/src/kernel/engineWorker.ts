// The engine Worker. It builds the kernel-composed 6-DOF Wright Flyer in wasm,
// steps it at a fixed rate and posts every accepted state to the page. It is the
// only place the page touches the engine; the page sets inputs and reads probes.
//
// wasm pkg: built by `npm run wasm` into src/wasm-pkg (gitignored, a derived
// artifact: crates/fs-flyer-wasm is the source of truth).

// The package is imported as a namespace: a stale build that lacks an export is
// then reported below, instead of failing this whole module before it runs.
import init, * as pkg from "../wasm-pkg/fs_flyer_wasm.js";
import type { FlyerDynamicAircraft, FlyerScenario, FlyerSlipstreamCoupling } from "../wasm-pkg/fs_flyer_wasm.js";
import { DESIGN_1903, designValues } from "../design.ts";
import { loadFlyerWasmBytes, type WasmPreference, type WasmVariant } from "./wasmVariant.ts";
import {
  configureGusts,
  controlAngles,
  engineFault,
  type EngineMessage,
  type EngineReply,
  type EngineRequest,
  engineVersion,
  K,
  pilotThrottle,
  SLIPSTREAM_MODE,
  type SlipstreamMode,
  SNAPSHOT_F64S,
  STEP_S,
  type StepInput,
} from "./protocol.ts";
type AircraftCtor = Pick<typeof FlyerDynamicAircraft, "with_design"> & {
  with_options?: (
    scenario: FlyerScenario,
    headwindMps: number,
    design: Float64Array,
    coupling: FlyerSlipstreamCoupling,
  ) => FlyerDynamicAircraft;
  with_physics_options?: (
    scenario: FlyerScenario,
    headwindMps: number,
    design: Float64Array,
    coupling: FlyerSlipstreamCoupling,
    airframeStrikes: boolean,
    realisticEngine: boolean,
    prelaunchSettle: boolean,
    addedMass: boolean,
    unsteadyWake: boolean,
  ) => FlyerDynamicAircraft;
} & (new (scenario: FlyerScenario, headwindMps: number) => FlyerDynamicAircraft);

const AIRCRAFT_METHODS: readonly Extract<keyof FlyerDynamicAircraft, string>[] = [
  "advance",
  "snapshot_into",
  "set_controls",
  "set_assist",
  "set_wing_leveler",
  "card_json",
  "air_into",
];

function post(reply: EngineReply, state?: { words: Float64Array; air: Float64Array }): void {
  const message: EngineMessage = { ...reply, runId, ...state };
  (self as unknown as Worker).postMessage(message, state === undefined ? [] : [state.words.buffer, state.air.buffer]);
}

/** The state the aircraft is in, and what it says about the air. */
function read(sim: FlyerDynamicAircraft): { words: Float64Array; air: Float64Array } {
  const words = new Float64Array(SNAPSHOT_F64S);
  sim.snapshot_into(words);
  let air: Float64Array;
  if (activeSlipstream === "reciprocal") {
    air = new Float64Array(sim.air_len);
    sim.air_into(air);
  } else {
    air = new Float64Array(0);
  }
  return { words, air };
}

function linkageProbes(sim: FlyerDynamicAircraft, lever: boolean): {
  canardHingeNm?: number;
  canardPilotN?: number;
  leverReleased?: boolean;
  impactSummary?: string;
  impactBladeStruck?: boolean;
} {
  const anySim = sim as unknown as Partial<{
    canard_hinge_moment_nm: number;
    canard_pilot_force_n: number;
    lever_released: boolean;
    impact_summary: () => string;
    impact_blade_struck: boolean;
  }>;
  const out: {
    canardHingeNm?: number;
    canardPilotN?: number;
    leverReleased?: boolean;
    impactSummary?: string;
    impactBladeStruck?: boolean;
  } = {};
  if (typeof anySim.canard_hinge_moment_nm === "number") {
    out.canardHingeNm = anySim.canard_hinge_moment_nm;
    // Without the elevator on its hinge no lever holds it, and the engine's force on the lever stays at zero.
    if (lever) {
      out.canardPilotN = anySim.canard_pilot_force_n ?? 0;
      out.leverReleased = Boolean(anySim.lever_released);
    }
  }
  if (typeof anySim.impact_summary === "function") {
    const summary = anySim.impact_summary();
    if (summary !== "") {
      out.impactSummary = summary;
      out.impactBladeStruck = Boolean(anySim.impact_blade_struck);
    }
  }
  return out;
}

/** The aircraft class the page drives, or what the loaded package lacks. */
function aircraftClass(): AircraftCtor | string {
  const ctor = (pkg as unknown as Record<string, unknown>).FlyerDynamicAircraft;
  if (typeof ctor !== "function") {
    return `no FlyerDynamicAircraft (it exports ${Object.keys(pkg).join(", ") || "nothing"})`;
  }
  const proto = ctor.prototype as Partial<Record<string, unknown>>;
  const missing: string[] = AIRCRAFT_METHODS.filter((name) => typeof proto[name] !== "function");
  if (Object.getOwnPropertyDescriptor(ctor.prototype, "trim_canard_rad") === undefined) {
    missing.push("trim_canard_rad");
  }
  if (typeof (ctor as unknown as Record<string, unknown>).with_design !== "function") {
    missing.push("with_design");
  }
  return missing.length === 0 ? (ctor as AircraftCtor) : `a FlyerDynamicAircraft without ${missing.join(", ")}`;
}

let aircraft: FlyerDynamicAircraft | null = null;
/** What the pilot's controls and the assist button say now; the next step takes it. */
let pilot: StepInput = { canard: 0, warp: 0, assist: false };
/** The inputs of a recorded flight being flown again, and how many of them are used. */
let script: StepInput[] | null = null;
let scriptAt = 0;
/** The assist as the aircraft was last told. */
let assistOn = false;
/** The assist holds the wings level too: this aircraft has a modern stabilizer. */
let stabilizer = false;
/** Whether a lever holds the elevator through its cable (the hinge of Conditions). */
let lever = false;
/** How far this aircraft's wings can be warped [rad]. */
let warpStopRad = DESIGN_1903.warpStopRad;
let userThrottle = 1;
let throttle = 1;
let nextThrottle = pilotThrottle();
let activeSlipstream: SlipstreamMode = "reciprocal";
let windX = 0;
let windY = 0;
let windZ = 0;
let timer: number | null = null;
let paused = false;
/** Smoothed wall time of one engine step [ms]; seeded from the first measured step of each run. */
let stepMs = 0;
let stepSamples = 0;
/** Assigned by the page, which can restart before it receives this worker's queued replies. */
let runId = 0;
/** The package load, shared by every start: `init` does not join concurrent calls. Null again after a failure, so a later start can retry. */
let wasmReady: Promise<{ engine: string; variant: WasmVariant }> | null = null;
/** Whether this page's engine has passed `engineFault`; it runs once, before the first aircraft. */
let engineTested = false;
/** A pause that arrives while an aircraft is being built; applied when it exists. */
let pendingPause: boolean | null = null;

async function load(preference: WasmPreference): Promise<{ engine: string; variant: WasmVariant }> {
  const { bytes, variant } = await loadFlyerWasmBytes(preference, {
    plain: new URL("../wasm-pkg/fs_flyer_wasm_bg.wasm", import.meta.url),
    simd: new URL("../wasm-pkg/fs_flyer_wasm_simd_bg.wasm", import.meta.url),
  });
  await init({ module_or_path: bytes });
  return { engine: engineVersion(new Uint8Array(bytes)), variant };
}

function nextInput(): StepInput {
  if (script === null || script.length === 0) {
    return pilot;
  }
  const input = script[Math.min(scriptAt, script.length - 1)]!;
  scriptAt += 1;
  return input;
}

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

function setAssist(sim: FlyerDynamicAircraft, on: boolean): void {
  assistOn = on;
  sim.set_assist(on);
  sim.set_wing_leveler(on && stabilizer);
}

/** One engine step and one posted frame, then the next step as soon as real time allows. */
function loop(): void {
  timer = null;
  const sim = aircraft;
  if (sim === null || paused) {
    return;
  }
  const t0 = performance.now();
  const input = nextInput();
  try {
    if (input.assist !== assistOn) {
      setAssist(sim, input.assist);
    }
    const { canardOffsetRad, warpRad } = controlAngles(input, warpStopRad);
    sim.set_controls(canardOffsetRad, warpRad, throttle * userThrottle, windX, windY, windZ);
    sim.advance(STEP_S, 1);
  } catch (err) {
    // A step the kernel refused ends the run; the page keeps the last accepted frame.
    stop();
    post({ type: "refusal", message: err instanceof Error ? err.message : String(err), input });
    return;
  }
  let state: { words: Float64Array; air: Float64Array };
  try {
    state = read(sim);
  } catch (err) {
    stop();
    post({ type: "fatal", message: err instanceof Error ? err.message : String(err) });
    return;
  }
  const { words } = state;
  throttle = nextThrottle(words);
  const measuredMs = performance.now() - t0;
  stepMs = stepSamples === 0 ? measuredMs : 0.9 * stepMs + 0.1 * measuredMs;
  stepSamples += 1;
  // Read before the words are handed over: a step cut short covers less of the flight, so the next one follows sooner.
  const flownMs = words[K.dtAccepted]! * 1000;
  post({ type: "frame", stepMs, input, ...linkageProbes(sim, lever) }, state);
  // Real time while the engine keeps up; as fast as it can otherwise (the page
  // shows the rate it actually achieved). A paused run is not rescheduled: it
  // rests until `pause(false)` arms it again.
  schedule(Math.max(0, flownMs - stepMs));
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

async function start(msg: Extract<EngineRequest, { type: "start" }>): Promise<void> {
  runId = msg.runId;
  stop();
  // From here every message is for the new run, and the new aircraft opens with neutral controls.
  pilot = { canard: 0, warp: 0, assist: msg.assist };
  script = msg.script;
  scriptAt = 0;
  userThrottle = Math.max(0, Math.min(1, msg.throttle ?? 1));
  throttle = 1;
  nextThrottle = pilotThrottle();
  activeSlipstream = msg.slipstream ?? "reciprocal";
  pendingPause = null;
  paused = false;
  stepMs = 0;
  stepSamples = 0;
  try {
    if (wasmReady === null) {
      const pref = msg.wasmPreference ?? "auto";
      wasmReady = load(pref).catch((err: unknown) => {
        wasmReady = null;
        throw err;
      });
    }
    const { engine, variant: wasmVariant } = await wasmReady;
    // A newer start came in while the package loaded: this one builds nothing.
    if (msg.runId !== runId) {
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
    if (!engineTested) {
      const fault = engineFault(found);
      if (fault !== null) {
        post({ type: "fatal", message: `The flight engine does not work in this browser: ${fault}.` });
        return;
      }
      engineTested = true;
    }
    let sim: FlyerDynamicAircraft;
    try {
      const vals = designValues(msg.design);
      const any2980 = Boolean(msg.airframeStrikes || msg.realisticEngine || msg.addedMass);
      if (any2980 && typeof found.with_physics_options === "function") {
        sim = found.with_physics_options(
          msg.scenario as FlyerScenario,
          msg.headwindMps,
          vals,
          SLIPSTREAM_MODE[activeSlipstream] as FlyerSlipstreamCoupling,
          Boolean(msg.airframeStrikes),
          Boolean(msg.realisticEngine),
          false,
          Boolean(msg.addedMass),
          false,
        );
      } else if (typeof found.with_options === "function") {
        sim = found.with_options(
          msg.scenario as FlyerScenario,
          msg.headwindMps,
          vals,
          SLIPSTREAM_MODE[activeSlipstream] as FlyerSlipstreamCoupling,
        );
      } else {
        sim = found.with_design(msg.scenario as FlyerScenario, msg.headwindMps, vals);
      }
    } catch (err) {
      // The engine returns its refusals as text; anything else is a broken engine.
      if (typeof err !== "string") throw err;
      post({ type: "unflyable", message: err });
      return;
    }
    aircraft = sim;
    warpStopRad = msg.design.warpStopRad;
    if (msg.boundaryLayerWind && typeof sim.set_boundary_layer_wind === "function") {
      sim.set_boundary_layer_wind(
        msg.headwindMps,
        0.003,
        3.0,
        msg.gustSeed !== null,
        msg.gustSeed ?? 0n,
        15.0,
      );
    } else {
      configureGusts(sim, msg.gustSeed, msg.headwindMps);
    }
    if (msg.mechanicalCanard && typeof sim.set_canard_linkage === "function") {
      sim.set_canard_linkage(true, 40.0, 350.0, 2.0, false);
    }
    stabilizer = msg.design.stabilizer;
    lever = msg.mechanicalCanard === true;
    setAssist(sim, script?.[0]?.assist ?? pilot.assist);
    windX = -msg.headwindMps;
    windY = 0;
    windZ = 0;
    paused = pendingPause ?? false;
    post(
      {
        type: "ready",
        scenario: msg.scenario,
        stepS: STEP_S,
        cardJson: sim.card_json(),
        trimCanardRad: sim.trim_canard_rad,
        engine,
        wasmVariant,
        ...linkageProbes(sim, lever),
      },
      read(sim),
    );
    schedule(0);
  } catch (err) {
    if (msg.runId !== runId) {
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
      pilot = { ...pilot, canard: msg.canard, warp: msg.warp };
      return;
    case "assist":
      pilot = { ...pilot, assist: msg.on };
      return;
    case "throttle":
      userThrottle = Math.max(0, Math.min(1, Number.isFinite(msg.value) ? msg.value : 1));
      return;
    case "leverReleased":
      if (aircraft !== null && typeof aircraft.set_lever_released === "function") {
        aircraft.set_lever_released(msg.released);
      }
      return;
    case "engineCutout":
      if (aircraft !== null && typeof aircraft.set_engine_failure === "function") {
        aircraft.set_engine_failure(msg.cut ? 2 : 0, 0, 0);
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
