// The engine Worker. It builds the kernel-composed 6-DOF Wright Flyer in wasm,
// steps it at a fixed rate and posts every accepted state to the page. It is the
// only place the page touches the engine; the page sets inputs and reads probes.
//
// wasm pkg: built by `npm run wasm` into src/wasm-pkg (gitignored, a derived
// artifact: crates/fs-flyer-wasm is the source of truth).

import init, { type FlyerScenario, FlyerDynamicAircraft } from "../wasm-pkg/fs_flyer_wasm.js";
import { type EngineReply, type EngineRequest, SNAPSHOT_F64S, STEP_S } from "./protocol.ts";

interface StartMessage {
  type: "start";
  scenario: number;
  headwindMps: number;
  assist: boolean;
}
type EngineFrame = EngineReply & { words?: Float64Array };

function post(reply: EngineReply, words?: Float64Array): void {
  const message: EngineFrame = words === undefined ? reply : { ...reply, words };
  (self as unknown as Worker).postMessage(message, words === undefined ? [] : [words.buffer]);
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

function stop(): void {
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
  aircraft?.free();
  aircraft = null;
}

/** One engine step and one posted frame, then the next step as soon as real time allows. */
function loop(): void {
  timer = null;
  const sim = aircraft;
  if (sim === null) {
    return;
  }
  if (!paused) {
    const t0 = performance.now();
    try {
      sim.set_controls(canardOffsetRad, warpRad, 1.0, windX, windY, windZ);
      sim.advance(STEP_S, 1);
    } catch (err) {
      // A step the kernel refused ends the run; the state stays at the last accepted step.
      post({ type: "refusal", message: err instanceof Error ? err.message : String(err) });
      return;
    }
    const words = new Float64Array(SNAPSHOT_F64S);
    try {
      sim.snapshot_into(words);
    } catch (err) {
      post({ type: "fatal", message: err instanceof Error ? err.message : String(err) });
      return;
    }
    stepMs = 0.9 * stepMs + 0.1 * (performance.now() - t0);
    post({ type: "frame", stepMs }, words);
  }
  // Real time while the engine keeps up; as fast as it can otherwise (the page
  // shows the rate it actually achieved).
  timer = setTimeout(loop, Math.max(0, STEP_S * 1000 - stepMs));
}

const SCENARIOS: readonly number[] = [0, 1, 2];

async function start(msg: StartMessage): Promise<void> {
  stop();
  try {
    const wasm = await init();
    if (typeof FlyerDynamicAircraft !== "function") {
      post({
        type: "fatal",
        message: `The wasm package is stale: it exports ${Object.keys(wasm).join(", ") || "nothing"} and no FlyerDynamicAircraft. Run npm run wasm.`,
      });
      return;
    }
    if (!SCENARIOS.includes(msg.scenario)) {
      post({ type: "fatal", message: `Unknown launch scenario ${msg.scenario}.` });
      return;
    }
    const sim = new FlyerDynamicAircraft(msg.scenario as FlyerScenario, msg.headwindMps);
    sim.set_assist(msg.assist);
    windX = -msg.headwindMps;
    windY = 0;
    windZ = 0;
    aircraft = sim;
    paused = false;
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
    timer = setTimeout(loop, 0);
  } catch (err) {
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
      aircraft?.set_assist(msg.on);
      return;
    case "pause":
      paused = msg.on;
      return;
    default:
      return;
  }
});

self.addEventListener("unhandledrejection", (event) => {
  post({ type: "fatal", message: `Unhandled rejection in the engine worker: ${String(event.reason)}` });
});
