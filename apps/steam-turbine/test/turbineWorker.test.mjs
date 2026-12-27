// Real-WASM integration tests for the steam-turbine fixed-step Web Worker controller
// (`src/turbineWorkerCore.ts`) and async audio backpressure (`src/audioEngine.ts`).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import initWasm, { SteamTurbineSim } from "../src/wasm-pkg/fs_steam_turbine.js";
import { decodeDesignParams, decodeSnapshot } from "../src/snapshotLayout.ts";
import { EventLog, TrendRecorder } from "../src/trends.ts";
import { TurbineAudioEngine } from "../src/audioEngine.ts";
import {
  FIXED_DT_S,
  MAX_AUDIO_FRAMES,
  TurbineWorkerController,
  WORKER_TICK_BUDGET_MS,
  latestSnapshotSlice,
} from "../src/turbineWorkerCore.ts";

const here = dirname(fileURLToPath(import.meta.url));
const wasmBytes = readFileSync(resolve(here, "../src/wasm-pkg/fs_steam_turbine_bg.wasm"));
const wasmInit = await initWasm({ module_or_path: wasmBytes });

function makeHarness(initialNowMs = 1000) {
  let nowMs = initialNowMs;
  let nextHandle = 1;
  const timers = new Map();
  const posted = [];
  const sim = new SteamTurbineSim();
  const ctrl = new TurbineWorkerController(sim, {
    nowMs: () => nowMs,
    post: (reply, transfer) => {
      posted.push({ reply, transfer });
    },
    schedule: (fn, delayMs) => {
      const h = nextHandle++;
      timers.set(h, { fn, delayMs });
      return h;
    },
    cancel: (h) => {
      timers.delete(h);
    },
  });
  return {
    sim,
    ctrl,
    posted,
    timers,
    getNow: () => nowMs,
    advanceNow: (dtMs) => {
      nowMs += dtMs;
    },
    runNextTimer: () => {
      const entry = timers.entries().next();
      if (entry.done) return false;
      const [h, { fn }] = entry.value;
      timers.delete(h);
      fn();
      return true;
    },
  };
}

test("main-thread modules do not import the WASM package directly", () => {
  const mainSrc = readFileSync(resolve(here, "../src/main.ts"), "utf8");
  const sceneSrc = readFileSync(resolve(here, "../src/turbineScene.ts"), "utf8");
  const workerSrc = readFileSync(resolve(here, "../src/turbineWorker.ts"), "utf8");
  assert.doesNotMatch(mainSrc, /from\s+["']\.\/wasm-pkg\//, "main.ts must not load wasm-pkg on main thread");
  assert.doesNotMatch(sceneSrc, /from\s+["']\.\/wasm-pkg\//, "turbineScene.ts must not import wasm-pkg");
  assert.match(mainSrc, /new Worker\(new URL\(["']\.\/turbineWorker\.ts["'],\s*import\.meta\.url\)/);
  assert.match(workerSrc, /from\s+["']\.\/wasm-pkg\/fs_steam_turbine["']/);
});

test("emitReady exports 24 meshes, 34 blade rows, and owned transferables separate from WASM memory", () => {
  const h = makeHarness();
  try {
    h.ctrl.emitReady();
    assert.equal(h.posted.length, 1);
    const { reply, transfer } = h.posted[0];
    assert.equal(reply.type, "ready");
    assert.equal(reply.stepS, FIXED_DT_S);
    assert.equal(reply.geometry.meshes.length, 24);
    assert.equal(reply.geometry.bladeRows.length, 34 * 9);
    assert.equal(reply.frame.stepCount, 0);
    assert.equal(reply.frame.snapshotLen, 81);
    assert.equal(typeof reply.frame.stateDigest, "string");
    assert.ok(reply.frame.stateDigest.length >= 16);

    const unique = new Set(transfer);
    assert.equal(unique.size, transfer.length, "transfer list must contain unique ArrayBuffers");
    assert.ok(transfer.length > 24, "expected mesh and telemetry buffers in transfer list");
    assert.equal(
      unique.has(wasmInit.memory.buffer),
      false,
      "must never place WASM linear memory buffer in postMessage transfer list",
    );
    assert.equal(h.timers.size, 1, "ready arms the fixed-step timer while running");
  } finally {
    h.ctrl.dispose();
  }
});

test("variable wall-clock wakeups produce bit-exact fixed 20 ms trajectory and zero dropped steps", () => {
  const ref = new SteamTurbineSim();
  for (let i = 0; i < 6; i++) {
    assert.equal(ref.step(FIXED_DT_S), true, ref.last_error());
  }
  const refDigest = ref.state_digest_hex();
  const refSnap = decodeSnapshot(ref.snapshot());
  ref.free();

  const h = makeHarness(0);
  try {
    h.ctrl.emitReady();
    h.ctrl.handleMessage({ type: "setDigestWanted", wanted: true });
    const trendRec = new TrendRecorder();
    const eventLog = new EventLog();
    const bootSnap = decodeSnapshot(latestSnapshotSlice(h.posted[0].reply.frame));
    trendRec.record(bootSnap);
    eventLog.restart("boot", bootSnap);

    // Irregular frame intervals summing to exactly 120 ms (= 6 x 20 ms fixed steps).
    let totalSteps = 0;
    let lastDigest = null;
    for (const dtMs of [7, 19, 33, 11, 50]) {
      h.advanceNow(dtMs);
      const before = h.posted.length;
      assert.equal(h.runNextTimer(), true);
      for (let k = before; k < h.posted.length; k++) {
        const msg = h.posted[k].reply;
        assert.equal(msg.type, "frame");
        totalSteps += msg.stepCount;
        lastDigest = msg.stateDigest;
        for (let s = 0; s < msg.stepCount; s++) {
          const slice = msg.snapshots.subarray(s * msg.snapshotLen, (s + 1) * msg.snapshotLen);
          const decoded = decodeSnapshot(slice);
          trendRec.record(decoded);
          eventLog.observe(decoded);
        }
      }
    }

    assert.equal(totalSteps, 6, "120 ms of irregular wakeups must execute exactly 6 fixed 20 ms steps");
    assert.equal(trendRec.fine.n, 7, "boot + 6 fixed steps recorded with zero loss");
    assert.equal(lastDigest, refDigest, "worker trajectory must match direct fixed-step BLAKE3 digest bit-for-bit");
    const lastFrame = h.posted[h.posted.length - 1].reply;
    const lastSnap = decodeSnapshot(latestSnapshotSlice(lastFrame));
    assert.ok(Math.abs(lastSnap.timeS - refSnap.timeS) < 1e-12);
    assert.equal(lastSnap.steps, refSnap.steps);
  } finally {
    h.ctrl.dispose();
  }
});

test("pause disarms timer, fastForward advances exact whole steps and honors cancellation", () => {
  const h = makeHarness(0);
  try {
    h.ctrl.emitReady();
    h.ctrl.handleMessage({ type: "setRunning", running: false });
    assert.equal(h.timers.size, 0, "pausing disarms step timer");

    // Queue +0.10 s = 5 fixed 20 ms steps while paused.
    h.ctrl.handleMessage({ type: "fastForward", seconds: 0.10 });
    assert.equal(h.timers.size, 1, "fastForward arms immediate slice timer even while paused");

    let ffSteps = 0;
    let guard = 0;
    while (h.timers.size > 0 && guard++ < 20) {
      const before = h.posted.length;
      h.runNextTimer();
      for (let k = before; k < h.posted.length; k++) {
        if (h.posted[k].reply.type === "frame") {
          ffSteps += h.posted[k].reply.stepCount;
        }
      }
    }
    assert.equal(ffSteps, 5, "fastForward(0.10) must execute exact 5 x 20 ms steps");
    assert.equal(h.timers.size, 0, "timer stays disarmed once paused fast-forward completes");

    // Start another fast-forward and cancel immediately before firing.
    h.ctrl.handleMessage({ type: "fastForward", seconds: 10.0 });
    assert.equal(h.timers.size, 1);
    h.ctrl.handleMessage({ type: "cancelFastForward" });
    assert.equal(h.timers.size, 0, "cancelFastForward while paused disarms timer");
  } finally {
    h.ctrl.dispose();
  }
});

test("overload budget cap drops unserviceable debt rather than spiraling", () => {
  let calls = 0;
  let nowMs = 0;
  const posted = [];
  const sim = new SteamTurbineSim();
  // Simulated slow clock: each step appears to consume WORKER_TICK_BUDGET_MS + 5 ms.
  const ctrl = new TurbineWorkerController(sim, {
    nowMs: () => {
      calls++;
      return nowMs;
    },
    post: (reply) => posted.push(reply),
    schedule: () => 1,
    cancel: () => {},
  });
  try {
    ctrl.emitReady();
    ctrl.handleMessage({ type: "setRate", rate: 10 });
    // Advance 80 ms wall -> 0.80 s sim debt (40 steps owed). Intercept step timing by wrapping nowMs.
    const origStep = sim.step.bind(sim);
    sim.step = (dt) => {
      const ok = origStep(dt);
      nowMs += WORKER_TICK_BUDGET_MS + 5;
      return ok;
    };
    nowMs = 80;
    ctrl.tickOnce();
    const frame = posted[posted.length - 1];
    assert.equal(frame.type, "frame");
    assert.equal(frame.stepCount, 1, "burst must yield after first slow step exceeding budget");
    assert.ok(calls > 0);
  } finally {
    ctrl.dispose();
  }
});

/** Run `seconds` of fast-forward to its end; the harness clock stands still, so one slice covers it. */
function fastForward(h, seconds) {
  const from = h.posted.length;
  h.ctrl.handleMessage({ type: "fastForward", seconds });
  while (h.timers.size > 0) h.runNextTimer();
  return h.posted.slice(from).map((p) => p.reply);
}

test("the oil whip experiment runs past the step the engine refuses whole", () => {
  const h = makeHarness(0);
  try {
    h.ctrl.emitReady();
    h.ctrl.handleMessage({ type: "setRunning", running: false });
    h.ctrl.handleMessage({ type: "applyExperiment", experimentId: "oil_whip", epoch: 1, label: "oil whip" });
    // The tripped unit's steam chest holds a few grams, and at 12.68 s the shipped engine's mass
    // audit refuses a 20 ms step of it.
    const replies = fastForward(h, 16);
    const refusals = replies.filter((r) => r.type === "engineError").map((r) => r.message);
    assert.deepEqual(refusals, [], "the page would stop");
    const last = decodeSnapshot(latestSnapshotSlice(replies[replies.length - 1]));
    assert.ok(Math.abs(last.timeS - 16) < 0.03, `engine clock ${last.timeS} s after 16 s`);
    assert.equal(replies.reduce((n, r) => n + r.stepCount, 0), 800);
  } finally {
    h.ctrl.dispose();
  }
});

test("a refused step is taken in halves, over the same 20 ms, and logged", () => {
  const h = makeHarness(0);
  try {
    h.ctrl.emitReady();
    h.ctrl.handleMessage({ type: "setRunning", running: false });
    const start = h.sim.snapshot()[0];
    const step = h.sim.step.bind(h.sim);
    const asked = [];
    // Refuse the whole second step and the first half of it.
    h.sim.step = (dt) => {
      asked.push(dt);
      return asked.length === 2 || asked.length === 3 ? false : step(dt);
    };
    const [frame] = fastForward(h, 3 * FIXED_DT_S);
    assert.equal(frame.type, "frame");
    assert.equal(frame.stepCount, 3);
    assert.deepEqual(asked, [0.02, 0.02, 0.01, 0.005, 0.005, 0.01, 0.02]);
    const snaps = [0, 1, 2].map((i) =>
      decodeSnapshot(frame.snapshots.subarray(i * frame.snapshotLen, (i + 1) * frame.snapshotLen)),
    );
    snaps.forEach((s, i) => assert.ok(Math.abs(s.timeS - start - (i + 1) * FIXED_DT_S) < 1e-9));
    assert.deepEqual(frame.retakenSteps, [{ timeS: snaps[1].timeS, pieces: 3 }]);
    const log = new EventLog();
    log.restart("boot", snaps[0]);
    log.observe(snaps[1]);
    log.retaken(frame.retakenSteps[0].pieces);
    const event = log.events[log.events.length - 1];
    assert.equal(event.t, snaps[1].timeS);
    assert.match(event.text, /refused a 20 ms step whole; taken in 3 shorter/);
    // The next frame does not report it again.
    assert.deepEqual(fastForward(h, FIXED_DT_S)[0].retakenSteps, []);
  } finally {
    h.ctrl.dispose();
  }
});

test("a step refused down to the smallest piece still stops the page at the last accepted state", () => {
  const h = makeHarness(0);
  try {
    h.ctrl.emitReady();
    const before = h.sim.state_digest_hex();
    const asked = [];
    h.sim.step = (dt) => {
      asked.push(dt);
      return false;
    };
    const replies = fastForward(h, FIXED_DT_S);
    const error = replies[replies.length - 1];
    assert.equal(error.type, "engineError");
    assert.deepEqual(asked, [0.02, 0.01, 0.005, 0.0025, 0.00125]);
    assert.equal(error.frame.stepCount, 0);
    assert.equal(error.frame.stateDigest, before);
    assert.equal(h.timers.size, 0, "a stopped page schedules nothing");
  } finally {
    h.ctrl.dispose();
  }
});

test("epoch resets, unknown experiment refusal, probe, audio, and runOpt wall-time isolation", () => {
  const h = makeHarness(100);
  try {
    h.ctrl.emitReady();
    h.ctrl.handleMessage({ type: "setRunning", running: false });

    // Unknown experiment fails closed with engineError.
    h.ctrl.handleMessage({
      type: "applyExperiment",
      experimentId: "does_not_exist",
      epoch: 1,
      label: "bad",
    });
    const errMsg = h.posted[h.posted.length - 1].reply;
    assert.equal(errMsg.type, "engineError");
    assert.equal(errMsg.epoch, 1);
    assert.match(errMsg.message, /Unknown experiment/);

    // Valid experiment emits stateReset with updated epoch; stepping once applies the open breaker command.
    h.ctrl.handleMessage({
      type: "applyExperiment",
      experimentId: "load_rejection",
      epoch: 2,
      label: "Load rejection",
    });
    const expReset = h.posted[h.posted.length - 1].reply;
    assert.equal(expReset.type, "stateReset");
    assert.equal(expReset.epoch, 2);
    h.ctrl.handleMessage({ type: "fastForward", seconds: FIXED_DT_S });
    assert.equal(h.runNextTimer(), true);
    const expFrame = h.posted[h.posted.length - 1].reply;
    assert.equal(expFrame.type, "frame");
    assert.equal(expFrame.epoch, 2);
    const expSnap = decodeSnapshot(latestSnapshotSlice(expFrame));
    assert.equal(expSnap.breakerClosed, false);

    // Apply design parameters returns clamped designParams + rebuilt bladeRows.
    h.ctrl.handleMessage({
      type: "applyDesign",
      epoch: 3,
      params: {
        tipClearanceMm: 0.65,
        hpReaction: 0.50,
        lpLastBladeHM: 0.56,
        bearingClearanceUm: 210,
        bearingPreload: 0.35,
        casingWallMm: 98,
      },
    });
    const desReset = h.posted[h.posted.length - 1].reply;
    assert.equal(desReset.type, "stateReset");
    assert.equal(desReset.epoch, 3);
    assert.equal(desReset.bladeRows.length, 34 * 9);
    const applied = decodeDesignParams(desReset.designParams);
    assert.ok(Math.abs(applied.lpLastBladeHM - 0.56) < 1e-3);

    // Reset to defaults restores hardware, mic, and Mollier dome.
    h.ctrl.handleMessage({ type: "resetToDefaults", epoch: 4, label: "defaults" });
    const defReset = h.posted[h.posted.length - 1].reply;
    assert.equal(defReset.type, "stateReset");
    assert.equal(defReset.epoch, 4);
    assert.equal(defReset.micSettings.length, 4);
    assert.ok(defReset.mollierDome.length > 0);
    assert.equal(defReset.bladeRows.length, 34 * 9);

    // Probe returns finite 8-element continuum readout; non-finite coords are ignored.
    const beforeProbe = h.posted.length;
    h.ctrl.handleMessage({ type: "probe", requestId: 11, zM: Number.NaN, rM: 0.3 });
    assert.equal(h.posted.length, beforeProbe);
    h.ctrl.handleMessage({ type: "probe", requestId: 12, zM: 1.8, rM: 0.35 });
    const probeMsg = h.posted[h.posted.length - 1].reply;
    assert.equal(probeMsg.type, "probeResult");
    assert.equal(probeMsg.requestId, 12);
    assert.equal(probeMsg.raw.length, 8);
    assert.ok(Number.isFinite(probeMsg.raw[0]));

    // Audio request clamps excessively large frames and produces finite samples.
    h.ctrl.handleMessage({
      type: "audioRequest",
      requestId: 13,
      frames: MAX_AUDIO_FRAMES * 4,
      forPlayback: true,
      audioEpoch: 7,
    });
    const audMsg = h.posted[h.posted.length - 1].reply;
    assert.equal(audMsg.type, "audioChunk");
    assert.equal(audMsg.requestId, 13);
    assert.equal(audMsg.audioEpoch, 7);
    assert.equal(audMsg.samples.length, MAX_AUDIO_FRAMES);
    assert.ok(Number.isFinite(audMsg.samples[0]));

    // runOpt returns finite report and resets wall clock so resumed ticking does not surge.
    h.ctrl.handleMessage({ type: "setRunning", running: true });
    h.ctrl.handleMessage({ type: "runOpt", requestId: 14, objectiveId: 0, maxEvals: 12 });
    const optMsg = h.posted[h.posted.length - 1].reply;
    assert.equal(optMsg.type, "optResult");
    assert.equal(optMsg.requestId, 14);
    assert.ok(optMsg.raw.length > 10);
    // Advance only 20 ms after opt -> must execute exactly 1 fixed step (no leftover opt debt).
    h.advanceNow(20);
    const beforeTick = h.posted.length;
    h.runNextTimer();
    const afterFrame = h.posted[beforeTick].reply;
    assert.equal(afterFrame.type, "frame");
    assert.equal(afterFrame.stepCount, 1);
  } finally {
    h.ctrl.dispose();
  }
});

test("TurbineAudioEngine increments audio epoch on stop even without worklet node and drops stale probe chunks", () => {
  const audio = new TurbineAudioEngine();
  assert.equal(audio.hasPrefill(), false);
  const ep0 = audio.getAudioEpoch();
  const req = audio.getDesiredFrames(true, true);
  assert.deepEqual(req, { frames: 1024, forPlayback: false, audioEpoch: ep0 });
  audio.markRequested(req.frames, req.forPlayback);
  // While probe request is in flight, no duplicate probe request is issued.
  assert.equal(audio.getDesiredFrames(true, true), null);

  // Stop increments epoch even when no AudioWorkletNode was attached yet.
  audio.stop();
  const ep1 = audio.getAudioEpoch();
  assert.equal(ep1, ep0 + 1);

  // Stale chunk from ep0 is ignored cleanly and does not mark ring prefilled.
  audio.ingestChunk(new Float32Array(2048).fill(0.25), false, ep0);
  assert.equal(audio.hasPrefill(), false);

  // Fresh chunk matching ep1 fills the FFT ring and allows subsequent probe requests.
  audio.markRequested(2048, false);
  audio.ingestChunk(new Float32Array(2048).fill(0.1), false, ep1);
  assert.equal(audio.hasPrefill(), true);
  assert.deepEqual(audio.getDesiredFrames(true, true), { frames: 1024, forPlayback: false, audioEpoch: ep1 });
});
