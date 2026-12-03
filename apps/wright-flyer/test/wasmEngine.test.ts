// Real compiled-WASM verification of the locally built `src/wasm-pkg`
// (`crates/fs-flyer-wasm`, beads frankensim-rc-1109-root-3gc12.13.3.1 & .13.3.2).
// Exercises the exact `FlyerDynamicAircraft` + `configureGusts` + `decodeSnapshot`
// path that the browser Worker runs: ground-effect Dec-17 liftoff, seeded 120 Hz
// `fs-atmo` gusts with bit-for-bit replay, and lattice lateral response to warp.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { describeRun } from "../src/hud.ts";
import { accumulate, emptyFacts, parseCard } from "../src/kernel/engineClient.ts";
import {
  SCENARIO,
  SNAPSHOT_F64S,
  STEP_S,
  configureGusts,
  decodeSnapshot,
} from "../src/kernel/protocol.ts";

const here = dirname(fileURLToPath(import.meta.url));
const wasmPath = join(here, "../src/wasm-pkg/fs_flyer_wasm_bg.wasm");
const hasWasm = existsSync(wasmPath);

async function loadPkg() {
  const pkg = await import("../src/wasm-pkg/fs_flyer_wasm.js");
  const bytes = readFileSync(wasmPath);
  await pkg.default({ module_or_path: bytes });
  return pkg;
}

const wordBits = (arr: Float64Array): bigint[] =>
  Array.from(new BigUint64Array(arr.buffer, arr.byteOffset, arr.length));

test(
  "rebuilt fs-flyer-wasm runs Dec-17 ground-effect liftoff, bit-exact seeded gusts, and lattice warp response",
  { skip: !hasWasm && `src/wasm-pkg not built at ${wasmPath}; run npm run wasm` },
  async () => {
    const pkg = await loadPkg();
    let steady: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    let gustA: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    let gustB: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    let warpSim: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    try {
      steady = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, 12.07);
      assert.equal(typeof steady.set_gusts, "function");
      assert.equal(typeof steady.clear_gusts, "function");
      const card = parseCard(steady.card_json());
      assert.equal(card.groundEffect, true, "Dec-17 card must enable lattice ground effect");
      steady.set_assist(true);

      const words = new Float64Array(SNAPSHOT_F64S);
      let maxHeightM = 0;
      let maxLiftN = 0;
      let released = false;
      let lastSteady = decodeSnapshot((steady.snapshot_into(words), words));
      // 9 s @ 30 Hz = 270 steps: covers rail run (~5.4 s) and airborne climb.
      for (let i = 0; i < 270; i += 1) {
        steady.advance(STEP_S, 1);
        steady.snapshot_into(words);
        lastSteady = decodeSnapshot(words);
        if (lastSteady.railReleased) released = true;
        maxHeightM = Math.max(maxHeightM, -lastSteady.posNed[2]);
        maxLiftN = Math.max(maxLiftN, lastSteady.lift);
      }
      assert.equal(released, true, "Dec-17 launch with ground effect must release the rail");
      assert.ok(maxLiftN > lastSteady.weight, `peak lift ${maxLiftN} N must exceed weight ${lastSteady.weight} N`);
      assert.ok(maxHeightM > 1.5, `Dec-17 ground-effect climb expected > 1.5 m, got ${maxHeightM} m`);
      assert.ok(
        Math.abs(lastSteady.ledgerResidual) < 1e-6,
        `expected closed energy ledger, got ${lastSteady.ledgerResidual} J`,
      );

      // Seeded gusts alter 3-D wind and replay bit-for-bit across independent instances.
      gustA = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, 12.07);
      gustB = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, 12.07);
      gustA.set_assist(true);
      gustB.set_assist(true);
      configureGusts(gustA, 19031217n);
      configureGusts(gustB, 19031217n);

      const wordsA = new Float64Array(SNAPSHOT_F64S);
      const wordsB = new Float64Array(SNAPSHOT_F64S);
      let sawCrossOrVerticalWind = false;
      for (let i = 0; i < 90; i += 1) {
        gustA.advance(STEP_S, 1);
        gustB.advance(STEP_S, 1);
        gustA.snapshot_into(wordsA);
        gustB.snapshot_into(wordsB);
        const snapA = decodeSnapshot(wordsA);
        if (Math.abs(snapA.windNed[1]) > 1e-4 || Math.abs(snapA.windNed[2]) > 1e-4) {
          sawCrossOrVerticalWind = true;
        }
      }
      assert.equal(sawCrossOrVerticalWind, true, "seeded gusts must excite lateral/vertical wind components");
      assert.deepEqual(wordBits(wordsA), wordBits(wordsB), "identical gust seeds must replay bit-for-bit");

      // clear_gusts() returns cleanly to steady headwind (zero lateral/vertical gust).
      gustA.clear_gusts();
      gustA.advance(STEP_S, 1);
      gustA.snapshot_into(wordsA);
      const clearedSnap = decodeSnapshot(wordsA);
      assert.equal(clearedSnap.windNed[1], 0, "clear_gusts() must zero east wind component");
      assert.equal(clearedSnap.windNed[2], 0, "clear_gusts() must zero vertical wind component");

      // Lattice lateral/directional response to commanded wing warp in airborne trim.
      warpSim = new pkg.FlyerDynamicAircraft(SCENARIO.airborneTrim, 0.0);
      warpSim.set_assist(true);
      warpSim.set_controls(0, 0.1, 1.0, 0, 0, 0);
      const warpWords = new Float64Array(SNAPSHOT_F64S);
      let maxAbsRoll = 0;
      let maxAbsYawRate = 0;
      for (let i = 0; i < 30; i += 1) {
        warpSim.advance(STEP_S, 1);
        warpSim.snapshot_into(warpWords);
        const s = decodeSnapshot(warpWords);
        maxAbsRoll = Math.max(maxAbsRoll, Math.abs(s.eulerRad[0]));
        maxAbsYawRate = Math.max(maxAbsYawRate, Math.abs(s.omegaBody[2]));
      }
      const finalWarp = decodeSnapshot(warpWords);
      assert.ok(maxAbsRoll > 0.01, `commanded wing warp must roll aircraft, got max |roll|=${maxAbsRoll} rad`);
      assert.ok(maxAbsYawRate > 1e-3, `linked warp/rudder must excite yaw rate, got max |r|=${maxAbsYawRate} rad/s`);
      assert.ok(Math.abs(finalWarp.ledgerResidual) < 1e-6);
    } finally {
      steady?.free();
      gustA?.free();
      gustB?.free();
      warpSim?.free();
    }
  },
);

test(
  "hands-off Dec-17 ground-effect flight records railExitTimeS and air time after leaving the rail",
  { skip: !hasWasm && `src/wasm-pkg not built at ${wasmPath}; run npm run wasm` },
  async () => {
    const pkg = await loadPkg();
    let sim: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    try {
      sim = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, 12.07);
      const card = parseCard(sim.card_json());
      sim.set_assist(false);
      const words = new Float64Array(SNAPSHOT_F64S);
      sim.snapshot_into(words);
      let facts = accumulate(emptyFacts(), decodeSnapshot(words));
      for (let i = 0; i < 600 && facts.ended === null; i += 1) {
        sim.advance(STEP_S, 1);
        sim.snapshot_into(words);
        facts = accumulate(facts, decodeSnapshot(words));
      }
      assert.ok(facts.ended !== null && "outcome" in facts.ended && facts.ended.outcome === "stopped");
      assert.ok(
        facts.railExitTimeS !== null && facts.railExitTimeS > 5.0 && facts.railExitTimeS < 5.8,
        `expected railExitTimeS near 5.37 s after smooth liftoff, got ${String(facts.railExitTimeS)}`,
      );
      const described = describeRun(facts, card, "kittyHawkDec17");
      assert.equal(described.title, "Down on the sand");
      const text = described.lines.join("\n");
      assert.match(text, /Off the rail at 31 mph/);
      assert.match(text, /Touched the sand \d+\.\d s after leaving the rail/);
      assert.equal(text.includes("after the start"), false);
      const airTimeLabel = described.stats.find(([k]) => k === "Air time")?.[1] ?? "";
      const airSeconds = Number.parseFloat(airTimeLabel);
      assert.ok(
        Number.isFinite(airSeconds) && airSeconds > 4.0 && airSeconds < 7.0,
        `expected air time ~5.4 s (excluding rail run), got "${airTimeLabel}"`,
      );
    } finally {
      sim?.free();
    }
  },
);
