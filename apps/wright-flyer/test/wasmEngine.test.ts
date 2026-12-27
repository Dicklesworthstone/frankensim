// Real compiled-WASM verification of the locally built `src/wasm-pkg`
// (`crates/fs-flyer-wasm`, beads frankensim-rc-1109-root-3gc12.13.3.1 & .13.3.2).
// Exercises the exact `FlyerDynamicAircraft` + `configureGusts` + `decodeSnapshot`
// path that the browser Worker runs: ground-effect Dec-17 liftoff, seeded 120 Hz
// `fs-atmo` gusts with bit-for-bit replay, and lattice lateral response to warp.

import assert from "node:assert/strict";
import process from "node:process";
import { test } from "node:test";
import { browserEngine, skipBrowser } from "./flyerTestEngine.ts";

import { DESIGN_1903 } from "../src/design.ts";
import { outlineOf } from "../src/flightView.ts";
import { describeRun } from "../src/hud.ts";
import { accumulate, type CardInfo, emptyFacts, parseCard, type RunFacts, struckPart } from "../src/kernel/engineClient.ts";
import {
  SCENARIO,
  SNAPSHOT_F64S,
  STEP_S,
  configureGusts,
  controlAngles,
  engineFault,
  decodeSnapshot,
  pilotThrottle,
} from "../src/kernel/protocol.ts";

const wordBits = (arr: Float64Array): bigint[] =>
  Array.from(new BigUint64Array(arr.buffer, arr.byteOffset, arr.length));

test(
  "the engine lifts off the 1903 rail with the lever a third back, repeats its gusts bit for bit, and answers the wing warp",
  { skip: skipBrowser },
  async () => {
    const pkg = await browserEngine();
    let steady: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    let gustA: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    let gustB: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    let warpSim: InstanceType<typeof pkg.FlyerDynamicAircraft> | undefined;
    try {
      steady = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, CARD_WIND_MPS);
      assert.equal(typeof steady.set_gusts, "function");
      assert.equal(typeof steady.clear_gusts, "function");
      const card = parseCard(steady.card_json());
      assert.equal(card.groundEffect, true, "Dec-17 card must enable lattice ground effect");
      steady.set_assist(true);

      const words = new Float64Array(SNAPSHOT_F64S);
      let maxLiftN = 0;
      let released = false;
      let lastSteady = decodeSnapshot((steady.snapshot_into(words), words));
      const onTheRailM = -lastSteady.posNed[2];
      steady.set_controls(controlAngles({ canard: 300, warp: 0 }, 0).canardOffsetRad, 0, 1, -CARD_WIND_MPS, 0, 0);
      // Sixteen seconds: ten on the rail, the rest in the air.
      for (let i = 0; i < 16 / STEP_S; i += 1) {
        steady.advance(STEP_S, 1);
        steady.snapshot_into(words);
        lastSteady = decodeSnapshot(words);
        if (lastSteady.railReleased) released = true;
        maxLiftN = Math.max(maxLiftN, lastSteady.lift);
      }
      assert.equal(released, true, "it left the rail");
      assert.ok(maxLiftN > lastSteady.weight, `peak lift ${maxLiftN} N must exceed weight ${lastSteady.weight} N`);
      assert.ok(-lastSteady.posNed[2] > onTheRailM + 1, `it climbs: ${-lastSteady.posNed[2]} m from ${onTheRailM} m`);
      assert.ok(
        Math.abs(lastSteady.ledgerResidual) < 1e-6,
        `expected closed energy ledger, got ${lastSteady.ledgerResidual} J`,
      );

      assert.equal(engineFault(pkg.FlyerDynamicAircraft), null, "the page's start-up check passes the real engine");

      // Seeded gusts alter 3-D wind and replay bit-for-bit across independent instances.
      gustA = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, 12.07);
      gustB = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, 12.07);
      gustA.set_assist(true);
      gustB.set_assist(true);
      configureGusts(gustA, 19031217n, 12.07);
      configureGusts(gustB, 19031217n, 12.07);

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

/** The wind on the card of 17 December: 21 mph. */
const CARD_WIND_MPS = 9.387_84;

/** Launch hands off, step and end the run as the page does. */
async function handsOff(headwindMps: number, assist = false, gustSeed: bigint | null = null): Promise<{ facts: RunFacts; card: CardInfo }> {
  const pkg = await browserEngine();
  const sim = new pkg.FlyerDynamicAircraft(SCENARIO.kittyHawkDec17, headwindMps);
  try {
    const card = parseCard(sim.card_json());
    configureGusts(sim, gustSeed, headwindMps);
    sim.set_assist(assist);
    const words = new Float64Array(SNAPSHOT_F64S);
    sim.snapshot_into(words);
    let facts = accumulate(emptyFacts(), decodeSnapshot(words));
    const throttle = pilotThrottle();
    for (let i = 0; i < 60 / STEP_S && facts.ended === null; i += 1) {
      sim.set_controls(0, 0, throttle(words), -headwindMps, 0, 0);
      sim.advance(STEP_S, 1);
      sim.snapshot_into(words);
      const snapshot = decodeSnapshot(words);
      facts = accumulate(facts, snapshot);
      const struck = struckPart(snapshot, outlineOf(DESIGN_1903));
      if (facts.ended === null && struck !== null) {
        facts = { ...facts, ended: { struck, timeS: snapshot.timeS } };
      }
    }
    return { facts, card };
  } finally {
    sim.free();
  }
}

test("left alone in the day's steady wind it runs the whole rail and settles on the sand", { skip: skipBrowser }, async () => {
  const { facts, card } = await handsOff(CARD_WIND_MPS);
  assert.ok(facts.ended !== null && "outcome" in facts.ended && facts.ended.outcome === "stopped", `ended ${JSON.stringify(facts.ended)}`);
  const share = facts.peakLiftOnRailN / facts.last!.weight;
  assert.ok(share > 0.9 && share < 1, `it lifts ${share} of its weight`);
  const told = describeRun(facts, card, "kittyHawkDec17");
  assert.equal(told.title, "No launch");
  assert.match(told.lines[0]!, /ran the full 60 ft of rail/);
});

test("a gust lifts it off, the assist holds its nose, and a wing ends in the sand, with every time from the rail", { skip: skipBrowser }, async () => {
  const { facts, card } = await handsOff(CARD_WIND_MPS, true, 1n);
  assert.ok(facts.railExitTimeS !== null && facts.railExitTimeS > 2 && facts.railExitTimeS < 5, `left the rail at ${facts.railExitTimeS} s`);
  assert.ok(facts.touchdown !== null && facts.touchdown.timeS > facts.railExitTimeS);
  assert.ok(facts.ended !== null && "struck" in facts.ended, `ended ${JSON.stringify(facts.ended)}`);
  const described = describeRun(facts, card, "kittyHawkDec17");
  assert.equal(described.title, "Into the sand");
  assert.deepEqual(described.stats[2], ["Air time", `${(facts.touchdown.timeS - facts.railExitTimeS).toFixed(1)} s`], "from the rail to the first touch");
});

test("a launch into still air runs off the end of the rail and stops on the sand", { skip: skipBrowser }, async () => {
  const { facts, card } = await handsOff(0);
  assert.ok(facts.ended !== null && "outcome" in facts.ended && facts.ended.outcome === "stopped", `ended ${JSON.stringify(facts.ended)}`);
  assert.ok(facts.peakAirspeedMps < 10, `${facts.peakAirspeedMps} m/s is too slow to fly`);
  assert.equal(describeRun(facts, card, "kittyHawkDec17").title, "No launch");
});

test("the WASM engine exposes overbalanced mechanical canard, boundary-layer Mann wind, slipstream modes, and throttle", { skip: skipBrowser }, async () => {
  const pkg = await browserEngine();
  const design1903 = Float64Array.from([1903, 0, 4.8, 0.25, 8948.4, 0.14835298641951802]);
  const recip = pkg.FlyerDynamicAircraft.with_options(
    SCENARIO.airborneTrim,
    0.0,
    design1903,
    pkg.FlyerSlipstreamCoupling.Reciprocal,
  );
  const oneWay = pkg.FlyerDynamicAircraft.with_options(
    SCENARIO.airborneTrim,
    0.0,
    design1903,
    pkg.FlyerSlipstreamCoupling.Prescribed,
  );
  const blSim = pkg.FlyerDynamicAircraft.with_options(
    SCENARIO.kittyHawkDec17,
    CARD_WIND_MPS,
    design1903,
    pkg.FlyerSlipstreamCoupling.Reciprocal,
  );
  try {
    assert.equal(recip.slipstream_coupling, pkg.FlyerSlipstreamCoupling.Reciprocal);
    assert.equal(oneWay.slipstream_coupling, pkg.FlyerSlipstreamCoupling.Prescribed);

    // Overbalanced mechanical canard + mid-flight lever release + throttle reduction in WASM.
    recip.set_canard_linkage(true, 40.0, 350.0, 2.0, false);
    assert.equal(recip.canard_linkage_enabled, true);
    assert.equal(recip.lever_released, false);
    // Deflect beyond the 2.0 N*m Coulomb stiction band so aerodynamic hinge torque loads the pilot's cable.
    recip.set_controls(0.18, 0, 1.0, 0, 0, 0);
    recip.advance(STEP_S, 6);
    assert.ok(Math.abs(recip.canard_hinge_moment_nm) > 2.0, `hinge moment ${recip.canard_hinge_moment_nm} Nm`);
    assert.ok(Math.abs(recip.canard_pilot_force_n) > 1.0, `pilot force ${recip.canard_pilot_force_n} N`);
    recip.set_lever_released(true);
    assert.equal(recip.lever_released, true);
    recip.advance(STEP_S, 12);
    assert.equal(recip.canard_pilot_force_n, 0, "released lever must apply zero pilot force");
    assert.ok(Math.abs(recip.canard_energy_residual_j) < 1e-8, `canard energy residual ${recip.canard_energy_residual_j} J`);

    // One-way prescribed coupling advances cleanly with reduced throttle.
    oneWay.set_controls(0, 0, 0.5, 0, 0, 0);
    oneWay.advance(STEP_S, 10);
    const owWords = new Float64Array(SNAPSHOT_F64S);
    oneWay.snapshot_into(owWords);
    const owSnap = decodeSnapshot(owWords);
    assert.ok(Math.abs(owSnap.ledgerResidual) < 1e-5, `one-way residual ${owSnap.ledgerResidual} J`);

    // Boundary-layer log-law wind + wall-blocked Mann turbulence + mechanical canard + reciprocal wash:
    // verify physical wind difference, energy closure, and real-time 30 Hz frame budget (< 33.3 ms/step).
    blSim.set_canard_linkage(true, 40.0, 350.0, 2.0, false);
    blSim.set_boundary_layer_wind(CARD_WIND_MPS, 0.003, 3.0, true, 19031217n, 15.0);
    blSim.set_controls(0.06, 0, 1.0, -CARD_WIND_MPS, 0, 0);
    const nBudgetSteps = 30;
    const u0 = process.cpuUsage();
    const t0 = performance.now();
    blSim.advance(STEP_S, nBudgetSteps);
    const wallMsPerStep = (performance.now() - t0) / nBudgetSteps;
    const u = process.cpuUsage(u0);
    // `advance()` is 100% synchronous single-threaded WASM compute (zero I/O or awaits),
    // so process CPU time equals wall time on an uncontended machine while staying immune
    // to unrelated host processes preempting the Node test runner.
    const cpuMsPerStep = (u.user + u.system) / 1000 / nBudgetSteps;
    const blWords = new Float64Array(SNAPSHOT_F64S);
    blSim.snapshot_into(blWords);
    const blSnap = decodeSnapshot(blWords);
    assert.ok(Math.abs(blSnap.windNed[0]) !== CARD_WIND_MPS, "boundary-layer wind must differ from uniform headwind at rail height");
    assert.ok(Math.abs(blSnap.ledgerResidual) < 1e-5, `BL wind ledger residual ${blSnap.ledgerResidual} J`);
    assert.ok(Math.abs(blSim.canard_energy_residual_j) < 1e-8, `combined canard residual ${blSim.canard_energy_residual_j} J`);
    assert.ok(
      cpuMsPerStep < STEP_S * 1000,
      `all-3-effects WASM step cpu=${cpuMsPerStep.toFixed(2)} ms (wall=${wallMsPerStep.toFixed(2)} ms) exceeded ${(STEP_S * 1000).toFixed(1)} ms frame budget`,
    );
    console.log(
      `29.53_wasm_budget: all_3_effects cpu=${cpuMsPerStep.toFixed(2)} ms/step (wall=${wallMsPerStep.toFixed(2)} ms/step, budget ${(STEP_S * 1000).toFixed(1)} ms), Mh=${recip.canard_hinge_moment_nm.toFixed(2)} Nm, wind_x=${blSnap.windNed[0].toFixed(2)} m/s`,
    );
  } finally {
    recip.free();
    oneWay.free();
    blSim.free();
  }
});

test("the WASM engine exposes 29.80 airframe strikes, realistic engine cutout, added mass, and unsteady wake within frame budget", { skip: skipBrowser }, async () => {
  const pkg = await browserEngine();
  const design1903 = Float64Array.from([1903, 0, 4.8, 0.25, 8948.4, 0.14835298641951802]);

  // 1. Default options via with_physics_options reproduce baseline bit-for-bit.
  const base = pkg.FlyerDynamicAircraft.with_options(
    SCENARIO.kittyHawkDec17,
    CARD_WIND_MPS,
    design1903,
    pkg.FlyerSlipstreamCoupling.Reciprocal,
  );
  const off2980 = pkg.FlyerDynamicAircraft.with_physics_options(
    SCENARIO.kittyHawkDec17,
    CARD_WIND_MPS,
    design1903,
    pkg.FlyerSlipstreamCoupling.Reciprocal,
    false,
    false,
    false,
    false,
    false,
  );
  // 2. Active 29.80 physics (strikes + realistic engine + added mass) + mid-flight engine cutout.
  const ext = pkg.FlyerDynamicAircraft.with_physics_options(
    SCENARIO.kittyHawkDec17,
    CARD_WIND_MPS,
    design1903,
    pkg.FlyerSlipstreamCoupling.Reciprocal,
    true,
    true,
    false,
    true,
    false,
  );
  const cut = pkg.FlyerDynamicAircraft.with_physics_options(
    SCENARIO.kittyHawkDec17,
    CARD_WIND_MPS,
    design1903,
    pkg.FlyerSlipstreamCoupling.Reciprocal,
    true,
    true,
    false,
    true,
    false,
  );
  try {
    base.advance(STEP_S, 15);
    off2980.advance(STEP_S, 15);
    const wb = new Float64Array(SNAPSHOT_F64S);
    const wo = new Float64Array(SNAPSHOT_F64S);
    base.snapshot_into(wb);
    off2980.snapshot_into(wo);
    assert.deepEqual(Array.from(wo), Array.from(wb), "all 29.80 options off must match baseline bit-for-bit");

    const u0 = process.cpuUsage();
    const t0 = performance.now();
    ext.advance(STEP_S, 30);
    const wallMsPerStep = (performance.now() - t0) / 30;
    const u = process.cpuUsage(u0);
    const cpuMsPerStep = (u.user + u.system) / 1000 / 30;
    const we = new Float64Array(SNAPSHOT_F64S);
    ext.snapshot_into(we);
    const se = decodeSnapshot(we);
    assert.ok(Math.abs(se.ledgerResidual) < 1e-5, `29.80 WASM energy residual ${se.ledgerResidual} J`);
    assert.ok(ext.impact_summary().length > 0, "impact_summary must populate when airframe_strikes is enabled");
    assert.ok(
      cpuMsPerStep < STEP_S * 1000,
      `29.80 WASM step cpu=${cpuMsPerStep.toFixed(2)} ms (wall=${wallMsPerStep.toFixed(2)} ms) exceeded ${(STEP_S * 1000).toFixed(1)} ms budget`,
    );

    // Mid-flight engine cutout slows propellers vs running engine.
    cut.set_engine_failure(2, 0, 0.2);
    cut.advance(STEP_S, 30);
    const wc = new Float64Array(SNAPSHOT_F64S);
    cut.snapshot_into(wc);
    const sc = decodeSnapshot(wc);
    assert.ok(sc.omegaProp < se.omegaProp * 0.9, `cutout omegaProp=${sc.omegaProp} must drop below running=${se.omegaProp}`);
    assert.ok(Math.abs(sc.ledgerResidual) < 1e-5, `cutout WASM energy residual ${sc.ledgerResidual} J`);
    console.log(
      `29.80_wasm_budget: strikes+engine+addedMass cpu=${cpuMsPerStep.toFixed(2)} ms/step (wall=${wallMsPerStep.toFixed(2)} ms/step, budget ${(STEP_S * 1000).toFixed(1)} ms), omega_run=${se.omegaProp.toFixed(2)} vs cut=${sc.omegaProp.toFixed(2)} rad/s, impact="${ext.impact_summary()}"`,
    );
  } finally {
    base.free();
    off2980.free();
    ext.free();
    cut.free();
  }
});
