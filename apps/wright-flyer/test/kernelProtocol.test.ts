// The engine snapshot as the page reads it: the layout mirrors
// `FlyerFlightSystem::snapshot_into` (crates/fs-flyer-wasm/src/system.rs), and a
// snapshot the engine did not write must never be shown.

import assert from "node:assert/strict";
import { test } from "node:test";
import { K, SCENARIO, SCENARIO_INFO, SNAPSHOT_F64S, STEP_S, decodeSnapshot } from "../src/kernel/protocol.ts";

function syntheticWords(): Float64Array {
  const w = new Float64Array(SNAPSHOT_F64S).fill(0);
  w[K.timeS] = 4.5;
  w[K.posX] = 20.25;
  w[K.posY] = -0.5;
  w[K.posZ] = -3.75;
  w[K.velX] = 13;
  w[K.velY] = 0.25;
  w[K.velZ] = 0.1;
  w[K.roll] = 0.02;
  w[K.pitch] = 0.05;
  w[K.yaw] = -0.01;
  w[K.p] = 0.001;
  w[K.q] = -0.002;
  w[K.r] = 0.003;
  w[K.omegaProp] = 37.3;
  w[K.airspeed] = 13.1;
  w[K.alpha] = 0.07;
  w[K.beta] = 0.01;
  w[K.lift] = 3100;
  w[K.drag] = 280;
  w[K.thrust] = 500;
  w[K.latticeWeight] = 1;
  w[K.onRail] = 0;
  w[K.railReleased] = 1;
  w[K.skidInContact] = 1;
  w[K.railNormal] = 0;
  w[K.skidNormal] = 3336;
  w[K.skidFriction] = 12;
  w[K.slidingDistance] = 0.95;
  w[K.airframeEnergy] = 100;
  w[K.ledgerResidual] = -1.7e-12;
  w[K.entropy] = 0.4;
  w[K.atmosphereHeat] = 5000;
  w[K.groundHeat] = 200;
  w[K.canardApplied] = 0.12;
  w[K.warpCommanded] = -0.03;
  w[K.canardCommanded] = 0.1;
  w[K.windX] = -12.07;
  w[K.windY] = 0;
  w[K.windZ] = 0;
  w[K.propTorque] = 240;
  w[K.mass] = 340.2;
  w[K.weight] = 3336.2;
  w[K.assistActive] = 1;
  w[K.newtonIterations] = 2;
  w[K.dtAccepted] = 1 / 30;
  w[K.outcome] = 2;
  w[K.steps] = 135;
  w[K.shortenings] = 1;
  return w;
}

test("the layout has one index per field and no gaps", () => {
  const indices = Object.values(K);
  assert.equal(new Set(indices).size, indices.length, "indices are unique");
  assert.deepEqual([...indices].sort((a, b) => a - b), [...Array(SNAPSHOT_F64S).keys()]);
  assert.equal(K.shortenings, SNAPSHOT_F64S - 1);
});

test("a snapshot decodes word for word", () => {
  const s = decodeSnapshot(syntheticWords());
  assert.equal(s.timeS, 4.5);
  assert.deepEqual(s.posNed, [20.25, -0.5, -3.75]);
  assert.deepEqual(s.velNed, [13, 0.25, 0.1]);
  assert.deepEqual(s.eulerRad, [0.02, 0.05, -0.01]);
  assert.deepEqual(s.omegaBody, [0.001, -0.002, 0.003]);
  assert.equal(s.omegaProp, 37.3);
  assert.equal(s.lift, 3100);
  assert.equal(s.onRail, false);
  assert.equal(s.railReleased, true);
  assert.equal(s.skidInContact, true);
  assert.equal(s.canardApplied, 0.12);
  assert.equal(s.warpCommanded, -0.03);
  assert.deepEqual(s.windNed, [-12.07, 0, 0]);
  assert.equal(s.assistActive, true);
  assert.equal(s.outcome, "on-skids");
  assert.equal(s.steps, 135);
  assert.equal(s.shortenings, 1);
});

test("a snapshot the engine did not write is refused", () => {
  assert.throws(() => decodeSnapshot(new Float64Array(SNAPSHOT_F64S - 1)), RangeError);
  assert.throws(() => decodeSnapshot(new Float64Array(SNAPSHOT_F64S + 1)), RangeError);
  const nan = syntheticWords();
  nan[K.lift] = Number.NaN;
  assert.throws(() => decodeSnapshot(nan), /word 16 is not finite/);
  const badOutcome = syntheticWords();
  badOutcome[K.outcome] = 7;
  assert.throws(() => decodeSnapshot(badOutcome), /outcome code 7/);
});

test("scenario numbering matches the engine and the recorded winds are restated", () => {
  assert.equal(SCENARIO.kittyHawkDec17, 0);
  assert.equal(SCENARIO.huffman1904Catapult, 1);
  assert.equal(SCENARIO.airborneTrim, 2);
  assert.equal(SCENARIO_INFO.kittyHawkDec17.headwindMps, 12.07);
  assert.equal(SCENARIO_INFO.kittyHawkDec17.railLengthM, 18.288);
  assert.equal(SCENARIO_INFO.huffman1904Catapult.railLengthM, 24);
  assert.equal(SCENARIO_INFO.airborneTrim.headwindMps, 0);
});

test("the page steps at 1/30 s", () => {
  assert.equal(STEP_S, 1 / 30);
});
