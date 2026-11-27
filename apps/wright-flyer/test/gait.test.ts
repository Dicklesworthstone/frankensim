import assert from "node:assert/strict";
import test from "node:test";
import { footAt, strideFor, type Stride } from "../src/gait.ts";

// A 50th-percentile adult of the kitchen people's table, standing.
const BODY = { scale: 1, legM: 0.84, hipYM: 0.892, ankleYM: 0.076 };
const TAU = 2 * Math.PI;
const near = (a: number, b: number, tol: number, what: string): void => {
  assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not within ${tol} of ${b}`);
};

/** The furthest any ankle sits from its hip over a whole cycle. */
const furthest = (stride: Stride): number => {
  let worst = 0;
  for (let k = 0; k < 720; k += 1) {
    const f = footAt((k / 720) * TAU, stride);
    worst = Math.max(worst, Math.hypot(f.z, stride.hipHeightM - (BODY.ankleYM + f.y)));
  }
  return worst;
};

test("standing still, neither foot moves whatever the phase", () => {
  const stride = strideFor(0, 1.3, BODY);
  assert.equal(stride.duty, 1);
  for (let k = 0; k < 24; k += 1) {
    for (const lag of [0, Math.PI]) {
      assert.deepEqual(footAt((k / 24) * TAU, stride, lag), { z: 0, y: 0, rx: 0 });
    }
  }
});

test("a walk keeps each foot down most of the cycle, flat on the ground, within reach", () => {
  const stride = strideFor(1.0, 1.3, BODY);
  assert.ok(stride.duty > 0.55 && stride.duty < 0.7, `duty ${stride.duty}`);
  assert.equal(stride.run, 0);
  let down = 0;
  const samples = 720;
  for (let k = 0; k < samples; k += 1) {
    const f = footAt((k / samples) * TAU, stride);
    if (Math.abs(((k / samples) * TAU + Math.PI) % TAU - Math.PI) <= Math.PI * stride.duty) {
      down += 1;
      assert.equal(f.y, 0, "a foot that is down is on the ground");
    }
    assert.ok(Math.abs(f.z) <= stride.stanceTravelM / 2 + 1e-12, "the foot stays between its touch-down and its toe-off");
  }
  near(down / samples, stride.duty, 0.005, "share of the cycle a foot is down");
  // A straight leg reaches the furthest ankle: 0.84 m of leg against the distance from hip to ankle.
  assert.ok(furthest(stride) <= BODY.legM - 0.01, `furthest ankle ${furthest(stride).toFixed(3)} m against a ${BODY.legM} m leg`);
  assert.ok(stride.hipHeightM < BODY.hipYM, "the hips are not higher than standing");
});

test("a run has a flight phase and still never asks a leg to stretch past its length", () => {
  const sprint = strideFor(3.8, 1.3, BODY);
  assert.ok(2 * sprint.duty < 1, "both feet are off the ground for part of the cycle");
  assert.ok(sprint.run > 0.5, `run ${sprint.run}`);
  assert.ok(sprint.liftM > 0.1, "the swing foot rises");
  for (let v = 0.2; v <= 6.0001; v += 0.1) {
    for (const cadence of [1.3, 1.45, 1.8]) {
      const stride = strideFor(v, cadence, BODY);
      assert.ok(furthest(stride) <= BODY.legM - 0.01, `at ${v.toFixed(1)} m/s and ${cadence} Hz the furthest ankle is ${furthest(stride).toFixed(3)} m`);
    }
  }
  // Faster means a shorter stance and a longer stride.
  const jog = strideFor(2.0, 1.3, BODY);
  assert.ok(sprint.duty < jog.duty && sprint.stanceTravelM >= jog.stanceTravelM);
});

test("the two feet share one cycle half a turn apart, and each foot closes its own cycle", () => {
  const stride = strideFor(3.0, 1.3, BODY);
  for (let k = 0; k < 72; k += 1) {
    const b = footAt((k / 72) * TAU, stride, Math.PI);
    const other = footAt((k / 72) * TAU + Math.PI, stride, 0);
    near(b.z, other.z, 1e-9, "fore and aft");
    near(b.y, other.y, 1e-9, "height");
  }
  // Toe-off into swing, and swing into touch-down: no jump.
  const edge = Math.PI * stride.duty;
  for (const at of [edge, TAU - edge]) {
    const before = footAt(at - 1e-6, stride);
    const after = footAt(at + 1e-6, stride);
    near(before.z, after.z, 1e-4, "fore and aft at the edge");
    near(before.y, after.y, 1e-4, "height at the edge");
    near(before.rx, after.rx, 1e-3, "roll at the edge");
  }
});
