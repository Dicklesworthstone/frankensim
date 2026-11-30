import assert from "node:assert/strict";
import test from "node:test";
import { footAt, strideFor, type FootPlace, type Stride } from "../src/gait.ts";

// The kitchen people's 50th-percentile man as their rig builds him (people.ts, `layout`): 0.816 m of leg, the
// ankle 0.104 m up, the ball of the foot 0.127 m ahead of it and the heel's edge 0.066 m behind.
const BODY = { scale: 1, legM: 0.816, hipYM: 0.92, ankleYM: 0.104, ballFwdM: 0.127, heelEdgeM: 0.0663 };
// What `GroundMan.stride()` adds to a stride on top of this module: the hips sit 4 mm ahead of the feet and
// 31 mm outside a walking ankle.
const PELVIS_FWD_M = 0.004;
const HIP_OUTSIDE_ANKLE_M = 0.031;
const TAU = 2 * Math.PI;
const near = (a: number, b: number, tol: number, what: string): void => {
  assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} is not within ${tol} of ${b}`);
};

/** Heights above the floor of the heel's edge and of the ball of the foot, for an ankle the stride placed [m]. */
const sole = (f: FootPlace, stride: Stride): { heel: number; ball: number } => {
  const c = Math.cos(f.rx);
  const s = Math.sin(f.rx);
  const ankle = stride.ankleYM + f.y;
  return {
    heel: ankle - stride.ankleYM * c + stride.heelEdgeM * s,
    ball: ankle - stride.ankleYM * c - stride.ballFwdM * s,
  };
};

/** True when this foot is down at a phase of the cycle. */
const isDown = (phase: number, stride: Stride, lag: number): boolean => {
  const a = ((((phase - lag + Math.PI) % TAU) + TAU) % TAU) - Math.PI;
  return Math.abs(a) <= Math.PI * stride.duty;
};

/** The furthest any ankle sits from its hip over a whole cycle, with the hips' rise and fall and their offset. */
const furthest = (stride: Stride): number => {
  let worst = 0;
  for (let k = 0; k < 720; k += 1) {
    const phase = (k / 720) * TAU;
    // The hips are lowest with a foot under them and highest between two steps.
    const hipY = stride.hipHeightM - stride.bobM * Math.cos(2 * phase);
    for (const lag of [0, Math.PI]) {
      const f = footAt(phase, stride, lag);
      const fore = f.z - PELVIS_FWD_M;
      const up = hipY - (stride.ankleYM + f.y);
      worst = Math.max(worst, Math.sqrt(fore * fore + HIP_OUTSIDE_ANKLE_M ** 2 + up * up));
    }
  }
  return worst;
};

test("standing still, neither foot moves whatever the phase", () => {
  const stride = strideFor(0, 1.3, BODY);
  assert.equal(stride.duty, 1);
  for (let k = 0; k < 24; k += 1) {
    for (const lag of [0, Math.PI]) {
      assert.deepEqual(footAt((k / 24) * TAU, stride, lag), { z: 0, y: 0, rx: 0, toe: 0 });
    }
  }
});

test("a walk keeps each foot down most of the cycle, on the ground, within reach", () => {
  const stride = strideFor(1.0, 1.3, BODY);
  assert.ok(stride.duty > 0.55 && stride.duty < 0.7, `duty ${stride.duty}`);
  assert.equal(stride.run, 0);
  let down = 0;
  const samples = 720;
  for (let k = 0; k < samples; k += 1) {
    const phase = (k / samples) * TAU;
    const f = footAt(phase, stride);
    assert.ok(Math.abs(f.z) <= stride.stanceTravelM / 2 + 0.05, "the foot stays near its touch-down and its toe-off");
    if (isDown(phase, stride, 0)) {
      down += 1;
      const ground = sole(f, stride);
      assert.ok(ground.heel >= -1e-9 && ground.ball >= -1e-9, "nothing on the sole goes under the ground");
      // Heel first, flat, then the heel up over toes that stay down: something is always on the ground.
      near(Math.min(ground.heel, ground.ball), 0, 1e-9, "the part of the sole on the ground");
      near(f.toe, Math.max(0, f.rx), 1e-12, "the toes bend with the rising heel");
    } else {
      // In the air the toes only relax, from the bend they left the ground with.
      assert.ok(f.toe >= 0 && f.toe <= Math.max(0, f.rx) + 1e-12, `toes in the air: ${f.toe} against a roll of ${f.rx}`);
    }
  }
  near(down / samples, stride.duty, 0.005, "share of the cycle a foot is down");
  const swing = 2 * (Math.PI - Math.PI * stride.duty);
  assert.equal(footAt(Math.PI * stride.duty + 0.45 * swing, stride).toe, 0, "the toes are straight by half a swing");
  // A straight leg reaches the furthest ankle: 0.816 m of leg against the distance from hip to ankle.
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
      for (let k = 0; k < 72; k += 1) {
        const phase = (k / 72) * TAU;
        if (!isDown(phase, stride, 0)) continue;
        const ground = sole(footAt(phase, stride), stride);
        assert.ok(ground.heel >= -1e-9 && ground.ball >= -1e-9, `at ${v.toFixed(1)} m/s nothing on the sole goes under the ground`);
      }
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
    near(before.toe, after.toe, 1e-3, "toe bend at the edge");
  }
});

test("the heel rises over the ball of the foot, so a foot at toe-off is not under the ground", () => {
  const stride = strideFor(3.8, 1.3, BODY);
  const at = Math.PI * stride.duty - 1e-6;
  const f = footAt(at, stride);
  assert.ok(f.rx > 0.3, `the heel is up at toe-off: ${f.rx.toFixed(3)} rad`);
  const ground = sole(f, stride);
  near(ground.ball, 0, 1e-9, "the ball of the foot");
  assert.ok(ground.heel > 0.05, `the heel is clear of the ground: ${ground.heel.toFixed(3)} m`);
  // Turning about the ankle instead, as before, put the toe this far under: 0.127 m times the sine of the roll.
  assert.ok(stride.ballFwdM * Math.sin(f.rx) > 0.03);
});
