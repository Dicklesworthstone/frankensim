// Frame mapping and smoothing, headless: NED to scene axes, the model's own
// axes, and a view that eases toward the engine's state without adding motion.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DESIGN_1903, DESIGN_1905 } from "../src/design.ts";
import {
  bodyToWorldRad,
  bodyVectorToScene,
  modelOrigin,
  quaternionFromMatrix,
  smoothView,
  viewFromSnapshot,
  type FlightView,
} from "../src/flightView.ts";
import { K, SNAPSHOT_F64S, decodeSnapshot, type FlightSnapshot } from "../src/kernel/protocol.ts";

const LAUNCH: [number, number, number] = [3, 4.1, -7];

/** An engine-shaped snapshot with the given words set; every other word is 0. */
function snapshot(words: Record<number, number> = {}): ReturnType<typeof decodeSnapshot> {
  const w = new Float64Array(SNAPSHOT_F64S);
  w[K.mass] = 340.2;
  w[K.weight] = 3336.2;
  w[K.latticeWeight] = 1;
  for (const [index, value] of Object.entries(words)) {
    w[Number(index)] = value as number;
  }
  return decodeSnapshot(w);
}

const view1903 = (s: FlightSnapshot): FlightView => viewFromSnapshot(s, LAUNCH, DESIGN_1903);

const near = (a: number, b: number, tol = 1e-12): void =>
  assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b} within ${tol}`);

function rotate(q: readonly [number, number, number, number], v: readonly [number, number, number]): [number, number, number] {
  const [x, y, z, w] = q;
  const [vx, vy, vz] = v;
  // q v q* with v as a pure quaternion.
  const ix = w * vx + y * vz - z * vy;
  const iy = w * vy + z * vx - x * vz;
  const iz = w * vz + x * vy - y * vx;
  const iw = -x * vx - y * vy - z * vz;
  return [ix * w + iw * -x + iy * -z - iz * -y, iy * w + iw * -y + iz * -x - ix * -z, iz * w + iw * -z + ix * -y - iy * -x];
}

test("level flight maps body axes onto the scene's", () => {
  assert.deepEqual(bodyVectorToScene([1, 0, 0], 0, 0, 0), [1, 0, 0]); // nose along the flight line
  assert.deepEqual(bodyVectorToScene([0, 1, 0], 0, 0, 0), [0, 0, 1]); // right wing toward scene +z
  assert.deepEqual(bodyVectorToScene([0, 0, 1], 0, 0, 0), [0, -1, 0]); // body down is scene down
});

test("nose-up pitch raises the nose and right-roll drops the right wing", () => {
  const nose = bodyVectorToScene([1, 0, 0], 0, 0.2, 0);
  near(nose[0], Math.cos(0.2));
  near(nose[1], Math.sin(0.2));
  near(nose[2], 0);
  const right = bodyVectorToScene([0, 1, 0], 0.3, 0, 0);
  near(right[0], 0);
  near(right[1], -Math.sin(0.3));
  near(right[2], Math.cos(0.3));
  const yawed = bodyVectorToScene([1, 0, 0], 0, 0, 0.5);
  near(yawed[0], Math.cos(0.5));
  near(yawed[1], 0);
  near(yawed[2], Math.sin(0.5));
});

test("the attitude quaternion turns the body axes exactly as the rotation matrix does", () => {
  for (const [roll, pitch, yaw] of [
    [0, 0, 0],
    [0.3, 0.2, -0.4],
    [1.2, -1.1, 2.9],
    [3.1, 0.01, -3.1],
    [-2.2, 1.5, 0.2],
  ] as const) {
    const world = bodyToWorldRad(roll, pitch, yaw);
    const q = quaternionFromMatrix(world);
    near(Math.hypot(...q), 1);
    // Each column of the body-to-NED matrix is where that body axis points in the world.
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as const;
    for (let a = 0; a < 3; a += 1) {
      const turned = rotate(q, axes[a] as readonly [number, number, number]);
      for (let i = 0; i < 3; i += 1) near(turned[i]!, world[i][a]!, 1e-9);
    }
  }
});

test("the view's orientation puts the model's nose, up and left where the attitude says", () => {
  // The model's nose is its own +z, its up is +y and its +x points left.
  for (const [roll, pitch, yaw] of [
    [0, 0, 0],
    [0.3, 0.2, -0.4],
    [1.2, -1.1, 2.9],
    [3.1, 0.01, -3.1],
    [-2.2, 1.5, 0.2],
  ] as const) {
    const view = view1903(snapshot({ [K.roll]: roll, [K.pitch]: pitch, [K.yaw]: yaw }));
    const world = bodyToWorldRad(roll, pitch, yaw);
    const toScene = (ned: readonly [number, number, number]): [number, number, number] => [ned[0], -ned[2], ned[1]];
    const column = (a: number): [number, number, number] => [world[0][a]!, world[1][a]!, world[2][a]!];
    const negate = (v: [number, number, number]): [number, number, number] => [-v[0], -v[1], -v[2]];
    const nose = toScene(column(0));
    const up = toScene(negate(column(2)));
    const left = toScene(negate(column(1)));
    const expect = (got: [number, number, number], want: [number, number, number]): void => {
      for (let i = 0; i < 3; i += 1) near(got[i]!, want[i]!, 1e-9);
    };
    expect(rotate(view.orientation, [0, 0, 1]), nose);
    expect(rotate(view.orientation, [0, 1, 0]), up);
    expect(rotate(view.orientation, [1, 0, 0]), left);
  }
});

test("the view hangs the drawn aircraft from the centre of gravity the engine flies", () => {
  // The middle of the wing cell lies behind the pilot's weight and above it.
  const [forward, , down] = modelOrigin(DESIGN_1903);
  near(forward, 0.594 - 1.981 / 2);
  near(down, 0.6 - 1.89 / 2);
  const level = view1903(snapshot({ [K.timeS]: 2, [K.posX]: 10, [K.posY]: 2, [K.posZ]: -5 }));
  near(level.position[0], LAUNCH[0] + 10 + forward);
  near(level.position[1], LAUNCH[1] + 5 - down);
  near(level.position[2], LAUNCH[2] + 2);
  // Nose-up 90 degrees: what was behind the centre of gravity is under it, and what was above is behind it.
  const vertical = view1903(snapshot({ [K.posZ]: -5, [K.pitch]: Math.PI / 2 }));
  near(vertical.position[0], LAUNCH[0] + down, 1e-9);
  near(vertical.position[1], LAUNCH[1] + 5 + forward, 1e-9);
  // Weight moved forward leaves the aircraft behind it.
  near(modelOrigin({ ...DESIGN_1905, cgForwardM: 0.1 })[0], modelOrigin(DESIGN_1905)[0] - 0.1);
});

test("the view copies the engine's control and state readings", () => {
  const v = view1903(
    snapshot({ [K.timeS]: 7.5, [K.canardApplied]: 0.21, [K.warpCommanded]: -0.05, [K.omegaProp]: 38, [K.airspeed]: 14, [K.velX]: 13, [K.velZ]: -1, [K.onRail]: 1, [K.skidInContact]: 0 }),
  );
  assert.equal(v.timeS, 7.5);
  assert.equal(v.canardRad, 0.21);
  assert.equal(v.warpRad, -0.05);
  assert.equal(v.omegaPropRadS, 38);
  assert.equal(v.airspeedMps, 14);
  near(v.groundSpeedMps, Math.hypot(13, 0, -1));
  assert.deepEqual([v.onRail, v.railReleased, v.skidInContact], [true, false, false]);
});

test("the view carries the engine's wind, and a gust reaches it over about a step", () => {
  const steady = view1903(snapshot({ [K.windX]: -12, [K.alpha]: 0.1 }));
  assert.deepEqual(steady.windMps, [-12, 0]);
  assert.equal(steady.alphaRad, 0.1);
  const gust = view1903(snapshot({ [K.windX]: -15, [K.windY]: 2, [K.windZ]: 9 }));
  assert.deepEqual(gust.windMps, [-15, 2], "along the flight line and toward the right; the vertical part is not scenery");
  const mid = smoothView(steady, gust, 1 / 60, 0.05);
  assert.ok(mid.windMps[0] < -12 && mid.windMps[0] > -15 && mid.windMps[1] > 0 && mid.windMps[1] < 2);
  const done = smoothView(steady, gust, 10, 0.05);
  near(done.windMps[0], -15, 1e-6);
  near(done.windMps[1], 2, 1e-6);
});

test("smoothing moves the view toward the engine without overshooting and takes the flags", () => {
  const from = view1903(snapshot({ [K.timeS]: 0, [K.posX]: 0, [K.canardApplied]: 0 }));
  const to = view1903(snapshot({ [K.timeS]: 1, [K.posX]: 3, [K.canardApplied]: 0.3, [K.onRail]: 0, [K.skidInContact]: 1 }));
  const mid = smoothView(from, to, 1 / 60, 0.05);
  assert.ok(mid.position[0] > from.position[0] && mid.position[0] < to.position[0]);
  near(Math.hypot(...mid.orientation), 1);
  assert.equal(mid.timeS, 1, "time never runs backwards");
  assert.deepEqual([mid.onRail, mid.skidInContact], [false, true], "the flags are the engine's at once while the pose eases: a release or a touch is not a pose");
  const done = smoothView(from, to, 10, 0.05);
  near(done.position[0], to.position[0], 1e-6);
  near(done.canardRad, 0.3, 1e-6);
  assert.deepEqual([done.onRail, done.skidInContact], [false, true]);
  const flipped: FlightView = { ...to, orientation: [-to.orientation[0], -to.orientation[1], -to.orientation[2], -to.orientation[3]] };
  // q and -q are one rotation: the view must not swing the long way round.
  const a = smoothView(from, to, 1 / 60, 0.05);
  const b = smoothView(from, flipped, 1 / 60, 0.05);
  for (let i = 0; i < 3; i += 1) near(a.orientation[i]!, b.orientation[i]!, 1e-9);
  near(a.orientation[3]!, b.orientation[3]!, 1e-9);
  const snapped = smoothView(from, to, Number.NaN, 0.05);
  near(snapped.position[0], to.position[0], 1e-6);
});
