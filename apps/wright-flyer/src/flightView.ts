// Flight view: PURE mapping from the engine's snapshot to what the scene draws.
// The engine owns every physical quantity; this module only changes frames
// (NED to scene axes) and smooths between engine steps. It never adds motion of
// its own. No three.js, no DOM: every function runs headless in the tests.

import type { FlightSnapshot } from "./kernel/protocol.ts";

/** The scene's drawing of the aircraft at one instant. */
export interface FlightView {
  /** Airframe-model origin in scene axes [m]: x along the flight line, y up, z toward the aircraft's right. */
  position: [number, number, number];
  /** Airframe-model-to-scene rotation as a unit quaternion `[x, y, z, w]`. */
  orientation: [number, number, number, number];
  /** Canard deflection [rad], as the engine applied it. */
  canardRad: number;
  /** Wing-warp command [rad], as the engine holds it. */
  warpRad: number;
  /** Propeller shaft speed [rad/s]. */
  omegaPropRadS: number;
  /** Airspeed [m/s]. */
  airspeedMps: number;
  /** Ground speed [m/s]. */
  groundSpeedMps: number;
  /** Angle of attack [rad]. */
  alphaRad: number;
  /** The engine's wind over the ground at the aircraft, gusts included [m/s]: along the flight line, and toward the aircraft's right. */
  windMps: [number, number];
  /** Simulated time [s]. */
  timeS: number;
  onRail: boolean;
  railReleased: boolean;
  skidInContact: boolean;
}

type Vec3 = readonly [number, number, number];
type Mat3 = readonly [Vec3, Vec3, Vec3];

/** World NED (x forward, y right, z down) to scene (x forward, y up, z right). */
const NED_TO_SCENE: Mat3 = [
  [1, 0, 0],
  [0, 0, -1],
  [0, 1, 0],
];

/** Airframe-model axes to body FRD: the model's nose is +z and its up is +y, so its +x points left. */
const MODEL_TO_BODY: Mat3 = [
  [0, 0, 1],
  [-1, 0, 0],
  [0, -1, 0],
];

/**
 * The airframe model's origin sits this far below the CG [m]: its skid feet are
 * 1.2 m under its origin, and the engine's card puts the CG 1.35 m above the skids.
 */
export const MODEL_ORIGIN_BELOW_CG_M = 0.15;

/**
 * Where the engine's card parks the aircraft on its launch rail, restated for the scene as `SCENARIO_INFO`
 * restates the launches (`FlyerDynamicCard`): the CG 2.4 m above the sand (`rail_cg_height_m`), the skids 1.35 m
 * below it (`skid_drop_m`), and the launch truck's static sag under the aircraft's weight, `m g / 4k` for 340.2 kg
 * on four 60 kN/m supports.
 */
const RAIL_CG_HEIGHT_M = 2.4;
const SKID_DROP_M = 1.35;
const TRUCK_SAG_M = (340.2 * 9.80665) / (4 * 60_000);

/** Height of the airframe model's origin above the sand while the aircraft waits on its launch rail [m]: where the engine's first frame puts it, so that frame does not lift it. */
export const PARKED_ORIGIN_HEIGHT_M = RAIL_CG_HEIGHT_M - MODEL_ORIGIN_BELOW_CG_M - TRUCK_SAG_M;

/** Height of the skids above the sand on the launch truck [m]: the truck is drawn up to them. */
export const TRUCK_SKID_HEIGHT_M = RAIL_CG_HEIGHT_M - SKID_DROP_M - TRUCK_SAG_M;

function mul3(a: Mat3, b: Mat3): Mat3 {
  const row = (r: Vec3): Vec3 => [
    r[0] * b[0][0] + r[1] * b[1][0] + r[2] * b[2][0],
    r[0] * b[0][1] + r[1] * b[1][1] + r[2] * b[2][1],
    r[0] * b[0][2] + r[1] * b[1][2] + r[2] * b[2][2],
  ];
  return [row(a[0]), row(a[1]), row(a[2])];
}

function mulVec(m: Mat3, v: Vec3): Vec3 {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

/** Body-FRD-to-world-NED rotation matrix of ZYX Euler angles (roll, pitch, yaw) [rad]. */
export function bodyToWorldRad(roll: number, pitch: number, yaw: number): Mat3 {
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  return [
    [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
    [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
    [-sp, sr * cp, cr * cp],
  ];
}

/** Unit quaternion `[x, y, z, w]` of a proper rotation matrix (Shepperd's method). */
export function quaternionFromMatrix(m: Mat3): [number, number, number, number] {
  const trace = m[0][0] + m[1][1] + m[2][2];
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    return [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s];
  }
  if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    const s = Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2;
    return [0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s];
  }
  if (m[1][1] > m[2][2]) {
    const s = Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2;
    return [(m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s];
  }
  const s = Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2;
  return [
    (m[0][2] + m[2][0]) / s,
    (m[1][2] + m[2][1]) / s,
    0.25 * s,
    (m[1][0] - m[0][1]) / s,
  ];
}

/** Rotate a body-FRD vector into scene axes for one attitude. */
export function bodyVectorToScene(v: Vec3, roll: number, pitch: number, yaw: number): Vec3 {
  return mulVec(NED_TO_SCENE, mulVec(bodyToWorldRad(roll, pitch, yaw), v));
}

/** The scene view of one engine snapshot. `launch` is the rail head in scene axes. */
export function viewFromSnapshot(s: FlightSnapshot, launch: Vec3): FlightView {
  const [roll, pitch, yaw] = s.eulerRad;
  const world = bodyToWorldRad(roll, pitch, yaw);
  // The model origin hangs below the CG along the body's down axis.
  const originDrop = mulVec(NED_TO_SCENE, mulVec(world, [0, 0, MODEL_ORIGIN_BELOW_CG_M]));
  return {
    position: [
      launch[0] + s.posNed[0] + originDrop[0],
      launch[1] - s.posNed[2] + originDrop[1],
      launch[2] + s.posNed[1] + originDrop[2],
    ],
    orientation: quaternionFromMatrix(mul3(NED_TO_SCENE, mul3(world, MODEL_TO_BODY))),
    canardRad: s.canardApplied,
    warpRad: s.warpCommanded,
    omegaPropRadS: s.omegaProp,
    airspeedMps: s.airspeed,
    groundSpeedMps: Math.hypot(s.velNed[0], s.velNed[1], s.velNed[2]),
    alphaRad: s.alpha,
    windMps: [s.windNed[0], s.windNed[1]],
    timeS: s.timeS,
    onRail: s.onRail,
    railReleased: s.railReleased,
    skidInContact: s.skidInContact,
  };
}

/**
 * Move `prev` toward `target` by a frame-rate independent share `1 - exp(-dt / tau)`.
 * Position, angles and readouts blend linearly and the orientation blends along the
 * shortest arc. The flags are the target's at once: they are facts about the engine's
 * last accepted step, not a pose to ease. A non-finite or huge `dt` snaps.
 */
export function smoothView(prev: FlightView, target: FlightView, dtS: number, tauS: number): FlightView {
  const dt = Number.isFinite(dtS) ? Math.min(Math.max(dtS, 0), 1) : 1;
  const t = 1 - Math.exp(-dt / Math.max(tauS, 1e-3));
  const p = prev.orientation;
  const q = target.orientation;
  // q and -q are the same rotation: blend along the shorter arc.
  const sign = p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0 ? -1 : 1;
  const ox = p[0] + (sign * q[0] - p[0]) * t;
  const oy = p[1] + (sign * q[1] - p[1]) * t;
  const oz = p[2] + (sign * q[2] - p[2]) * t;
  const ow = p[3] + (sign * q[3] - p[3]) * t;
  const norm = Math.hypot(ox, oy, oz, ow) || 1;

  return {
    position: [
      prev.position[0] + (target.position[0] - prev.position[0]) * t,
      prev.position[1] + (target.position[1] - prev.position[1]) * t,
      prev.position[2] + (target.position[2] - prev.position[2]) * t,
    ],
    orientation: [ox / norm, oy / norm, oz / norm, ow / norm],
    canardRad: prev.canardRad + (target.canardRad - prev.canardRad) * t,
    warpRad: prev.warpRad + (target.warpRad - prev.warpRad) * t,
    omegaPropRadS: prev.omegaPropRadS + (target.omegaPropRadS - prev.omegaPropRadS) * t,
    airspeedMps: prev.airspeedMps + (target.airspeedMps - prev.airspeedMps) * t,
    groundSpeedMps: prev.groundSpeedMps + (target.groundSpeedMps - prev.groundSpeedMps) * t,
    alphaRad: prev.alphaRad + (target.alphaRad - prev.alphaRad) * t,
    windMps: [
      prev.windMps[0] + (target.windMps[0] - prev.windMps[0]) * t,
      prev.windMps[1] + (target.windMps[1] - prev.windMps[1]) * t,
    ],
    timeS: Math.max(prev.timeS, target.timeS),
    // A release, a touch or a rest changes the scene in the frame the engine reports it. Eased with the
    // pose they never changed: frame by frame the share is never complete, so the pose stays about one
    // step behind, and the scene read "on the rail" for the whole flight.
    onRail: target.onRail,
    railReleased: target.railReleased,
    skidInContact: target.skidInContact,
  };
}
