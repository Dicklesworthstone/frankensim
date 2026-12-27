// Flight view: PURE mapping from the engine's snapshot to what the scene draws.
// The engine owns every physical quantity; this module only changes frames
// (NED to scene axes) and smooths between engine steps. It never adds motion of
// its own. No three.js, no DOM: every function runs headless in the tests.

import { MACHINES, onChord, parked, type Place } from "./airframe/machines.ts";
import { type Design, elevatorScale } from "./design.ts";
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

/** The airframe model's origin, half-way between the wings at the middle of their chord, from the CG in body axes [m]: forward, right, down. */
export function modelOrigin(design: Design): Vec3 {
  const { chordM, gapM, cgBehindM, cgAboveM } = MACHINES[design.year];
  return [cgBehindM - design.cgForwardM - chordM / 2, 0, cgAboveM - gapM / 2];
}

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

/** The outermost points of each part of a drawn airframe, from the CG in body axes [m]: forward, right, down. */
export type Outline = Readonly<Record<string, readonly Vec3[]>>;

/** The outline of an aircraft. The skids are left out: the engine gives them their force. The propellers are too: the skids reach the sand before them. */
export function outlineOf(design: Design): Outline {
  const machine = MACHINES[design.year];
  const { chordM, gapM, elevator, rudder } = machine;
  const from = (forwardM: number, asideM: number, belowM: number): Vec3 => [
    forwardM + machine.cgBehindM - design.cgForwardM,
    asideM,
    belowM + machine.cgAboveM,
  ];
  const place = (at: Place, asideM: number): Vec3 => {
    const [forwardM, belowM] = onChord(machine, at);
    return from(forwardM, asideM, belowM);
  };
  /** The leading and the trailing edge of a wing, somewhere along its span. */
  const edges = (asideM: number, belowM: number): Vec3[] => [from(0, asideM, belowM), from(-chordM, asideM, belowM)];
  const tip = machine.spanM / 2;
  const size = elevatorScale(design);
  const half = (elevator.spanM * size) / 2;
  const front = elevator.at[0] + (elevator.chordM * size) / 4;
  return {
    "left wing": edges(-tip, design.wingDroopM),
    "right wing": edges(tip, design.wingDroopM),
    "lower wing": edges(0, 0),
    "upper wing": [...edges(-tip, design.wingDroopM - gapM), ...edges(tip, design.wingDroopM - gapM), ...edges(0, -gapM)],
    elevator: [-1, 1].flatMap((up) => [-half, half].map((aside) => place([front, elevator.at[1] + (up * elevator.gapM) / 2], aside))),
    rudder: [-1, 1].flatMap((up) => [-1, 1].map((side) => place([rudder.at[0] - rudder.chordM / 2, rudder.at[1] + (up * rudder.heightM) / 2], (side * rudder.spacingM) / 2))),
  };
}

/** The part of the airframe that is deepest below the sand, the skids left out, and its depth [m]. Null while every part is above it. */
export function deepestPart(s: FlightSnapshot, outline: Outline): { part: string; depthM: number } | null {
  const down = bodyToWorldRad(...s.eulerRad)[2];
  let deepest: { part: string; depthM: number } | null = null;
  for (const [part, points] of Object.entries(outline)) {
    for (const [forward, right, below] of points) {
      const depthM = s.posNed[2] + down[0] * forward + down[1] * right + down[2] * below;
      if (depthM > (deepest?.depthM ?? 0)) {
        deepest = { part, depthM };
      }
    }
  }
  return deepest;
}

/** The drawn aircraft's place and attitude with its CG at `cgNed` from the rail head. `launch` is the rail head in scene axes. */
function placeModel(cgNed: Vec3, eulerRad: Vec3, launch: Vec3, design: Design): Pick<FlightView, "position" | "orientation"> {
  const world = bodyToWorldRad(...eulerRad);
  const [x, y, z] = mulVec(NED_TO_SCENE, mulVec(world, modelOrigin(design)));
  return {
    position: [launch[0] + cgNed[0] + x, launch[1] - cgNed[2] + y, launch[2] + cgNed[1] + z],
    orientation: quaternionFromMatrix(mul3(NED_TO_SCENE, mul3(world, MODEL_TO_BODY))),
  };
}

/** The drawn aircraft waiting on its truck at the rail head: where the engine's first frame has it, so that frame does not move it. */
export function parkedModel(launch: Vec3, design: Design): Pick<FlightView, "position" | "orientation"> {
  const { heightM, pitchRad } = parked(MACHINES[design.year], design.cgForwardM);
  return placeModel([0, 0, -heightM], [0, pitchRad, 0], launch, design);
}

/** The scene view of one engine snapshot of that design. `launch` is the rail head in scene axes. */
export function viewFromSnapshot(s: FlightSnapshot, launch: Vec3, design: Design): FlightView {
  return {
    ...placeModel(s.posNed, s.eulerRad, launch, design),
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
  return blendView(prev, target, 1 - Math.exp(-dt / Math.max(tauS, 1e-3)));
}

/** The view a share `t` of the way from one state to another; its clock and its contacts are the later one's. */
export function blendView(prev: FlightView, target: FlightView, t: number): FlightView {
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
