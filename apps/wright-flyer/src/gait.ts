// Foot placement for a person moving along the ground, for the kitchen lab's people
// (apps/kitchen-web/src/three/models/people.ts), whose legs reach wherever a pose puts
// the ankles. A stride here says where each ankle is over the cycle. Pure arithmetic, no
// THREE, so it is checked headless (test/gait.test.ts).
//
// Body frame of the kitchen people: y up, forward +z, the person's left at +x.

/** One ankle over the cycle, from where it stands still. */
export interface FootPlace {
  /** Fore and aft [m], forward positive. */
  readonly z: number;
  /** Height [m]. */
  readonly y: number;
  /** Turn about +x [rad]: positive tips the toe down, negative lifts it. */
  readonly rx: number;
}

/** The numbers of a body a stride depends on. */
export interface StrideBody {
  /** Metres per unit of the kitchen people's reference body. */
  readonly scale: number;
  /** Thigh plus shin [m]. */
  readonly legM: number;
  /** Heights standing [m]. */
  readonly hipYM: number;
  readonly ankleYM: number;
}

/** One stride. */
export interface Stride {
  /** Cycle time [s]. */
  readonly periodS: number;
  /** How far the body travels while one foot is down [m]. */
  readonly stanceTravelM: number;
  /** Fraction of the cycle a foot is down: under one half there is a flight phase, a run. */
  readonly duty: number;
  /** 0 at a walk, 1 at a full run. */
  readonly run: number;
  /** The hips' height [m]: low enough that a straight leg reaches either end of the stance. */
  readonly hipHeightM: number;
  /** The swing foot's rise [m]. */
  readonly liftM: number;
  /** The hips' rise and fall [m], lowest when a foot is under them. */
  readonly bobM: number;
}

const clamp01 = (x: number): number => Math.min(1, Math.max(0, x));

const smooth = (x: number): number => {
  const u = clamp01(x);
  return u * u * (3 - 2 * u);
};

/** A phase about a foot's mid-stance, in [-pi, pi). */
const wrap = (phaseRad: number): number => {
  const tau = 2 * Math.PI;
  return ((((phaseRad + Math.PI) % tau) + tau) % tau) - Math.PI;
};

/**
 * The stride a body settles into at a steady speed and cadence. A foot is down for most of
 * a walking cycle and a third of a running one; the hips drop only as far as the stance's
 * ends demand, so a straight leg still reaches the foot at touch-down and at toe-off.
 */
export function strideFor(speedMps: number, cadenceHz: number, body: StrideBody): Stride {
  const periodS = 1 / Math.max(cadenceHz, 0.2);
  const travelM = Math.max(0, speedMps) * periodS;
  // The foot reaches no further than this from the hip, fore or aft.
  const reachM = 0.4 * body.scale;
  const half = Math.min(0.31 * travelM, reachM);
  const stanceTravelM = 2 * half;
  const duty = travelM > 1e-6 ? Math.min(1, stanceTravelM / travelM) : 1;
  const run = clamp01((0.5 - duty) / 0.3);
  // The hip height at which that reach is the leg's full stretch, and no higher than standing.
  const stretchM = Math.sqrt(Math.max(0.3 * body.legM * body.legM, body.legM * body.legM - half * half));
  const hipHeightM = Math.min(body.hipYM - 0.008 * body.scale, body.ankleYM + stretchM - 0.012 * body.scale);
  return {
    periodS,
    stanceTravelM,
    duty,
    run,
    hipHeightM,
    liftM: (0.03 + 0.12 * run) * body.scale,
    bobM: (0.006 + 0.02 * run) * body.scale,
  };
}

/**
 * Where one ankle is at a phase of the cycle. Phase 0 is the foot under the hips, mid-stance;
 * it is down from -duty·pi to +duty·pi and swings round the rest of the way. The other foot
 * is the same cycle, half a turn behind (`lagRad` of pi).
 */
export function footAt(phaseRad: number, stride: Stride, lagRad = 0): FootPlace {
  const half = stride.stanceTravelM / 2;
  if (stride.duty >= 1) {
    return { z: 0, y: 0, rx: 0 };
  }
  const a = wrap(phaseRad - lagRad);
  const stanceHalf = Math.PI * stride.duty;
  // How far the foot rolls at a walk and at a run: heel first, toe last.
  const roll = 0.45 + 0.55 * stride.run;
  if (Math.abs(a) <= stanceHalf) {
    // Stance: the foot is still and the body passes over it.
    const u = a / stanceHalf;
    let rx = 0;
    if (u < -0.45) {
      rx = -0.25 * roll * (1 - smooth((u + 1) / 0.55));
    } else if (u > 0.45) {
      rx = 0.55 * roll * smooth((u - 0.45) / 0.55);
    }
    return { z: -u * half, y: 0, rx };
  }
  // Swing: fore and up, easing out of toe-off and into touch-down.
  const swing = 2 * (Math.PI - stanceHalf);
  const s = a > 0 ? (a - stanceHalf) / swing : (a + 2 * Math.PI - stanceHalf) / swing;
  return {
    z: -half + 2 * half * smooth(s),
    y: stride.liftM * Math.sin(Math.PI * s),
    rx: 0.55 * roll * (1 - s) - 0.25 * roll * s,
  };
}
