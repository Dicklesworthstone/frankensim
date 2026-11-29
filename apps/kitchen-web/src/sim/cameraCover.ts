/**
 * What cameras see of the cooks' hands at work (chapter 07, the camera figure): the geometry and the sums, apart from
 * the scene. A moment of the morning is a set of solids, the cooks' bodies as capsules round their bones and the
 * kitchen's pieces as boxes (some turned: a combi's door standing open), and each cook's hands as a few points. A
 * camera sees a point when the point is in its frame and the straight line from its lens to the point meets none of
 * the solids; it sees a hand when it sees most of the hand's points. Two pictures of a hand fix where it is in space,
 * to within how far a pixel's error on each moves the place where their two sight lines cross.
 */

/** A capsule's floats: its axis from a to b, its radius, and its tag (cook · TAG_N + part). */
export const CAP = 8;
/** A box's floats: its centre, its three axes (unit vectors), and its half sizes along them. */
export const BOX = 15;
export const TAG_N = 16;
/** The parts of a cook's body, each a capsule. */
export const PART = { torsoL: 0, torsoR: 1, head: 2, upperL: 3, upperR: 4, foreL: 5, foreR: 6, handL: 7, handR: 8, thighL: 9, thighR: 10, shinL: 11, shinR: 12 } as const;
/** Points on a hand: the wrist, the palm and the fingertips. */
export const HAND_PTS = 3;
/** Of a hand's points, how many a camera must see to see the hand. */
export const HAND_SEEN = 2;
/** A sight line to a hand that goes into the hand's own forearm only in its last few centimetres is not blocked by it:
 * the forearm joins the hand at the wrist, so every line to the wrist ends in it. One that goes in sooner, down the
 * sleeve towards the hand, is. */
export const WRIST_M = 0.06;
/** The stations a hand can be at work at. */
export const STATIONS = 3;

/** One moment of the morning: its moving solids, and each hand's points and station. Hand k is cook k >> 1's, the
 * left (k even) or the right. `at[k]` is the station the hand is at work at, or -1 when its cook is not at work. */
export interface Moment {
  caps: Float32Array;
  nCap: number;
  boxes: Float32Array;
  nBox: number;
  hands: Float32Array;
  at: Int8Array;
}

/** The solids that never move, as boxes. */
export interface Fixed {
  boxes: Float32Array;
  n: number;
}

/** A camera: where its lens is, and its view-projection matrix (column-major, as three.js keeps it). */
export interface Cam {
  at: readonly [number, number, number];
  vp: ArrayLike<number>;
}

/** Whether the point is in the camera's frame (between its near and far planes too). */
export function inFrame(vp: ArrayLike<number>, x: number, y: number, z: number): boolean {
  const w = vp[3]! * x + vp[7]! * y + vp[11]! * z + vp[15]!;
  if (!(w > 0)) return false;
  const cx = vp[0]! * x + vp[4]! * y + vp[8]! * z + vp[12]!;
  const cy = vp[1]! * x + vp[5]! * y + vp[9]! * z + vp[13]!;
  const cz = vp[2]! * x + vp[6]! * y + vp[10]! * z + vp[14]!;
  return Math.abs(cx) <= w && Math.abs(cy) <= w && cz >= -w && cz <= w;
}

/**
 * How near the segment o→p comes to the segment a→b: the squared distance, and where along o→p (0 at o, 1 at p) the
 * nearest point is (Ericson, Real-Time Collision Detection, 5.1.9).
 */
export function segSeg(ox: number, oy: number, oz: number, px: number, py: number, pz: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number): { d2: number; s: number } {
  const d1x = px - ox;
  const d1y = py - oy;
  const d1z = pz - oz;
  const d2x = bx - ax;
  const d2y = by - ay;
  const d2z = bz - az;
  const rx = ox - ax;
  const ry = oy - ay;
  const rz = oz - az;
  const a = d1x * d1x + d1y * d1y + d1z * d1z;
  const e = d2x * d2x + d2y * d2y + d2z * d2z;
  const f = d2x * rx + d2y * ry + d2z * rz;
  const EPS = 1e-12;
  let s = 0;
  let t = 0;
  if (a <= EPS && e <= EPS) {
    s = t = 0;
  } else if (a <= EPS) {
    t = clamp01(f / e);
  } else {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= EPS) {
      s = clamp01(-c / a);
    } else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const den = a * e - b * b;
      s = den > EPS * a * e ? clamp01((b * f - c * e) / den) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp01(-c / a);
      } else if (t > 1) {
        t = 1;
        s = clamp01((b - c) / a);
      }
    }
  }
  const qx = rx + d1x * s - d2x * t;
  const qy = ry + d1y * s - d2y * t;
  const qz = rz + d1z * s - d2z * t;
  return { d2: qx * qx + qy * qy + qz * qz, s };
}

/** Where along o→p (0 to 1) it first enters box i of `b`, or -1 if it never does. A segment starting inside enters
 * at 0, and one ending inside still enters. */
export function segBox(ox: number, oy: number, oz: number, px: number, py: number, pz: number, b: Float32Array, i: number): number {
  const k = i * BOX;
  const dx = px - ox;
  const dy = py - oy;
  const dz = pz - oz;
  const rx = ox - b[k]!;
  const ry = oy - b[k + 1]!;
  const rz = oz - b[k + 2]!;
  let t0 = 0;
  let t1 = 1;
  for (let ax = 0; ax < 3; ax++) {
    const ux = b[k + 3 + ax * 3]!;
    const uy = b[k + 4 + ax * 3]!;
    const uz = b[k + 5 + ax * 3]!;
    const h = b[k + 12 + ax]!;
    const o = rx * ux + ry * uy + rz * uz;
    const d = dx * ux + dy * uy + dz * uz;
    if (Math.abs(d) < 1e-12) {
      if (Math.abs(o) > h) return -1;
      continue;
    }
    let a = (-h - o) / d;
    let c = (h - o) / d;
    if (a > c) [a, c] = [c, a];
    if (a > t0) t0 = a;
    if (c < t1) t1 = c;
    if (t0 > t1) return -1;
  }
  return t0;
}

/**
 * How far along the ray from o, in the unit direction u, it goes into the capsule from a to b of radius r: through its
 * round side, or one of its ends; 0 starting inside it; -1 missing it.
 */
export function capIn(ox: number, oy: number, oz: number, ux: number, uy: number, uz: number, ax: number, ay: number, az: number, bx: number, by: number, bz: number, r: number): number {
  const sphere = (cx: number, cy: number, cz: number) => {
    const wx = ox - cx;
    const wy = oy - cy;
    const wz = oz - cz;
    const b = ux * wx + uy * wy + uz * wz;
    const c = wx * wx + wy * wy + wz * wz - r * r;
    if (c <= 0) return 0;
    const h = b * b - c;
    return h < 0 || b > 0 ? -1 : -b - Math.sqrt(h);
  };
  const ex = bx - ax;
  const ey = by - ay;
  const ez = bz - az;
  const wx = ox - ax;
  const wy = oy - ay;
  const wz = oz - az;
  const ee = ex * ex + ey * ey + ez * ez;
  const eu = ex * ux + ey * uy + ez * uz;
  const ew = ex * wx + ey * wy + ez * wz;
  const uw = ux * wx + uy * wy + uz * wz;
  const ww = wx * wx + wy * wy + wz * wz;
  const A = ee - eu * eu;
  if (A > 1e-12 * Math.max(ee, 1e-12)) {
    const B = ee * uw - ew * eu;
    const C = ee * ww - ew * ew - r * r * ee;
    const h = B * B - A * C;
    if (h < 0) return -1;
    const t = (-B - Math.sqrt(h)) / A;
    const y = ew + t * eu;
    if (y > 0 && y < ee) return Math.max(0, t);
  }
  // Past the round side's span (or along the axis): the end spheres, the nearer that the ray goes into.
  const t0 = sphere(ax, ay, az);
  const t1 = sphere(bx, by, bz);
  return t0 < 0 ? t1 : t1 < 0 ? t0 : Math.min(t0, t1);
}

/**
 * Where along the sight line from `o` to the point `p` the nearest solid stands in its way (0 to 1), or -1 when it is
 * clear. `hand` and `fore` are the tags of the hand the point is on and of its forearm: the hand's own capsule never
 * counts, its forearm only where the line goes into it short of the last WRIST_M. `first`: find the nearest, not just
 * any.
 */
export function blockAt(o: readonly number[] | Float32Array, px: number, py: number, pz: number, m: Moment, fixed: Fixed, hand: number, fore: number, first = false): number {
  const ox = o[0]!;
  const oy = o[1]!;
  const oz = o[2]!;
  const len = Math.hypot(px - ox, py - oy, pz - oz);
  const wristS = len > 0 ? 1 - WRIST_M / len : 0;
  const il = 1 / Math.max(len, 1e-9);
  const ux = (px - ox) * il;
  const uy = (py - oy) * il;
  const uz = (pz - oz) * il;
  let best = -1;
  const c = m.caps;
  for (let i = 0; i < m.nCap; i++) {
    const k = i * CAP;
    const tag = c[k + 7]!;
    if (tag === hand) continue;
    const r = c[k + 6]!;
    const q = segSeg(ox, oy, oz, px, py, pz, c[k]!, c[k + 1]!, c[k + 2]!, c[k + 3]!, c[k + 4]!, c[k + 5]!);
    if (q.d2 >= r * r) continue;
    // Where the line went in.
    const tIn = capIn(ox, oy, oz, ux, uy, uz, c[k]!, c[k + 1]!, c[k + 2]!, c[k + 3]!, c[k + 4]!, c[k + 5]!, r);
    const s = Math.max(0, tIn < 0 ? q.s : tIn * il);
    if (tag === fore && s > wristS) continue;
    if (!first) return s;
    if (best < 0 || s < best) best = s;
  }
  for (const [b, n] of [
    [m.boxes, m.nBox],
    [fixed.boxes, fixed.n],
  ] as const) {
    for (let i = 0; i < n; i++) {
      const s = segBox(ox, oy, oz, px, py, pz, b, i);
      if (s < 0) continue;
      if (!first) return s;
      if (best < 0 || s < best) best = s;
    }
  }
  return best;
}

/** The hands a camera sees at moment m: bit k for hand k, of `hands` hands. Only hands at work are looked at unless
 * `all`. */
export function handsSeen(cam: Cam, m: Moment, fixed: Fixed, hands: number, all = false): number {
  let bits = 0;
  for (let k = 0; k < hands; k++) {
    if (!all && m.at[k]! < 0) continue;
    if (handSeen(cam, m, fixed, k)) bits |= 1 << k;
  }
  return bits;
}

/** Whether a camera sees hand k at moment m: at least HAND_SEEN of its points in frame and clear. */
export function handSeen(cam: Cam, m: Moment, fixed: Fixed, k: number): boolean {
  const cook = k >> 1;
  const right = (k & 1) === 1;
  const hand = cook * TAG_N + (right ? PART.handR : PART.handL);
  const fore = cook * TAG_N + (right ? PART.foreR : PART.foreL);
  let n = 0;
  for (let j = 0; j < HAND_PTS; j++) {
    const q = (k * HAND_PTS + j) * 3;
    const x = m.hands[q]!;
    const y = m.hands[q + 1]!;
    const z = m.hands[q + 2]!;
    if (!inFrame(cam.vp, x, y, z)) continue;
    if (blockAt(cam.at as readonly number[], x, y, z, m, fixed, hand, fore) >= 0) continue;
    n++;
    if (n >= HAND_SEEN) return true;
    // The rest cannot make up the number.
    if (n + (HAND_PTS - 1 - j) < HAND_SEEN) return false;
  }
  return false;
}

/**
 * How far off, at worst, two cameras put a point from its two pictures when each picture is out by `sigma` radians
 * (a pixel): each sight line pins the point across itself to within sigma times its length, and where the two cross
 * at a narrow angle that slides far along them. The worst direction's error: 1 / √(the least eigenvalue of
 * Σ (I − u uᵀ) / (σ d)²), u each sight line's direction and d its length. Infinite for one sight line, or two in line.
 */
export function fixError(a: readonly number[], b: readonly number[], p: readonly number[], sigma: number): number {
  const ax = p[0]! - a[0]!;
  const ay = p[1]! - a[1]!;
  const az = p[2]! - a[2]!;
  const bx = p[0]! - b[0]!;
  const by = p[1]! - b[1]!;
  const bz = p[2]! - b[2]!;
  const da = Math.hypot(ax, ay, az);
  const db = Math.hypot(bx, by, bz);
  if (!(da > 0) || !(db > 0)) return Infinity;
  const c = (ax * bx + ay * by + az * bz) / (da * db);
  const s2 = Math.max(0, 1 - c * c);
  const ea = 1 / (sigma * da) ** 2;
  const eb = 1 / (sigma * db) ** 2;
  // In the plane of the two lines the matrix has trace ea + eb and determinant ea · eb · sin²; the least eigenvalue
  // from the largest, which keeps its digits when the lines are nearly in line.
  const tr = ea + eb;
  const det = ea * eb * s2;
  const big = tr / 2 + Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const least = det / big;
  // Across the plane both lines pin it: their sum. The worst of the two directions.
  return least > 0 ? 1 / Math.sqrt(Math.min(least, tr)) : Infinity;
}

/** A share of the hands' working time, in moments: all of it, seen by either camera, seen by both. */
export interface Share {
  hand: number;
  either: number;
  both: number;
}

/** What the cameras saw of the hands over the morning. */
export interface Cover {
  all: Share;
  at: Share[];
  /** The longest stretch, in moments, a hand at work went unseen by both: which hand, its station, where it started. */
  longest: { n: number; hand: number; at: number; from: number };
  /** Of the moments both saw a hand, the middle one's fixError (Infinity if none), and how many there were. */
  err: number;
  errN: number;
}

/**
 * The morning's sums: `seenA[i]` and `seenB[i]` the hands each camera saw at moment i (seenB null for one camera),
 * `errAt(i, k)` the fixError of hand k at moment i, asked only where both saw it.
 */
export function coverOf(moments: readonly Moment[], hands: number, seenA: ArrayLike<number>, seenB: ArrayLike<number> | null, errAt: (i: number, k: number) => number): Cover {
  const zero = (): Share => ({ hand: 0, either: 0, both: 0 });
  const all = zero();
  const at = Array.from({ length: STATIONS }, zero);
  const errs: number[] = [];
  const run = new Int32Array(hands);
  const runFrom = new Int32Array(hands);
  const runAt = new Int8Array(hands);
  let longest = { n: 0, hand: -1, at: -1, from: -1 };
  for (let i = 0; i < moments.length; i++) {
    const m = moments[i]!;
    const a = seenA[i]!;
    const b = seenB ? seenB[i]! : 0;
    for (let k = 0; k < hands; k++) {
      const st = m.at[k]!;
      const bit = 1 << k;
      const either = ((a | b) & bit) !== 0;
      if (st < 0 || either) {
        run[k] = 0;
        if (st < 0) continue;
      }
      const both = (a & b & bit) !== 0;
      all.hand++;
      at[st]!.hand++;
      if (either) {
        all.either++;
        at[st]!.either++;
      }
      if (both) {
        all.both++;
        at[st]!.both++;
        errs.push(errAt(i, k));
      }
      if (!either) {
        if (run[k] === 0) {
          runFrom[k] = i;
          runAt[k] = st;
        }
        run[k]!++;
        if (run[k]! > longest.n) longest = { n: run[k]!, hand: k, at: runAt[k]!, from: runFrom[k]! };
      }
    }
  }
  errs.sort((x, y) => x - y);
  const err = errs.length ? errs[(errs.length - 1) >> 1]! : Infinity;
  return { all, at, longest, err, errN: errs.length };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}
