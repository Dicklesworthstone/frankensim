/**
 * Navigation and collision for people on a kitchen floor: where a body may stand, how it gets from one station to
 * another, and when it may go so that it never walks into anyone.
 *
 * Floor frame: three.js world x and z, metres (y is up and plays no part here). A heading `yaw` follows people.ts:
 * 0 faces +z, and a body's forward is (sin yaw, cos yaw), its left (cos yaw, -sin yaw).
 *
 * The pieces:
 *   NavGrid    the room's free floor. Static obstacles are rectangles (fixture footprints, and the room's walls as its
 *              bounds). Every cell stores the exact distance from its centre to the nearest obstacle (its clearance),
 *              so a body of radius r may stand where the clearance is at least r: the obstacles inflated by r.
 *   findPath   A* over the 8-connected cells that are clear for radius r (and of any extra, dynamic obstacles), with a
 *              cost that prefers the middle of an aisle, then string-pulled (each corner dropped while the straight
 *              line past it stays clear), then shifted towards the walker's right where the aisle has room, as people
 *              keep to one side so that two can pass.
 *   Crowd      people as footprints (circles in their body frame, so a body is wider across the shoulders than it is
 *              deep) moving along committed space-time tracks sampled every `dt` seconds. A new leg is planned against
 *              everyone else's committed track: its path is searched first, then the departure time and walking speed
 *              are chosen (a velocity-obstacle search over the candidates, in order of preference: go now at the
 *              preferred speed, slower, or wait and yield) so that its sampled motion stays clear of every other
 *              body, of every door or rack that is held open or parked, and of the room, for its whole length and
 *              afterwards while it stands at its goal. Only then is it committed. A leg that finds no such slot is
 *              not taken: the person keeps working where they are and asks again later.
 *   The motion of a leg is not computed here: the caller's `realize` turns a path and a speed into samples (the
 *   hero walks people.ts Routines and samples their root), so what is checked is exactly what will be drawn.
 *
 * Invariants (crowd.test.ts checks them; `Crowd.audit` measures them on the live tracks):
 *   I1 (walls and fixtures) Every committed sample keeps every footprint circle's centre at least its radius plus
 *      STATIC_MARGIN from every static obstacle and the walls (a `high` circle, from the walls and the tall ones). Between samples the root and heading are
 *      interpolated and checked at points no more than STATIC_MARGIN of circle travel apart, each with room of
 *      at least STATIC_MARGIN / 2; clearance is 1-Lipschitz, so no circle ever enters an obstacle.
 *   I2 (people) For any two people and any time up to the later of their committed ends, the distance between any
 *      circle of one and any circle of the other is at least the sum of their radii plus PAIR_MARGIN. Positions
 *      between samples are taken as the straight line between them and the closest approach on it is checked.
 *   I3 (the future) After the last sample of its track a person stands still at its last pose until a new leg is
 *      committed. Every leg is checked against the others over the union of both tracks' spans with that rule, so
 *      I2 holds for all time by induction over commits: nobody is ever committed into anybody's present or future.
 *   I4 (held and parked things) A timed rectangle (a door swung open, a rack parked) is an obstacle to everyone but
 *      its owner for its interval; it is checked like a person (I2) on both sides, when it is committed and when
 *      anything else is.
 *   I5 (goals) A committed leg ends where the caller's motion ends: `planLeg` never alters the motion it is given,
 *      only when it starts.
 *   I6 (gates) A gate (a walk-in's doorway and the room behind it) is an obstacle to everyone at all times except to
 *      the holder of a window on it, and only during that window; windows on one gate never overlap, so whoever is
 *      inside has it to themselves.
 *   A leg may take over a parked thing (`release`: the rack a person starts to push stops being a parked obstacle
 *   when their hands take it, and moves on as part of their footprint) and may leave things behind it (`timed`: the
 *   door it opens, for as long as it stands open; the rack it parks, from then on, for everyone including itself).
 *   Taking over only ever frees space, and what is left behind is checked against everyone's committed future (I3)
 *   before the leg is committed, so I2-I4 keep holding.
 */

export type XZ = readonly [number, number];

/** An axis-aligned rectangle on the floor. */
export interface Rect {
  minX: number;
  minZ: number;
  maxX: number;
  maxZ: number;
}

/**
 * A circle of a footprint, in the body frame: x to the person's left, z forward, metres. A `high` circle is held up
 * at the waist (a hotel pan carried in both hands): it passes over counters, so of the room only the walls and the
 * fixtures that stand taller than that (`Crowd.tall`) stop it; people stop it like any other circle.
 */
export interface Circle {
  x: number;
  z: number;
  r: number;
  high?: boolean;
}
export type Footprint = readonly Circle[];

/** Clearance kept from walls and fixtures beyond a circle's radius (I1). */
export const STATIC_MARGIN = 0.02;
/** Clearance kept between two people beyond the sum of their circles' radii (I2). */
export const PAIR_MARGIN = 0.03;
/** The fastest any sampled body may move, m/s (a brisk walk). */
export const MAX_SPEED = 1.6;

/** Signed distance from (x, z) to a rectangle: negative inside. */
export function rectDistance(r: Rect, x: number, z: number): number {
  const dx = Math.max(r.minX - x, 0, x - r.maxX);
  const dz = Math.max(r.minZ - z, 0, z - r.maxZ);
  if (dx > 0 || dz > 0) return Math.hypot(dx, dz);
  return -Math.min(x - r.minX, r.maxX - x, z - r.minZ, r.maxZ - z);
}

/** A footprint circle's world centre for a body at (x, z) facing yaw. */
function circleWorld(c: Circle, x: number, z: number, yaw: number, out: { x: number; z: number }): void {
  const s = Math.sin(yaw);
  const co = Math.cos(yaw);
  out.x = x + co * c.x + s * c.z;
  out.z = z - s * c.x + co * c.z;
}

/** Bounding radius of a footprint about the body's root. */
export function footprintReach(f: Footprint): number {
  let r = 0;
  for (const c of f) r = Math.max(r, Math.hypot(c.x, c.z) + c.r);
  return r;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* The free floor                                                                                                 */
/* ------------------------------------------------------------------------------------------------------------ */

/** A binary min-heap of (key, cell), in typed arrays that double as they fill. */
class Heap {
  private k = new Float64Array(256);
  private v = new Int32Array(256);
  private n = 0;
  get size(): number {
    return this.n;
  }
  clear(): void {
    this.n = 0;
  }
  push(key: number, val: number): void {
    if (this.n === this.k.length) {
      const k2 = new Float64Array(this.n * 2);
      const v2 = new Int32Array(this.n * 2);
      k2.set(this.k);
      v2.set(this.v);
      this.k = k2;
      this.v = v2;
    }
    const k = this.k;
    const v = this.v;
    let i = this.n++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (k[p]! <= key) break;
      k[i] = k[p]!;
      v[i] = v[p]!;
      i = p;
    }
    k[i] = key;
    v[i] = val;
  }
  pop(): number {
    const k = this.k;
    const v = this.v;
    const top = v[0]!;
    const n = --this.n;
    const lk = k[n]!;
    const lv = v[n]!;
    if (n > 0) {
      let i = 0;
      for (;;) {
        const a = 2 * i + 1;
        if (a >= n) break;
        const b = a + 1;
        const c = b < n && k[b]! < k[a]! ? b : a;
        if (k[c]! >= lk) break;
        k[i] = k[c]!;
        v[i] = v[c]!;
        i = c;
      }
      k[i] = lk;
      v[i] = lv;
    }
    return top;
  }
}

/** Extra obstacles a query must also keep clear of: returns the clearance at (x, z) from them (Infinity if none). */
export type DynamicClearance = (x: number, z: number) => number;

export interface PathOptions {
  /** Other obstacles for this search only (people standing still, a parked rack). */
  dynamic?: DynamicClearance;
  /** How far towards the walker's right of the aisle's middle to walk, 0..1 of the room there (default 0.5). */
  keepRight?: number;
}

/** NavGrid's clearance cap, metres: no body or rule here looks further from a wall than this. */
const CLR_CAP = 4;

const DI = [1, -1, 0, 0, 1, 1, -1, -1];
const DJ = [0, 0, 1, -1, 1, -1, 1, -1];
const DW = [1, 1, 1, 1, Math.SQRT2, Math.SQRT2, Math.SQRT2, Math.SQRT2];

interface KeepRightPrep {
  pts: { x: number; z: number; nx: number; nz: number; s: number }[];
  total: number;
  right: Float64Array;
  left: Float64Array;
}

export class NavGrid {
  readonly cell: number;
  readonly x0: number;
  readonly z0: number;
  readonly nx: number;
  readonly nz: number;
  /** Exact clearance at each cell centre, metres (negative inside an obstacle), capped at 4 m. */
  readonly clr: Float32Array;
  private readonly rMinX: Float64Array;
  private readonly rMinZ: Float64Array;
  private readonly rMaxX: Float64Array;
  private readonly rMaxZ: Float64Array;
  // Reusable O(1)-reset scratch buffers for synchronous `route()` searches.
  private readonly sCost: Float32Array;
  private readonly sFrom: Int32Array;
  private readonly sRoom: Float32Array;
  private readonly sCostGen: Uint32Array;
  private readonly sClosedGen: Uint32Array;
  private readonly sBlockedGen: Uint32Array;
  private readonly sBlockedVal: Uint8Array;
  private readonly sHeap = new Heap();
  private sEpoch = 0;

  /** `bounds` is the room's inside face of its walls; `rects` the obstacles on the floor. */
  constructor(
    readonly bounds: Rect,
    readonly rects: readonly Rect[],
    cell = 0.04,
  ) {
    this.cell = cell;
    this.x0 = bounds.minX;
    this.z0 = bounds.minZ;
    this.nx = Math.max(2, Math.ceil((bounds.maxX - bounds.minX) / cell));
    this.nz = Math.max(2, Math.ceil((bounds.maxZ - bounds.minZ) / cell));
    const nRects = rects.length;
    this.rMinX = new Float64Array(nRects);
    this.rMinZ = new Float64Array(nRects);
    this.rMaxX = new Float64Array(nRects);
    this.rMaxZ = new Float64Array(nRects);
    for (let i = 0; i < nRects; i++) {
      const r = rects[i]!;
      this.rMinX[i] = r.minX;
      this.rMinZ[i] = r.minZ;
      this.rMaxX[i] = r.maxX;
      this.rMaxZ[i] = r.maxZ;
    }
    const { nx, nz, x0, z0 } = this;
    const N = nx * nz;
    this.sCost = new Float32Array(N);
    this.sFrom = new Int32Array(N);
    this.sRoom = new Float32Array(N);
    this.sCostGen = new Uint32Array(N);
    this.sClosedGen = new Uint32Array(N);
    this.sBlockedGen = new Uint32Array(N);
    this.sBlockedVal = new Uint8Array(N);
    // clearance() at every cell centre, capped at 4 m. A rectangle 4 m or more from a cell cannot lower the capped
    // value, so each is measured only from the cells within 4 m of it (and a cell's margin); the walls from every cell.
    // A minimum is exact in any order, so every cell gets the same number as clearance() gives it.
    const d = new Float64Array(N);
    for (let j = 0; j < nz; j++) {
      const z = z0 + (j + 0.5) * cell;
      for (let i = 0; i < nx; i++) {
        const x = x0 + (i + 0.5) * cell;
        d[j * nx + i] = Math.min(x - bounds.minX, bounds.maxX - x, z - bounds.minZ, bounds.maxZ - z);
      }
    }
    for (const r of rects) {
      const i0 = Math.max(0, Math.floor((r.minX - CLR_CAP - x0) / cell) - 1);
      const i1 = Math.min(nx - 1, Math.ceil((r.maxX + CLR_CAP - x0) / cell) + 1);
      const j0 = Math.max(0, Math.floor((r.minZ - CLR_CAP - z0) / cell) - 1);
      const j1 = Math.min(nz - 1, Math.ceil((r.maxZ + CLR_CAP - z0) / cell) + 1);
      for (let j = j0; j <= j1; j++) {
        const z = z0 + (j + 0.5) * cell;
        for (let i = i0; i <= i1; i++) {
          const x = x0 + (i + 0.5) * cell;
          const k = j * nx + i;
          // Outside the rectangle its distance is hypot(dx, dz), never under the larger of dx and dz: when either is
          // already no nearer than the cell's clearance so far, it cannot lower it.
          const dx = Math.max(r.minX - x, 0, x - r.maxX);
          const dz = Math.max(r.minZ - z, 0, z - r.maxZ);
          if ((dx > 0 || dz > 0) && (dx >= d[k]! || dz >= d[k]!)) continue;
          const q = rectDistance(r, x, z);
          if (q < d[k]!) d[k] = q;
        }
      }
    }
    this.clr = new Float32Array(N);
    for (let k = 0; k < d.length; k++) this.clr[k] = Math.min(CLR_CAP, d[k]!);
  }

  /** Exact clearance at a point: the distance to the nearest wall or obstacle, negative inside one. */
  clearance(x: number, z: number): number {
    const b = this.bounds;
    let d = Math.min(x - b.minX, b.maxX - x, z - b.minZ, b.maxZ - z);
    const minX = this.rMinX;
    const minZ = this.rMinZ;
    const maxX = this.rMaxX;
    const maxZ = this.rMaxZ;
    const n = minX.length;
    for (let i = 0; i < n; i++) {
      const rx0 = minX[i]!;
      const rx1 = maxX[i]!;
      const rz0 = minZ[i]!;
      const rz1 = maxZ[i]!;
      const dx = x < rx0 ? rx0 - x : x > rx1 ? x - rx1 : 0;
      const dz = z < rz0 ? rz0 - z : z > rz1 ? z - rz1 : 0;
      let q: number;
      if (dx > 0 || dz > 0) {
        if (dx >= d || dz >= d) continue;
        q = Math.hypot(dx, dz);
      } else {
        q = -Math.min(x - rx0, rx1 - x, z - rz0, rz1 - z);
      }
      if (q < d) d = q;
    }
    return d;
  }

  /** A fast lower bound on the clearance at a point, from the four cells round it (clearance is 1-Lipschitz). */
  clearanceLB(x: number, z: number): number {
    const cell = this.cell;
    const nx = this.nx;
    const nz = this.nz;
    const i0 = Math.floor((x - this.x0) / cell - 0.5);
    const j0 = Math.floor((z - this.z0) / cell - 0.5);
    const clr = this.clr;
    const dx0 = x - (this.x0 + (i0 + 0.5) * cell);
    const dz0 = z - (this.z0 + (j0 + 0.5) * cell);
    let best = -Infinity;
    for (let dj = 0; dj <= 1; dj++) {
      const j = j0 + dj;
      if (j < 0 || j >= nz) continue;
      const dz = dj === 0 ? dz0 : dz0 - cell;
      const row = j * nx;
      for (let di = 0; di <= 1; di++) {
        const i = i0 + di;
        if (i < 0 || i >= nx) continue;
        const dx = di === 0 ? dx0 : dx0 - cell;
        const lb = clr[row + i]! - Math.sqrt(dx * dx + dz * dz);
        if (lb > best) best = lb;
      }
    }
    return best === -Infinity ? this.clearance(x, z) : best;
  }

  private index(x: number, z: number): [number, number] {
    return [Math.floor((x - this.x0) / this.cell), Math.floor((z - this.z0) / this.cell)];
  }
  private centre(i: number, j: number): [number, number] {
    return [this.x0 + (i + 0.5) * this.cell, this.z0 + (j + 0.5) * this.cell];
  }

  /** Whether the straight segment a-b keeps clearance r (and of the dynamic obstacles), checked every quarter cell. */
  segmentClear(ax: number, az: number, bx: number, bz: number, r: number, dyn?: DynamicClearance): boolean {
    const dx = bx - ax;
    const dz = bz - az;
    const len = Math.hypot(dx, dz);
    const n = Math.max(1, Math.ceil(len / (this.cell * 0.25)));
    // Probe interior bisection points first (exact boolean conjunction, rejects blocked sightlines in 1-3 checks).
    if (n >= 4) {
      for (const k of [n >> 1, n >> 2, (3 * n) >> 2]) {
        const u = k / n;
        const x = ax + dx * u;
        const z = az + dz * u;
        if (this.clearanceLB(x, z) < r && this.clearance(x, z) < r) return false;
        if (dyn && dyn(x, z) < r) return false;
      }
    }
    for (let k = 0; k <= n; k++) {
      const u = k / n;
      const x = ax + dx * u;
      const z = az + dz * u;
      if (this.clearanceLB(x, z) < r && this.clearance(x, z) < r) return false;
      if (dyn && dyn(x, z) < r) return false;
    }
    return true;
  }

  /** The nearest cell to (x, z) clear for radius r, within `reach` metres, or null. */
  private nearestFree(x: number, z: number, r: number, reach: number, dyn?: DynamicClearance): [number, number] | null {
    const [ci, cj] = this.index(x, z);
    const R = Math.ceil(reach / this.cell);
    let best: [number, number] | null = null;
    let bestD = Infinity;
    for (let dj = -R; dj <= R; dj++)
      for (let di = -R; di <= R; di++) {
        const i = ci + di;
        const j = cj + dj;
        if (i < 0 || j < 0 || i >= this.nx || j >= this.nz) continue;
        if (this.clr[j * this.nx + i]! < r) continue;
        const [px, pz] = this.centre(i, j);
        if (dyn && dyn(px, pz) < r) continue;
        const d = Math.hypot(px - x, pz - z);
        if (d < bestD && d <= reach) {
          bestD = d;
          best = [i, j];
        }
      }
    return best;
  }

  /**
   * A walkable path for a body of radius r from `from` to `to`: A* on the grid, string-pulled, and kept to the
   * right where there is room. Both ends must be clear for r themselves (null if not, or if no way exists). The
   * returned polyline starts at `from` and ends at `to`, and every point on it keeps clearance r.
   */
  findPath(from: XZ, to: XZ, r: number, o: PathOptions = {}): XZ[] | null {
    const path = this.route(from, to, r, o.dynamic);
    return path && this.keepRight(path, r, o.keepRight ?? 0.5, o.dynamic);
  }

  /** `findPath` for several keep-right fractions at the cost of one search: a path (or null) for each. */
  findPaths(from: XZ, to: XZ, r: number, fracs: readonly number[], dyn?: DynamicClearance): (XZ[] | null)[] {
    const path = this.route(from, to, r, dyn);
    if (!path) return fracs.map(() => null);
    const prep = this.prepareKeepRight(path, r, dyn);
    return fracs.map((f) => this.applyKeepRight(path, prep, r, f, dyn));
  }

  /**
   * As `findPaths`, a slice at a time: the search yields after every `chunk` cells it expands (and before keeping to
   * the right), so that a long search across a big kitchen spreads over frames. The result is the same.
   */
  *findPathsSteps(from: XZ, to: XZ, r: number, fracs: readonly number[], dyn?: DynamicClearance, chunk = 1500): Generator<void, (XZ[] | null)[]> {
    const path = yield* this.routeSteps(from, to, r, dyn, chunk);
    const prep = path ? this.prepareKeepRight(path, r, dyn) : null;
    const out: (XZ[] | null)[] = [];
    for (const f of fracs) {
      yield;
      out.push(path && this.applyKeepRight(path, prep, r, f, dyn));
    }
    return out;
  }

  /** The string-pulled shortest comfortable path, before any keeping to the right (synchronous, O(1)-reset scratch). */
  private route(from: XZ, to: XZ, r: number, dyn?: DynamicClearance): XZ[] | null {
    if (this.clearance(from[0], from[1]) < r || (dyn && dyn(from[0], from[1]) < r)) return null;
    if (this.clearance(to[0], to[1]) < r || (dyn && dyn(to[0], to[1]) < r)) return null;
    if (this.segmentClear(from[0], from[1], to[0], to[1], r, dyn)) return [from, to];
    const s = this.nearestFree(from[0], from[1], r, 0.12, dyn);
    const g = this.nearestFree(to[0], to[1], r, 0.12, dyn);
    if (!s || !g) return null;
    const { nx, nz, x0, z0, cell, clr } = this;
    if (++this.sEpoch === 0xffff_ffff) {
      this.sCostGen.fill(0);
      this.sClosedGen.fill(0);
      this.sBlockedGen.fill(0);
      this.sEpoch = 1;
    }
    const ep = this.sEpoch;
    const cost = this.sCost;
    const from_ = this.sFrom;
    const room = this.sRoom;
    const costGen = this.sCostGen;
    const closedGen = this.sClosedGen;
    const blockedGen = this.sBlockedGen;
    const blockedVal = this.sBlockedVal;
    const heap = this.sHeap;
    heap.clear();
    const start = s[1] * nx + s[0];
    const goal = g[1] * nx + g[0];
    const gi = g[0];
    const gj = g[1];
    const comfy = 0.25;
    const diagDelta = Math.SQRT2 - 1;
    cost[start] = 0;
    from_[start] = -1;
    costGen[start] = ep;
    {
      const dx = Math.abs(s[0] - gi);
      const dz = Math.abs(s[1] - gj);
      heap.push(cell * (Math.max(dx, dz) + diagDelta * Math.min(dx, dz)), start);
    }
    const free = (c: number): boolean => {
      if (blockedGen[c] === ep) return blockedVal[c] === 2;
      blockedGen[c] = ep;
      let q = clr[c]!;
      if (q >= r && dyn) {
        const px = x0 + ((c % nx) + 0.5) * cell;
        const pz = z0 + (((c / nx) | 0) + 0.5) * cell;
        const dq = dyn(px, pz);
        if (dq < q) q = dq;
      }
      room[c] = q;
      const ok = q >= r;
      blockedVal[c] = ok ? 2 : 1;
      return ok;
    };
    let found = false;
    let pops = 0;
    while (heap.size) {
      const c = heap.pop();
      if (closedGen[c] === ep) continue;
      closedGen[c] = ep;
      if (c === goal) {
        found = true;
        break;
      }
      if (++pops > 400000) break;
      const i = c % nx;
      const j = (c / nx) | 0;
      const baseCost = cost[c]!;
      for (let q = 0; q < 8; q++) {
        const di = DI[q]!;
        const dj = DJ[q]!;
        const ii = i + di;
        const jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= nx || jj >= nz) continue;
        const n = jj * nx + ii;
        if (closedGen[n] === ep || !free(n)) continue;
        if (di !== 0 && dj !== 0 && (!free(j * nx + ii) || !free(jj * nx + i))) continue;
        const spare = room[n]! - r;
        const k = spare < comfy ? 1 + 1.5 * ((comfy - spare) / comfy) : 1;
        const nc = baseCost + DW[q]! * cell * k;
        if (costGen[n] !== ep || nc < cost[n]!) {
          cost[n] = nc;
          costGen[n] = ep;
          from_[n] = c;
          const dx = Math.abs(ii - gi);
          const dz = Math.abs(jj - gj);
          heap.push(nc + cell * (Math.max(dx, dz) + diagDelta * Math.min(dx, dz)), n);
        }
      }
    }
    if (!found) return null;
    const cells: XZ[] = [];
    for (let c = goal; c !== -1; c = from_[c]!) cells.push(this.centre(c % nx, (c / nx) | 0));
    cells.reverse();
    const pts: XZ[] = [from, ...cells, to];
    if (!this.segmentClear(from[0], from[1], cells[0]![0], cells[0]![1], r, dyn)) return null;
    if (!this.segmentClear(to[0], to[1], cells[cells.length - 1]![0], cells[cells.length - 1]![1], r, dyn)) return null;
    return this.pull(pts, r, dyn);
  }

  /** The search behind `route`, yielding after every `chunk` cells expanded (never, for 0). */
  private *routeSteps(from: XZ, to: XZ, r: number, dyn: DynamicClearance | undefined, chunk: number): Generator<void, XZ[] | null> {
    const okAt = (x: number, z: number) => this.clearance(x, z) >= r && (!dyn || dyn(x, z) >= r);
    if (!okAt(from[0], from[1]) || !okAt(to[0], to[1])) return null;
    if (this.segmentClear(from[0], from[1], to[0], to[1], r, dyn)) return [from, to];
    const s = this.nearestFree(from[0], from[1], r, 0.12, dyn);
    const g = this.nearestFree(to[0], to[1], r, 0.12, dyn);
    if (!s || !g) return null;
    const { nx, nz } = this;
    const N = nx * nz;
    const cost = new Float32Array(N).fill(Infinity);
    const from_ = new Int32Array(N).fill(-1);
    const closed = new Uint8Array(N);
    const blocked = new Uint8Array(N);
    const start = s[1] * nx + s[0];
    const goal = g[1] * nx + g[0];
    const [gx, gz] = this.centre(g[0], g[1]);
    // Prefer a body's width of room beyond the minimum (the aisle's middle); hugging an edge costs up to 2.5x.
    const comfy = 0.25;
    const h = (i: number, j: number) => {
      const dx = Math.abs(i - g[0]);
      const dz = Math.abs(j - g[1]);
      return this.cell * (Math.max(dx, dz) + (Math.SQRT2 - 1) * Math.min(dx, dz));
    };
    const heap = new Heap();
    cost[start] = 0;
    heap.push(h(s[0], s[1]), start);
    // The 8 neighbours: steps across and along, then the diagonals, with their lengths in cells.
    const DI = [1, -1, 0, 0, 1, 1, -1, -1];
    const DJ = [0, 0, 1, -1, 1, -1, 1, -1];
    const DW = [1, 1, 1, 1, Math.SQRT2, Math.SQRT2, Math.SQRT2, Math.SQRT2];
    // Each cell's room (static, and from the dynamic obstacles), worked out once.
    const room = new Float32Array(N);
    const free = (c: number): boolean => {
      if (blocked[c] === 1) return false;
      if (blocked[c] === 2) return true;
      let q = this.clr[c]!;
      if (q >= r && dyn) {
        const [px, pz] = this.centre(c % nx, (c / nx) | 0);
        q = Math.min(q, dyn(px, pz));
      }
      room[c] = q;
      const ok = q >= r;
      blocked[c] = ok ? 2 : 1;
      return ok;
    };
    let found = false;
    let pops = 0;
    while (heap.size) {
      const c = heap.pop();
      if (closed[c]) continue;
      closed[c] = 1;
      if (c === goal) {
        found = true;
        break;
      }
      if (++pops > 400000) break;
      if (chunk > 0 && pops % chunk === 0) yield;
      const i = c % nx;
      const j = (c / nx) | 0;
      for (let q = 0; q < 8; q++) {
        const di = DI[q]!;
        const dj = DJ[q]!;
        const w = DW[q]!;
        const ii = i + di;
        const jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= nx || jj >= nz) continue;
        const n = jj * nx + ii;
        if (closed[n] || !free(n)) continue;
        // No corner cutting past a blocked cell.
        if (di !== 0 && dj !== 0 && (!free(j * nx + ii) || !free(jj * nx + i))) continue;
        const spare = room[n]! - r;
        const k = 1 + 1.5 * Math.max(0, (comfy - spare) / comfy);
        const nc = cost[c]! + w * this.cell * k;
        if (nc < cost[n]!) {
          cost[n] = nc;
          from_[n] = c;
          heap.push(nc + h(ii, jj), n);
        }
      }
    }
    if (!found) return null;
    const cells: XZ[] = [];
    for (let c = goal; c !== -1; c = from_[c]!) cells.push(this.centre(c % nx, (c / nx) | 0));
    cells.reverse();
    // The real end points, joined to the grid path where the straight line to it is clear.
    const pts: XZ[] = [from, ...cells, to];
    if (!this.segmentClear(from[0], from[1], cells[0]![0], cells[0]![1], r, dyn)) return null;
    if (!this.segmentClear(to[0], to[1], cells[cells.length - 1]![0], cells[cells.length - 1]![1], r, dyn)) return null;
    void gx;
    void gz;
    return chunk > 0 ? yield* this.pullSteps(pts, r, dyn, Math.max(8, chunk >> 6)) : this.pull(pts, r, dyn);
  }

  /** String pulling: from each kept point, jump to the farthest later point in clear sight. */
  pull(pts: readonly XZ[], r: number, dyn?: DynamicClearance): XZ[] {
    const out: XZ[] = [pts[0]!];
    let i = 0;
    const last = pts.length - 1;
    while (i < last) {
      const ax = pts[i]![0];
      const az = pts[i]![1];
      let j = last;
      while (j > i + 1 && !this.segmentClear(ax, az, pts[j]![0], pts[j]![1], r, dyn)) j--;
      out.push(pts[j]!);
      i = j;
    }
    return out;
  }

  /** `pull`, yielding after every `chunk` sight lines it tests (never, for 0). */
  private *pullSteps(pts: readonly XZ[], r: number, dyn: DynamicClearance | undefined, chunk: number): Generator<void, XZ[]> {
    const out: XZ[] = [pts[0]!];
    let i = 0;
    let tests = 0;
    while (i < pts.length - 1) {
      let j = pts.length - 1;
      while (j > i + 1 && !this.segmentClear(pts[i]![0], pts[i]![1], pts[j]![0], pts[j]![1], r, dyn)) {
        j--;
        if (chunk > 0 && ++tests % chunk === 0) yield;
      }
      out.push(pts[j]!);
      i = j;
    }
    return out;
  }

  /** Precompute resampled points and left/right room once per path so `findPaths` shares sphere tracing across all fractions. */
  private prepareKeepRight(path: readonly XZ[], r: number, dyn?: DynamicClearance): KeepRightPrep | null {
    if (path.length < 2) return null;
    const step = 0.2;
    const pts: { x: number; z: number; nx: number; nz: number; s: number }[] = [];
    let s = 0;
    for (let k = 0; k < path.length - 1; k++) {
      const [ax, az] = path[k]!;
      const [bx, bz] = path[k + 1]!;
      const L = Math.hypot(bx - ax, bz - az);
      if (L < 1e-6) continue;
      const n = Math.max(1, Math.round(L / step));
      // The walker's right: forward (dx, dz) turned clockwise seen from above, (-dz, dx).
      const rx = -(bz - az) / L;
      const rz = (bx - ax) / L;
      for (let q = 0; q < n; q++) pts.push({ x: ax + ((bx - ax) * q) / n, z: az + ((bz - az) * q) / n, nx: rx, nz: rz, s: s + (L * q) / n });
      s += L;
    }
    const last = path[path.length - 1]!;
    pts.push({ x: last[0], z: last[1], nx: pts[pts.length - 1]?.nx ?? 0, nz: pts[pts.length - 1]?.nz ?? 0, s });
    const total = s;
    if (total < 1.4) return null;
    const rPlus = r + 0.01;
    const room = (px: number, pz: number, nx: number, nz: number) => {
      let u = 0.02;
      let best = 0;
      while (u <= 1) {
        const qx = px + nx * u;
        const qz = pz + nz * u;
        let clr = this.clearance(qx, qz);
        if (dyn) {
          const dq = dyn(qx, qz);
          if (dq < clr) clr = dq;
        }
        const c = clr - rPlus;
        if (c < 0) break;
        best = Math.min(1, u + c);
        u = best + 0.01;
      }
      return best;
    };
    const m = pts.length;
    const right = new Float64Array(m);
    const left = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const p = pts[i]!;
      right[i] = room(p.x, p.z, p.nx, p.nz);
      left[i] = room(p.x, p.z, -p.nx, -p.nz);
    }
    return { pts, total, right, left };
  }

  private applyKeepRight(path: readonly XZ[], prep: KeepRightPrep | null, r: number, frac: number, dyn?: DynamicClearance): XZ[] {
    if (frac <= 0 || !prep) return path.slice();
    const { pts, total, right, left } = prep;
    const m = pts.length;
    const last = path[path.length - 1]!;
    const shift = new Float64Array(m);
    const sm = new Float64Array(m);
    const clear = (q: readonly XZ[]) => {
      for (let k = 0; k < q.length - 1; k++) if (!this.segmentClear(q[k]![0], q[k]![1], q[k + 1]![0], q[k + 1]![1], r, dyn)) return false;
      return true;
    };
    const attempt = (f: number): XZ[] | null => {
      for (let i = 0; i < m; i++) {
        const p = pts[i]!;
        const ease = Math.min(1, p.s / 0.6, (total - p.s) / 0.6);
        if (ease <= 0) {
          shift[i] = 0;
          continue;
        }
        const ri = right[i]!;
        const li = left[i]!;
        const mid = (ri - li) / 2;
        const v = mid + f * (ri - mid);
        shift[i] = Math.max(-li, Math.min(ri, v)) * ease;
      }
      for (let i = 0; i < m; i++) {
        let a = 0;
        let w = 0;
        const lo = i > 3 ? i - 3 : 0;
        const hi = i + 3 < m ? i + 3 : m - 1;
        for (let k = lo; k <= hi; k++) {
          const wk = 4 - Math.abs(k - i);
          a += shift[k]! * wk;
          w += wk;
        }
        sm[i] = Math.max(-left[i]!, Math.min(right[i]!, a / w));
      }
      const moved: XZ[] = new Array(m);
      moved[0] = path[0]!;
      for (let i = 1; i < m - 1; i++) {
        const p = pts[i]!;
        const d = sm[i]!;
        moved[i] = [p.x + p.nx * d, p.z + p.nz * d];
      }
      moved[m - 1] = last;
      const simple = this.simplify(moved, 0.03);
      if (clear(simple)) return simple;
      return clear(moved) ? moved : null;
    };
    for (const f of [frac, frac * 0.6, frac * 0.3]) {
      const q = attempt(f);
      if (q) return q;
    }
    return path.slice();
  }

  /**
   * Walk to the right of the aisle's middle: resample the path, move each point towards its right by `frac` of the
   * room there (eased in and out over the first and last 0.6 m, smoothed along the path), drop the points that are
   * not needed, and keep the result only if every part of it keeps clearance r; else the path as it was.
   */
  keepRight(path: readonly XZ[], r: number, frac: number, dyn?: DynamicClearance): XZ[] {
    if (frac <= 0 || path.length < 2) return path.slice();
    return this.applyKeepRight(path, this.prepareKeepRight(path, r, dyn), r, frac, dyn);
  }

  /** Ramer-Douglas-Peucker simplification within `tol` metres. */
  simplify(pts: readonly XZ[], tol: number): XZ[] {
    if (pts.length < 3) return pts.slice();
    const keep = new Uint8Array(pts.length);
    keep[0] = keep[pts.length - 1] = 1;
    const stack: [number, number][] = [[0, pts.length - 1]];
    while (stack.length) {
      const [a, b] = stack.pop()!;
      const [ax, az] = pts[a]!;
      const [bx, bz] = pts[b]!;
      const L = Math.hypot(bx - ax, bz - az) || 1e-9;
      let best = -1;
      let bi = -1;
      for (let i = a + 1; i < b; i++) {
        const [px, pz] = pts[i]!;
        const d = Math.abs((bx - ax) * (az - pz) - (ax - px) * (bz - az)) / L;
        if (d > best) {
          best = d;
          bi = i;
        }
      }
      if (best > tol && bi > 0) {
        keep[bi] = 1;
        stack.push([a, bi], [bi, b]);
      }
    }
    return pts.filter((_, i) => keep[i]);
  }
}

/* ------------------------------------------------------------------------------------------------------------ */
/* People in space and time                                                                                       */
/* ------------------------------------------------------------------------------------------------------------ */

/**
 * A leg's motion, sampled every `Crowd.dt` from its start: the body's root, heading and which of its footprints it
 * shows. After the last sample the body stays as it is there. `timed` lists rectangles the leg holds for a while
 * (a door it opens), in samples from the leg's start.
 */
export interface Motion {
  n: number;
  x: Float32Array;
  z: Float32Array;
  yaw: Float32Array;
  shape: Uint8Array;
  timed?: TimedSpec[];
  /** Timed rectangles (by key) this leg takes over at step k from its start: they stop being obstacles there. */
  release?: { key: string; k: number }[];
  /** Windows (steps from the leg's start) in which this leg passes through a gate (by key). */
  gates?: { key: string; k0: number; k1: number }[];
}

/**
 * A rectangle a leg holds over steps k0..k1 from its start (k1 may be Infinity: parked for good). Its owner is the
 * person moving (an obstacle to everyone else), unless `owner` says otherwise (-1: an obstacle to everyone, the
 * mover too, as a rack it leaves parked). A `key` lets a later leg take it over (`Motion.release`).
 */
export interface TimedSpec {
  rect: Rect;
  k0: number;
  k1: number;
  owner?: number;
  key?: string;
}

/** One person's committed track: samples from step `k0` on; before it unknown (past), after its end, standing. */
class Track {
  k0: number;
  x: number[] = [];
  z: number[] = [];
  yaw: number[] = [];
  shape: number[] = [];
  constructor(k0: number, x: number, z: number, yaw: number, shape: number) {
    this.k0 = k0;
    this.x.push(x);
    this.z.push(z);
    this.yaw.push(yaw);
    this.shape.push(shape);
  }
  /** The last committed step. */
  get end(): number {
    return this.k0 + this.x.length - 1;
  }
  index(k: number): number {
    return Math.max(0, Math.min(this.x.length - 1, k - this.k0));
  }
  /** Drop the samples before step k (keeping at least one). */
  prune(k: number): void {
    const cut = Math.min(this.x.length - 1, Math.max(0, k - this.k0));
    if (cut <= 0) return;
    this.x.splice(0, cut);
    this.z.splice(0, cut);
    this.yaw.splice(0, cut);
    this.shape.splice(0, cut);
    this.k0 += cut;
  }
}

interface TimedRect {
  rect: Rect;
  k0: number;
  k1: number;
  owner: number;
  key?: string;
}

interface Gate {
  rect: Rect;
  windows: { k0: number; k1: number; owner: number }[];
}

/** Whether two rectangles come within `m` of each other. */
function rectsNear(a: Rect, b: Rect, m: number): boolean {
  return a.minX - m < b.maxX && b.minX - m < a.maxX && a.minZ - m < b.maxZ && b.minZ - m < a.maxZ;
}

export interface AgentInfo {
  /** Footprints by shape id (the ids a Motion's `shape` uses). */
  shapes: readonly Footprint[];
}

/** Where a candidate leg failed, for the caller's log and for tests. */
export type LegVerdict = { ok: true; delay: number; speed: number; variant: number } | { ok: false; reason: string };

export interface LegCandidate {
  /** A path variant's motion at a speed, or null when it cannot be walked (the caller's realize failed). */
  motion?: Motion | null;
  /** Or a way to make it, called only if the planner gets to this candidate (realizing a motion costs time). */
  realize?: () => Motion | null;
  speed: number;
  variant: number;
}

const _a = { x: 0, z: 0 };
const _L_A0 = { x: 0, z: 0, yaw: 0, shape: 0 };
const _L_A1 = { x: 0, z: 0, yaw: 0, shape: 0 };
const _L_B0 = { x: 0, z: 0, yaw: 0, shape: 0 };
const _L_B1 = { x: 0, z: 0, yaw: 0, shape: 0 };

export class Crowd {
  readonly agents: AgentInfo[] = [];
  readonly tracks: Track[] = [];
  private readonly shapeReaches: number[][] = [];
  private readonly agentMaxReach: number[] = [];
  private timed: TimedRect[] = [];
  private gates = new Map<string, Gate>();

  /**
   * `dt` is the sampling step in seconds. `tall` is the room with only its walls and the fixtures that stand above
   * waist height (reach-ins, racks, shelving, ovens), for the `high` circles; by default the whole room.
   */
  constructor(
    readonly grid: NavGrid,
    readonly dt = 0.05,
    readonly tall: NavGrid = grid,
  ) {}

  /** Add a person standing at (x, z) facing yaw, showing footprint `shape`, from step k. Returns its id. */
  addAgent(info: AgentInfo, x: number, z: number, yaw: number, shape: number, k = 0): number {
    this.agents.push(info);
    this.tracks.push(new Track(k, x, z, yaw, shape));
    const reaches = info.shapes.map(footprintReach);
    this.shapeReaches.push(reaches);
    let maxR = 0;
    for (let i = 0; i < reaches.length; i++) if (reaches[i]! > maxR) maxR = reaches[i]!;
    this.agentMaxReach.push(maxR);
    return this.agents.length - 1;
  }

  /** The step a time falls in. */
  step(t: number): number {
    return Math.round(t / this.dt);
  }
  /** A person's last committed step. */
  end(id: number): number {
    return this.tracks[id]!.end;
  }
  /** A person's committed pose at step k (standing still past the end). */
  poseAt(id: number, k: number): { x: number; z: number; yaw: number; shape: number } {
    const t = this.tracks[id]!;
    const i = t.index(k);
    return { x: t.x[i]!, z: t.z[i]!, yaw: t.yaw[i]!, shape: t.shape[i]! };
  }

  /** Forget what lies before step k (nothing is ever planned into the past). */
  prune(k: number): void {
    for (const t of this.tracks) t.prune(k - 40);
    this.timed = this.timed.filter((r) => r.k1 >= k - 40);
    for (const g of this.gates.values()) g.windows = g.windows.filter((w) => w.k1 >= k - 40);
  }

  /**
   * A rectangle that is an obstacle to everyone but `owner` over steps k0..k1 (a parked rack, an open door; owner
   * -1 for everyone; k1 Infinity for good). A `key` lets a leg take it over later (`Motion.release`).
   */
  addTimedRect(rect: Rect, k0: number, k1: number, owner: number, key?: string): void {
    this.timed.push({ rect, k0, k1, owner, key });
  }

  /** The timed rectangle with this key that is held latest (a rack's current parking place), if any. */
  timedRect(key: string): { rect: Rect; k0: number; k1: number; owner: number } | null {
    let best: TimedRect | null = null;
    for (const r of this.timed) if (r.key === key && (!best || r.k1 > best.k1)) best = r;
    return best;
  }

  /** A gate (I6): a rectangle closed to everyone except the holder of a window on it, during the window. */
  addGate(key: string, rect: Rect): void {
    this.gates.set(key, { rect, windows: [] });
  }
  /** A gate's windows from step k on, for display and checks. */
  gateWindows(key: string, k = -Infinity): readonly { k0: number; k1: number; owner: number }[] {
    return (this.gates.get(key)?.windows ?? []).filter((w) => w.k1 >= k);
  }

  /** Footprint clearance from the static floor for a person `id` at a pose: min over circles of clearance - r. */
  staticRoom(id: number, x: number, z: number, yaw: number, shape: number): number {
    const circles = this.agents[id]!.shapes[shape];
    if (!circles || circles.length === 0) return Infinity;
    const s = Math.sin(yaw);
    const co = Math.cos(yaw);
    let worst = Infinity;
    for (let i = 0; i < circles.length; i++) {
      const c = circles[i]!;
      const wx = x + co * c.x + s * c.z;
      const wz = z - s * c.x + co * c.z;
      const g = c.high ? this.tall : this.grid;
      const q = g.clearanceLB(wx, wz);
      const room = (q >= c.r + STATIC_MARGIN ? q : g.clearance(wx, wz)) - c.r;
      if (room < worst) worst = room;
    }
    return worst;
  }

  /**
   * Dynamic obstacles for a path search by person `id` from step k: everyone else as they will stand at the end of
   * their committed tracks, and the timed rectangles held for longer than `longHold` seconds after k (a rack parked
   * for the shift; a door that shuts again in a moment is left to the timing, `planLeg`). Returns the clearance.
   */
  standingObstacles(id: number, k: number, longHold = 10, ignore: readonly string[] = []): DynamicClearance {
    let totalCircles = 0;
    for (let j = 0; j < this.tracks.length; j++) {
      if (j === id) continue;
      const tr = this.tracks[j]!;
      const shapes = this.agents[j]!.shapes[tr.shape[tr.x.length - 1]!];
      if (shapes) totalCircles += shapes.length;
    }
    const cx = new Float64Array(totalCircles);
    const cz = new Float64Array(totalCircles);
    const cr = new Float64Array(totalCircles);
    let nc = 0;
    for (let j = 0; j < this.tracks.length; j++) {
      if (j === id) continue;
      const tr = this.tracks[j]!;
      const last = tr.x.length - 1;
      const px = tr.x[last]!;
      const pz = tr.z[last]!;
      const yaw = tr.yaw[last]!;
      const s = Math.sin(yaw);
      const co = Math.cos(yaw);
      const shapes = this.agents[j]!.shapes[tr.shape[last]!];
      if (!shapes) continue;
      for (let i = 0; i < shapes.length; i++) {
        const c = shapes[i]!;
        cx[nc] = px + co * c.x + s * c.z;
        cz[nc] = pz - s * c.x + co * c.z;
        cr[nc] = c.r + PAIR_MARGIN;
        nc++;
      }
    }
    // Gates are closed to a search unless it means to pass one (and then the timing is left to `planLeg`).
    const rects = this.timed.filter((r) => r.owner !== id && r.k1 >= k + longHold / this.dt && !(r.key && ignore.includes(r.key))).map((r) => r.rect);
    for (const [key, g] of this.gates) if (!ignore.includes(key)) rects.push(g.rect);
    if (rects.length === 0) {
      return (x, z) => {
        let d = Infinity;
        for (let i = 0; i < nc; i++) {
          const r = cr[i]!;
          const lim = d + r;
          const dx = x - cx[i]!;
          if (dx >= lim || -dx >= lim) continue;
          const dz = z - cz[i]!;
          if (dz >= lim || -dz >= lim) continue;
          const d2 = dx * dx + dz * dz;
          if (lim < Infinity && d2 >= lim * lim) continue;
          const q = Math.hypot(dx, dz) - r;
          if (q < d) d = q;
        }
        return d;
      };
    }
    return (x, z) => {
      let d = Infinity;
      for (let i = 0; i < nc; i++) {
        const r = cr[i]!;
        const lim = d + r;
        const dx = x - cx[i]!;
        if (dx >= lim || -dx >= lim) continue;
        const dz = z - cz[i]!;
        if (dz >= lim || -dz >= lim) continue;
        const d2 = dx * dx + dz * dz;
        if (lim < Infinity && d2 >= lim * lim) continue;
        const q = Math.hypot(dx, dz) - r;
        if (q < d) d = q;
      }
      for (let i = 0; i < rects.length; i++) {
        const q = rectDistance(rects[i]!, x, z);
        if (q < d) d = q;
      }
      return d;
    };
  }

  /**
   * I1 for a motion: every sample, and enough points between samples that no circle is ever more than
   * STATIC_MARGIN from a checked position of itself, keeps every circle clear of the static floor by STATIC_MARGIN.
   */
  motionClearOfRoom(id: number, m: Motion): boolean {
    const reaches = this.shapeReaches[id]!;
    for (let i = 0; i < m.n; i++) {
      const xi = m.x[i]!;
      const zi = m.z[i]!;
      const yawi = m.yaw[i]!;
      const si = m.shape[i]!;
      if (this.staticRoom(id, xi, zi, yawi, si) < STATIC_MARGIN) return false;
      if (i + 1 >= m.n) continue;
      const dyaw = wrapPi(m.yaw[i + 1]! - yawi);
      const reach = reaches[si] ?? 0;
      // The farthest any circle moves over the step: the root's travel plus the turn swept at the circle's reach.
      const dx = m.x[i + 1]! - xi;
      const dz = m.z[i + 1]! - zi;
      const sweep = Math.hypot(dx, dz) + Math.abs(dyaw) * reach;
      const sub = Math.max(2, Math.ceil(sweep / STATIC_MARGIN));
      for (let q = 1; q < sub; q++) {
        const u = q / sub;
        if (this.staticRoom(id, xi + dx * u, zi + dz * u, yawi + dyaw * u, si) < STATIC_MARGIN / 2) return false;
      }
    }
    return true;
  }

  /**
   * Whether person `id`, standing at its current end pose until step k0 + delay and then following motion `m`
   * (from step k0 + delay, standing at its last sample afterwards), keeps clear of everyone else's committed track
   * and of the timed rectangles, and whether its own timed rectangles keep clear of everyone else (I2-I4).
   */
  legClear(id: number, k0: number, delay: number, m: Motion): boolean {
    const me = this.tracks[id]!;
    const meLast = me.x.length - 1;
    const spX = me.x[meLast]!;
    const spZ = me.z[meLast]!;
    const spYaw = me.yaw[meLast]!;
    const spShape = me.shape[meLast]!;
    const kStart = k0 + delay;
    const mLast = m.n - 1;
    const kMine = kStart + mLast;
    const myShapes = this.agents[id]!.shapes;
    const myReach = this.agentMaxReach[id]!;
    const mx = m.x;
    const mz = m.z;
    const myaw = m.yaw;
    const mshape = m.shape;
    const mine = (k: number, out: { x: number; z: number; yaw: number; shape: number }) => {
      if (k < kStart) {
        out.x = spX;
        out.z = spZ;
        out.yaw = spYaw;
        out.shape = spShape;
        return;
      }
      const i = k - kStart;
      const idx = i < mLast ? i : mLast;
      out.x = mx[idx]!;
      out.z = mz[idx]!;
      out.yaw = myaw[idx]!;
      out.shape = mshape[idx]!;
    };
    const A0 = _L_A0;
    const A1 = _L_A1;
    const B0 = _L_B0;
    const B1 = _L_B1;
    const pairMarginSpeed = PAIR_MARGIN + 2 * MAX_SPEED * this.dt;
    for (let j = 0; j < this.tracks.length; j++) {
      if (j === id) continue;
      const other = this.tracks[j]!;
      const theirShapes = this.agents[j]!.shapes;
      const reach = myReach + this.agentMaxReach[j]! + pairMarginSpeed;
      const reachSq = reach * reach;
      const ox = other.x;
      const oz = other.z;
      const oyaw = other.yaw;
      const oshape = other.shape;
      const ok0 = other.k0;
      const oLast = ox.length - 1;
      const otherEnd = ok0 + oLast;
      const kEnd = (kMine > otherEnd ? kMine : otherEnd) + 1;
      for (let k = k0; k < kEnd; k++) {
        // When both agents are stationary before kStart (neither moves until kStart), one step covers the whole span.
        if (k > k0 && k + 1 < kStart && k >= otherEnd) {
          k = kStart - 2;
          continue;
        }
        mine(k, A0);
        const iaRaw = k - ok0;
        const ia = iaRaw < 0 ? 0 : iaRaw > oLast ? oLast : iaRaw;
        const bx0 = ox[ia]!;
        const bz0 = oz[ia]!;
        const dx = A0.x - bx0;
        const dz = A0.z - bz0;
        if (dx * dx + dz * dz > reachSq) continue;
        mine(k + 1, A1);
        const ibRaw = iaRaw + 1;
        const ib = ibRaw < 0 ? 0 : ibRaw > oLast ? oLast : ibRaw;
        B0.x = bx0;
        B0.z = bz0;
        B0.yaw = oyaw[ia]!;
        B0.shape = oshape[ia]!;
        B1.x = ox[ib]!;
        B1.z = oz[ib]!;
        B1.yaw = oyaw[ib]!;
        B1.shape = oshape[ib]!;
        if (!pairClear(myShapes, A0, A1, theirShapes, B0, B1)) return false;
      }
    }
    if (this.timed.length === 0 && (!m.timed || m.timed.length === 0) && this.gates.size === 0) return true;
    // What this leg takes over stops being an obstacle the step its hands take it.
    const released = new Map<string, number>();
    for (const r of m.release ?? []) released.set(r.key, kStart + r.k);
    const myRectClear = (rect: Rect, ka: number, kb: number) => {
      // Past my last sample I stand still: one more step covers the rest of any hold, however long.
      const kc = Math.min(kb, Math.max(ka, kMine + 1));
      for (let k = ka; k <= kc; k++) {
        mine(k, A0);
        for (const c of myShapes[A0.shape] ?? []) {
          circleWorld(c, A0.x, A0.z, A0.yaw, _a);
          if (rectDistance(rect, _a.x, _a.z) < c.r + PAIR_MARGIN) return false;
        }
      }
      return true;
    };
    // Timed rectangles held by others (or by nobody), against my circles.
    for (const tr of this.timed) {
      if (tr.owner === id) continue;
      const rel = tr.key !== undefined ? released.get(tr.key) : undefined;
      const k1 = rel !== undefined ? Math.min(tr.k1, rel - 1) : tr.k1;
      if (k1 < k0) continue;
      if (!myRectClear(tr.rect, Math.max(k0, tr.k0), k1)) return false;
    }
    // My timed rectangles, against everyone else (they stand still past their tracks' ends), against the other
    // rectangles held at the same time, and against me when I leave them to everyone.
    for (const tr of m.timed ?? []) {
      const ka = kStart + tr.k0;
      const kb = kStart + tr.k1;
      for (let j = 0; j < this.tracks.length; j++) {
        if (j === id) continue;
        const other = this.tracks[j]!;
        const kc = Math.min(kb, Math.max(ka, other.end + 1));
        for (let k = ka; k <= kc; k++) {
          const i = other.index(k);
          for (const c of this.agents[j]!.shapes[other.shape[i]!] ?? []) {
            circleWorld(c, other.x[i]!, other.z[i]!, other.yaw[i]!, _a);
            if (rectDistance(tr.rect, _a.x, _a.z) < c.r + PAIR_MARGIN) return false;
          }
        }
      }
      for (const o of this.timed) {
        const rel = o.key !== undefined ? released.get(o.key) : undefined;
        const k1 = rel !== undefined ? Math.min(o.k1, rel - 1) : o.k1;
        if (o.k0 <= kb && ka <= k1 && rectsNear(o.rect, tr.rect, PAIR_MARGIN)) return false;
      }
      if (tr.owner !== undefined && tr.owner !== id && !myRectClear(tr.rect, ka, kb)) return false;
    }
    // Gates (I6): my windows clash with nobody's, and outside them I keep out.
    for (const [key, g] of this.gates) {
      const wins = (m.gates ?? []).filter((w) => w.key === key).map((w) => [kStart + w.k0, kStart + w.k1] as const);
      for (const [a, b] of wins) for (const w of g.windows) if (w.owner !== id && w.k0 <= b && a <= w.k1) return false;
      for (let k = k0; k <= kMine + 1; k++) {
        if (wins.some(([a, b]) => a <= k && k <= b)) continue;
        if (g.windows.some((w) => w.owner === id && w.k0 <= k && k <= w.k1)) continue;
        mine(k, A0);
        for (const c of myShapes[A0.shape] ?? []) {
          circleWorld(c, A0.x, A0.z, A0.yaw, _a);
          if (rectDistance(g.rect, _a.x, _a.z) < c.r + PAIR_MARGIN) return false;
        }
      }
    }
    return true;
  }

  /**
   * Keep person `id` standing where its track ends up to step k. Always safe: by I3 everyone else's legs were
   * checked against this person standing there for ever.
   */
  wait(id: number, k: number): void {
    const t = this.tracks[id]!;
    const i = t.x.length - 1;
    for (let q = t.end + 1; q <= k; q++) {
      t.x.push(t.x[i]!);
      t.z.push(t.z[i]!);
      t.yaw.push(t.yaw[i]!);
      t.shape.push(t.shape[i]!);
    }
  }

  /** Commit a checked leg: person `id` stands until k0 + delay, then follows `m`. */
  commit(id: number, k0: number, delay: number, m: Motion): void {
    const t = this.tracks[id]!;
    const p = this.poseAt(id, t.end);
    // Standing from the track's end up to the departure.
    for (let k = t.end + 1; k < k0 + delay; k++) {
      t.x.push(p.x);
      t.z.push(p.z);
      t.yaw.push(p.yaw);
      t.shape.push(p.shape);
    }
    for (let i = 0; i < m.n; i++) {
      t.x.push(m.x[i]!);
      t.z.push(m.z[i]!);
      t.yaw.push(m.yaw[i]!);
      t.shape.push(m.shape[i]!);
    }
    const kStart = k0 + delay;
    for (const r of m.release ?? [])
      for (const tr of this.timed) if (tr.key === r.key) tr.k1 = Math.min(tr.k1, kStart + r.k - 1);
    for (const tr of m.timed ?? []) this.timed.push({ rect: tr.rect, k0: kStart + tr.k0, k1: kStart + tr.k1, owner: tr.owner ?? id, key: tr.key });
    for (const w of m.gates ?? []) this.gates.get(w.key)?.windows.push({ k0: kStart + w.k0, k1: kStart + w.k1, owner: id });
  }

  /**
   * Choose when a leg starts: the first candidate (in the caller's order of preference: path variant, then speed)
   * and the shortest wait up to `maxDelay` seconds that keeps the leg clear of the room and of everyone, and commit
   * it. Person `id` must have been committed up to k0 - 1 (its track's end is k0 - 1 or later is not allowed).
   */
  planLeg(id: number, k0: number, candidates: readonly LegCandidate[], maxDelay = 8): LegVerdict {
    const t = this.tracks[id]!;
    if (t.end >= k0) return { ok: false, reason: `track already committed to ${t.end} >= ${k0}` };
    const maxD = Math.round(maxDelay / this.dt);
    const nCands = candidates.length;
    const made: (Motion | null | undefined)[] = new Array(nCands);
    const stepSmall = Math.max(1, Math.round(0.25 / this.dt));
    const stepLarge = Math.round(1 / this.dt);
    const smallLimit = 2 / this.dt;
    let any = false;
    for (let d = 0; d <= maxD; d += d < smallLimit ? stepSmall : stepLarge) {
      for (let ci = 0; ci < nCands; ci++) {
        let m = made[ci];
        if (m === undefined) {
          const c = candidates[ci]!;
          const raw = c.motion !== undefined ? c.motion : (c.realize?.() ?? null);
          m = raw && this.motionClearOfRoom(id, raw) ? raw : null;
          made[ci] = m;
        }
        if (!m) continue;
        any = true;
        if (this.legClear(id, k0, d, m)) {
          this.commit(id, k0, d, m);
          const c = candidates[ci]!;
          return { ok: true, delay: d * this.dt, speed: c.speed, variant: c.variant };
        }
      }
    }
    return { ok: false, reason: any ? "every slot meets someone" : "no candidate keeps clear of the room" };
  }

  /**
   * `planLeg` in slices: it yields after each candidate it makes and each slot it checks, and returns the verdict.
   * Nothing is committed until the end, and the caller must not commit anything else for `id` meanwhile.
   */
  *planLegSteps(id: number, k0: number, candidates: readonly LegCandidate[], maxDelay = 8): Generator<void, LegVerdict> {
    const t = this.tracks[id]!;
    if (t.end >= k0) return { ok: false, reason: `track already committed to ${t.end} >= ${k0}` };
    const maxD = Math.round(maxDelay / this.dt);
    // Each candidate is made and checked against the room at most once, when first needed.
    const made = new Map<LegCandidate, Motion | null>();
    const motionOf = (c: LegCandidate): Motion | null => {
      if (made.has(c)) return made.get(c)!;
      const m = c.motion !== undefined ? c.motion : (c.realize?.() ?? null);
      const ok = m && this.motionClearOfRoom(id, m) ? m : null;
      made.set(c, ok);
      return ok;
    };
    // Waits in growing steps: a quarter second at first, a second later on.
    const delays: number[] = [];
    for (let d = 0; d <= maxD; d += d < 2 / this.dt ? Math.max(1, Math.round(0.25 / this.dt)) : Math.round(1 / this.dt)) delays.push(d);
    let any = false;
    for (const d of delays)
      for (const c of candidates) {
        const fresh = !made.has(c);
        const m = motionOf(c);
        if (fresh) yield;
        if (!m) continue;
        any = true;
        const clear = this.legClear(id, k0, d, m);
        yield;
        if (clear) {
          this.commit(id, k0, d, m);
          return { ok: true, delay: d * this.dt, speed: c.speed, variant: c.variant };
        }
      }
    return { ok: false, reason: any ? "every slot meets someone" : "no candidate keeps clear of the room" };
  }

  /**
   * Measure the least gap between any two people's circles (beyond their radii) over steps k0..k1 on the committed
   * tracks — identical to `audit(k0, k1).minPairGap`, skipping static-room/rect/gate work when callers only need pair gap.
   */
  minPairGap(k0: number, k1: number): number {
    const nAgents = this.tracks.length;
    if (nAgents < 2) return Infinity;
    let maxCircles = 0;
    for (let i = 0; i < nAgents; i++) {
      for (const sh of this.agents[i]!.shapes) if (sh.length > maxCircles) maxCircles = sh.length;
    }
    const stride = Math.max(1, maxCircles);
    const wx = new Float64Array(nAgents * stride);
    const wz = new Float64Array(nAgents * stride);
    const wr = new Float64Array(nAgents * stride);
    const counts = new Int32Array(nAgents);
    const rx = new Float64Array(nAgents);
    const rz = new Float64Array(nAgents);
    const reaches = new Float64Array(nAgents);
    let minPairGap = Infinity;
    for (let k = k0; k <= k1; k++) {
      for (let i = 0; i < nAgents; i++) {
        const tr = this.tracks[i]!;
        const idx = tr.index(k);
        const ax = tr.x[idx]!;
        const az = tr.z[idx]!;
        const ayaw = tr.yaw[idx]!;
        const ashape = tr.shape[idx]!;
        rx[i] = ax;
        rz[i] = az;
        reaches[i] = this.shapeReaches[i]![ashape] ?? 0;
        const sh = this.agents[i]!.shapes[ashape];
        const base = i * stride;
        if (!sh || sh.length === 0) {
          counts[i] = 0;
          continue;
        }
        const s = Math.sin(ayaw);
        const co = Math.cos(ayaw);
        counts[i] = sh.length;
        for (let ci = 0; ci < sh.length; ci++) {
          const c = sh[ci]!;
          wx[base + ci] = ax + co * c.x + s * c.z;
          wz[base + ci] = az - s * c.x + co * c.z;
          wr[base + ci] = c.r;
        }
      }
      for (let i = 0; i < nAgents; i++) {
        const na = counts[i]!;
        if (na === 0) continue;
        const baseA = i * stride;
        const axi = rx[i]!;
        const azi = rz[i]!;
        const ri = reaches[i]!;
        for (let j = i + 1; j < nAgents; j++) {
          const nb = counts[j]!;
          if (nb === 0) continue;
          if (minPairGap < Infinity) {
            const bound = minPairGap + ri + reaches[j]! + 1e-9;
            if (bound > 0) {
              const rdx = axi - rx[j]!;
              const rdz = azi - rz[j]!;
              if (rdx * rdx + rdz * rdz >= bound * bound) continue;
            }
          }
          const baseB = j * stride;
          for (let a = 0; a < na; a++) {
            const cax = wx[baseA + a]!;
            const caz = wz[baseA + a]!;
            const car = wr[baseA + a]!;
            for (let b = 0; b < nb; b++) {
              const g = Math.hypot(cax - wx[baseB + b]!, caz - wz[baseB + b]!) - car - wr[baseB + b]!;
              if (g < minPairGap) minPairGap = g;
            }
          }
        }
      }
    }
    return minPairGap;
  }

  /**
   * Measure the invariants over steps k0..k1 on the committed tracks: the least gap between any two people's
   * circles (beyond their radii), and the least static room of any circle (beyond its radius).
   */
  audit(k0: number, k1: number): { minPairGap: number; minStaticRoom: number; pair: [number, number] | null; minRectGap: number; gateIntrusions: number } {
    let minPairGap = Infinity;
    let minStaticRoom = Infinity;
    let minRectGap = Infinity;
    let gateIntrusions = 0;
    let pair: [number, number] | null = null;
    const nAgents = this.tracks.length;
    let maxCircles = 0;
    for (let i = 0; i < nAgents; i++) {
      for (const sh of this.agents[i]!.shapes) if (sh.length > maxCircles) maxCircles = sh.length;
    }
    const stride = Math.max(1, maxCircles);
    const wx = new Float64Array(nAgents * stride);
    const wz = new Float64Array(nAgents * stride);
    const wr = new Float64Array(nAgents * stride);
    const counts = new Int32Array(nAgents);
    const rx = new Float64Array(nAgents);
    const rz = new Float64Array(nAgents);
    const reaches = new Float64Array(nAgents);
    const hasTimed = this.timed.length > 0;
    const hasGates = this.gates.size > 0;
    for (let k = k0; k <= k1; k++) {
      for (let i = 0; i < nAgents; i++) {
        const tr = this.tracks[i]!;
        const idx = tr.index(k);
        const ax = tr.x[idx]!;
        const az = tr.z[idx]!;
        const ayaw = tr.yaw[idx]!;
        const ashape = tr.shape[idx]!;
        rx[i] = ax;
        rz[i] = az;
        reaches[i] = this.shapeReaches[i]![ashape] ?? 0;
        const sh = this.agents[i]!.shapes[ashape];
        const base = i * stride;
        if (!sh || sh.length === 0) {
          counts[i] = 0;
          continue;
        }
        const s = Math.sin(ayaw);
        const co = Math.cos(ayaw);
        counts[i] = sh.length;
        for (let ci = 0; ci < sh.length; ci++) {
          const c = sh[ci]!;
          const cx = ax + co * c.x + s * c.z;
          const cz = az - s * c.x + co * c.z;
          wx[base + ci] = cx;
          wz[base + ci] = cz;
          wr[base + ci] = c.r;
          const gGrid = c.high ? this.tall : this.grid;
          const qlb = gGrid.clearanceLB(cx, cz);
          const room = (qlb >= c.r + STATIC_MARGIN ? qlb : gGrid.clearance(cx, cz)) - c.r;
          if (room < minStaticRoom) minStaticRoom = room;
          if (hasTimed) {
            for (const trRect of this.timed) {
              if (trRect.owner === i || k < trRect.k0 || k > trRect.k1) continue;
              const rg = rectDistance(trRect.rect, cx, cz) - c.r;
              if (rg < minRectGap) minRectGap = rg;
            }
          }
          if (hasGates) {
            for (const g of this.gates.values()) {
              if (g.windows.some((w) => w.owner === i && w.k0 <= k && k <= w.k1)) continue;
              if (rectDistance(g.rect, cx, cz) < c.r) gateIntrusions++;
            }
          }
        }
      }
      for (let i = 0; i < nAgents; i++) {
        const na = counts[i]!;
        if (na === 0) continue;
        const baseA = i * stride;
        const axi = rx[i]!;
        const azi = rz[i]!;
        const ri = reaches[i]!;
        for (let j = i + 1; j < nAgents; j++) {
          const nb = counts[j]!;
          if (nb === 0) continue;
          if (minPairGap < Infinity) {
            const bound = minPairGap + ri + reaches[j]! + 1e-9;
            if (bound > 0) {
              const rdx = axi - rx[j]!;
              const rdz = azi - rz[j]!;
              if (rdx * rdx + rdz * rdz >= bound * bound) continue;
            }
          }
          const baseB = j * stride;
          for (let a = 0; a < na; a++) {
            const cax = wx[baseA + a]!;
            const caz = wz[baseA + a]!;
            const car = wr[baseA + a]!;
            for (let b = 0; b < nb; b++) {
              const g = Math.hypot(cax - wx[baseB + b]!, caz - wz[baseB + b]!) - car - wr[baseB + b]!;
              if (g < minPairGap) {
                minPairGap = g;
                pair = [i, j];
              }
            }
          }
        }
      }
    }
    return { minPairGap, minStaticRoom, pair, minRectGap, gateIntrusions };
  }
}

export function wrapPi(a: number): number {
  let x = (a + Math.PI) % (Math.PI * 2);
  if (x < 0) x += Math.PI * 2;
  return x - Math.PI;
}

/**
 * Whether two bodies keep PAIR_MARGIN between every pair of their circles over one step, each moving in a straight
 * line from its pose at the step's start to its pose at its end: the closest approach of each pair on that interval.
 * A body that changes footprint over the step (stops walking, picks up a pan) is taken to show both footprints the
 * whole step, each circle moving with the body.
 */
function pairClear(
  sa: readonly Footprint[],
  a0: { x: number; z: number; yaw: number; shape: number },
  a1: { x: number; z: number; yaw: number; shape: number },
  sb: readonly Footprint[],
  b0: { x: number; z: number; yaw: number; shape: number },
  b1: { x: number; z: number; yaw: number; shape: number },
): boolean {
  const fa = sa[a0.shape] ?? [];
  const fb = sb[b0.shape] ?? [];
  const fa1 = a1.shape !== a0.shape ? (sa[a1.shape] ?? []) : null;
  const fb1 = b1.shape !== b0.shape ? (sb[b1.shape] ?? []) : null;
  const na = fa.length + (fa1?.length ?? 0);
  const nb = fb.length + (fb1?.length ?? 0);
  if (na === 0 || nb === 0) return true;
  const sa0 = Math.sin(a0.yaw);
  const ca0 = Math.cos(a0.yaw);
  const sa1 = Math.sin(a1.yaw);
  const ca1 = Math.cos(a1.yaw);
  const sb0 = Math.sin(b0.yaw);
  const cb0 = Math.cos(b0.yaw);
  const sb1 = Math.sin(b1.yaw);
  const cb1 = Math.cos(b1.yaw);
  for (let i = 0; i < na; i++) {
    const ca = i < fa.length ? fa[i]! : fa1![i - fa.length]!;
    const ax0 = a0.x + ca0 * ca.x + sa0 * ca.z;
    const az0 = a0.z - sa0 * ca.x + ca0 * ca.z;
    const ax1 = a1.x + ca1 * ca.x + sa1 * ca.z;
    const az1 = a1.z - sa1 * ca.x + ca1 * ca.z;
    for (let j = 0; j < nb; j++) {
      const cb = j < fb.length ? fb[j]! : fb1![j - fb.length]!;
      const bx0 = b0.x + cb0 * cb.x + sb0 * cb.z;
      const bz0 = b0.z - sb0 * cb.x + cb0 * cb.z;
      const bx1 = b1.x + cb1 * cb.x + sb1 * cb.z;
      const bz1 = b1.z - sb1 * cb.x + cb1 * cb.z;
      // Relative motion p(u) = p0 + (p1 - p0) u, u in [0, 1].
      const px = ax0 - bx0;
      const pz = az0 - bz0;
      const vx = ax1 - bx1 - px;
      const vz = az1 - bz1 - pz;
      const vv = vx * vx + vz * vz;
      const u = vv > 1e-12 ? Math.max(0, Math.min(1, -(px * vx + pz * vz) / vv)) : 0;
      const dx = px + vx * u;
      const dz = pz + vz * u;
      const need = ca.r + cb.r + PAIR_MARGIN;
      if (dx * dx + dz * dz < need * need) return false;
    }
  }
  return true;
}
