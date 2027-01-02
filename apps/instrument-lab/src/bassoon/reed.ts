import * as T from "three";
import { Bench, Finishes, V, up, station, turn, hoop, show, mix, sqrt, abs, rod, cos, sin, tau } from "./craft";
import { clamp, type Frame } from "./data";

const end = station(0).center;
const along = station(5).center.sub(end).normalize();
export const across = up.clone().cross(along).normalize();
export const normal = along.clone().cross(across);

// Same parabolic rim in the magnifier, cycle trace and 3D blade,
// in millimetres. Both margins are seated outside the active span.
export function clearance(mean: number, rest: number, u: number) {
  const bow = 0.55 * rest + 0.95 * mean;
  return Math.max(0, mean + 0.028 * u + bow * (1 / 3 - u * u));
}

export function slot(row: Frame) {
  if (row.onset) return {
    mean: row.onset[1]!, open: row.onset[2]!, width: row.onset[3]!,
    rest: row.onset[4]!, jet: row.onset[11]!, pressure: row.onset[0]!,
  };
  if (row.tip) return {
    mean: row.tip[1]!, open: row.tip[2]!, width: row.tip[3]!,
    rest: row.tip[4]!, jet: row.tip[5]!, pressure: row.tip[0]!,
  };
  const mean = row.body?.[251] ?? 0.00060;
  return { mean, open: row.body?.[256] ?? 0, width: row.body?.[257] ?? 0, rest: row.body?.[258] ?? 0.00060,
    jet: row.body?.[250] ?? 0, pressure: NaN };
}

// A strip on each face, returned over the tip and the two fine edges.
// The slot is the same bowed clearance as fs-wind-live/src/slot.rs.
// Its acoustically effective width is narrower than the cane blank.
// Behind the free end only the continuation of the bend is illustrative.
function blade(parent: T.Group, m: Finishes, sign: number) {
  const rows = 28, cols = 56, count = (rows + 1) * (cols + 1);
  const p = new T.BufferAttribute(new Float32Array(count * 6), 3);
  const face: number[] = [], inner: number[] = [];
  function quad(a: number, b: number, c: number, d: number, ij = face) {
    if (sign === 1) ij.push(a, c, b, b, c, d);
    else ij.push(a, b, c, b, d, c);
  }
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const k = i * (cols + 1) + j, l = k + cols + 1;
      const a = k + count, b = l + count;
      quad(k, k + 1, l, l + 1);
      quad(a, b, a + 1, b + 1, inner);
      if (i === 0) quad(k, a, k + 1, a + 1);
      if (j === 0) quad(k, l, a, b);
      if (j === cols - 1) quad(k + 1, a + 1, l + 1, b + 1);
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", p);
  g.setIndex(face);
  g.boundingSphere = new T.Sphere(V(0, 0, 14), 19);
  // A tight cavity occludes almost all the room light. The fibres
  // run lengthwise. Leave the exposed edge bright in both materials.
  const pigment = new T.BufferAttribute(new Float32Array(count * 6), 3);
  for (let i = 0; i <= rows; i++) {
    for (let j = 0; j <= cols; j++) {
      const k = i * (cols + 1) + j;
      const glow = 0.87 + 0.036 * cos(j * 27.51 + i * 0.21) + 0.095 * cos(j * 8.9);
      pigment.setXYZ(k, glow, glow * 0.925, glow * 0.80);
      const indirect = i ? 0.012 + 0.037 / (i * i) : 0.24;
      pigment.setXYZ(k + count, indirect, indirect * 0.53, indirect * 0.23);
    }
  }
  g.setAttribute("color", pigment);
  show(parent, g, m.leaf);
  // Share the moving vertices. The room's studio reflection cannot
  // reach the inside of a closed slit, even at a grazing angle.
  const cavity = new T.BufferGeometry();
  cavity.setIndex(inner);
  cavity.setAttribute("position", p);
  cavity.setAttribute("color", pigment);
  cavity.boundingSphere = g.boundingSphere;
  show(parent, cavity, new T.MeshBasicMaterial({ vertexColors: true, color: 0xe1ac73 }));
  const curve = [7.25, 5.1, 3.6];
  return (gap: number, rest: number, metal: boolean) => {
    const gauge = metal ? 0.4679 : 1;
    for (let i = 0; i <= rows; i++) {
      const f = i / rows, z = 27 * f;
      const radius = z < 15 ? mix(curve[0]!, curve[1]!, z / 15) : mix(curve[1]!, curve[2]!, (z - 15) / 12);
      const root = z < 15 ? mix(0, 2.35, z / 15) : mix(2.35, 3.15, (z - 15) / 12);
      for (let j = 0; j <= cols; j++) {
        const q = j / cols * 2 - 1, x = radius * q;
        const u = clamp(x / 4.65, -1, 1);
        const edge = clearance(gap, rest, u);
        const close = clamp((1 - abs(q)) / 0.32);
        const height = edge * 0.5 * close * (1 - f) ** 2 + root * sqrt(1 - q * q);
        const k = i * (cols + 1) + j;
        const thickness = gauge * (0.1 + 0.42 * f + 0.045 * (1 - q * q) * sin(f * Math.PI));
        p.setXYZ(k, x, sign * (height + thickness), z);
        p.setXYZ(k + count, x, sign * height, z);
      }
    }
    p.needsUpdate = true;
    g.computeVertexNormals();
  };
}

export class Reed {
  group = new T.Group();
  private leaves: ReturnType<typeof blade>[];
  private previous = "";
  constructor(m: Finishes) {
    this.group.position.copy(end);
    this.group.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(across, normal, along));
    this.leaves = [blade(this.group, m, 1), blade(this.group, m, -1)];
    const b = new Bench();
    const z = V(0, 0, 1);
    b.add(m.cane, turn(V(), z, [[26, 3.81], [31, 3.57], [40, 3.31], [54, 3.19], [54, 2.79]]));
    // The inner wall is in permanent shade. Join it to the smaller
    // bore at the socket and compress the throat at the binding.
    b.add(m.shade, turn(V(), z, [[45.1, 2.79], [45, station(45).bore - 0.05], [42, 2.45],
      [27.1, 3.05], [26.6, 3.43], [25, 3.15], [22, 2.65]], 72));
    for (const h of [23.8, 24.38, 26.75, 27.3, 39.3, 39.85]) {
      const r = h < 26 ? 3.95 : h < 31 ? 3.82 : 3.44;
      const ring = hoop(V(0, 0, h), z, r, 0.29);
      if (h < 26) ring.scale(1.07, 0.92, 1);
      b.add(m.brass, ring);
    }
    for (const h of [23.8, 26.75]) {
      const points = Array.from({ length: 12 }, (_, i) => V(3.8 + i / 10, 0.32 * cos(tau * i / 6), h + 0.29 * sin(tau * i / 6)));
      b.add(m.brass, rod(0.25, ...points));
    }
    b.add(m.binding, turn(V(), z, [[29.7, 3.53], [30, 3.91], [39.4, 3.88], [40.3, 4.61],
      [41.8, 4.95], [43.6, 4.87], [45, 4.52], [46, 3.78], [52.8, 3.63], [53, 3.25]]));
    for (let i = 0; i < 51; i++) {
      const s = 30.33 + i * 0.44;
      const r = s < 39.4 ? 3.85 : s < 46 ? 3.92 + 0.94 * sin((s - 39.4) * Math.PI / 6.6) : 3.62;
      b.add(i < 2 || i > 48 ? m.brass : m.binding, hoop(V(0, 0, s), z, r, 0.17));
    }
    b.flush(this.group);
    this.pose(0.58, 0.58, false);
  }
  private pose(mean: number, rest: number, gold: boolean) {
    const id = [mean, rest, gold].join("/");
    if (id === this.previous) return;
    this.previous = id;
    for (const leaf of this.leaves) leaf(mean, rest, gold);
  }
  update(row: Frame) {
    const state = slot(row);
    this.pose(1e3 * state.mean, 1e3 * state.rest, row.version === "gold");
  }
}
