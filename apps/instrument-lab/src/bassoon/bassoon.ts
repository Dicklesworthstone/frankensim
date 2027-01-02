import * as T from "three";
import { drilled } from "../oboeMechanism";
import { clamp, geometry, type Row } from "./data";
import { Bench, Finishes, V, PI, abs, cos, sin, axis, bead, frame, hoop, joints, length,
  mix, mouth, rod, show, station, sweep, tau, turn, up } from "./craft";

const [socket, wing, u0, u1, boot, bell] = joints as [number, number, number, number, number, number, number];
const half = (u1 - u0) / PI;
const tip = 45;
const ports = geometry.holes.map((h, i) => ({
  at: mouth(i), x: h[3] * 1000, radius: h[5] * 1000, pad: h[6] * 1000, lift: h[7] * 1000,
  angle: h[4], chimney: h[8] * 1000, n: axis(h[4]), side: axis(h[4] + PI / 2),
}));

// Reuse the woodwind drill and unwrap one leg at a time. Keep the seam
// away from every opening. The outer and inner mouths of an oblique
// drilling are at different heights. Warp only the outside chart, keeping
// every inside intersection at its station in the acoustic description.
function jacket(parent: T.Group, m: Finishes, start: number, end: number, down: boolean) {
  const active = ports.filter(p => p.x > start && p.x < end);
  const origin = -PI / 2, sign = down ? -1 : 1;
  const specs = active.map(p => {
    const theta = sign * p.angle - origin;
    return { x: p.x, r: p.radius, angle: Math.atan2(sin(theta), cos(theta)), body: station(p.x).r,
      seat: station(p.x).r + 1, chimney: p.chimney };
  });
  const shifted = [[start, 0], ...active.map(p => [p.x, p.at.y - station(p.x).center.y]), [end, 0]] as [number, number][];
  type Profile = [number, number][];
  const outside: Profile = [], inside: Profile = [];
  const at = [start, ...geometry.stations.map(x => x[0] * 1e3).filter(x => x > start && x < end), end];
  // Suppress consecutive collinear stations. Retain the two samples
  // on either side of any step or taper change.
  for (let i = 0; i < at.length; i++) {
    const s = at[i]!, r = station(s);
    if (i && i < at.length - 1) {
      const a = at[i - 1]!, b = at[i + 1]!, p = station(a), q = station(b);
      if (abs(mix(p.r, q.r, (s - a) / (b - a)) - r.r) < 0.00015 &&
          abs(mix(p.bore, q.bore, (s - a) / (b - a)) - r.bore) < 0.00015) continue;
    }
    outside.push([s, r.r]);
    inside.push([s, r.bore]);
  }
  const { shell, lumen, walls } = drilled(specs, [[start, 0], ...outside, [end, 0]], inside);
  for (const g of [shell, lumen, walls]) {
    const pos = g.getAttribute("position"), norm = g.getAttribute("normal");
    for (let i = 0; i < pos.count; i++) {
      const s = pos.getX(i);
      const radial = (a: number, b: number) =>
        axis(sign * (Math.atan2(b, a) + origin)).multiplyScalar(Math.hypot(a, b));
      const v = station(s).center.add(radial(pos.getY(i), pos.getZ(i)));
      if (g === shell || (g === walls && !(i % 2))) {
        const k = Math.max(1, shifted.findIndex(([x]) => x >= s));
        const [a, u] = shifted[k - 1]!, [b, w] = shifted[k]!;
        v.y += mix(u, w, clamp((s - a) / (b - a)));
      }
      pos.setXYZ(i, v.x, v.y, v.z);
      const n = radial(norm.getY(i), norm.getZ(i));
      norm.setXYZ(i, n.x, sign * norm.getX(i), n.z);
    }
    if (g === walls) g.computeVertexNormals();
    show(parent, g, g === shell ? m.wood : m.lining);
  }
}

function oval(y: number, tall: number, r: number, bevel = 0.5) {
  const path = new T.Shape();
  path.moveTo(-half, -r);
  path.lineTo(half, -r);
  path.absarc(half, 0, r, -PI / 2, PI / 2, false);
  path.lineTo(-half, r);
  path.absarc(-half, 0, r, PI / 2, 1.5 * PI, false);
  return new T.ExtrudeGeometry(path, { depth: tall, curveSegments: 20, bevelSegments: 4,
    bevelSize: bevel, bevelThickness: bevel }).rotateX(-PI / 2).translate(0, y, 0);
}

function bands(b: Bench, m: Finishes, s: number, lower: number, upper: number, gauge: number) {
  const { r, center } = station(s);
  const h = r + gauge;
  b.add(m.silver, turn(center, up, [
    [lower, r - 0.7], [lower, h - 0.4], [lower + 0.45, h - 0.04], [lower + 1.1, h],
    [upper - 1.1, h], [upper - 0.45, h - 0.04], [upper, h - 0.4], [upper, r - 0.7],
  ], 88));
  for (const edge of [lower + 1.8, upper - 1.8])
    b.add(m.antique, hoop(center.clone().addScaledVector(up, edge), up, h + 0.025, 0.18));
}

function casework(group: T.Group, b: Bench, m: Finishes) {
  jacket(group, m, socket + 1.1, wing, true);
  jacket(group, m, wing, u0, true);
  jacket(group, m, u1, boot, false);
  jacket(group, m, boot, bell, false);
  jacket(group, m, bell, length, false);
  // The two boot channels share one web. A removable nickel boot cap
  // encloses the actual U bend. Its two flanges follow the common oval.
  b.add(m.wood, new T.BoxGeometry(2 * half, 339.6, 30.6).translate(0, 170, 0));
  b.add(m.silver, oval(-40, 47.4, 17.65, 1.25));
  b.add(m.antique, oval(-33, 1.3, 19.05, 0.2));
  b.add(m.silver, oval(-30.5, 0.7, 18.96, 0.2));
  b.add(m.silver, oval(330.4, 13.7, 18.05, 0.7));
  b.add(m.antique, oval(331.8, 0.7, 18.82, 0.22));
  for (const s of [-1, 1]) {
    const p = V(s * half, -41, 0);
    b.add(m.ebony, turn(p, up, [[-3,0],[-3,4],[-2.5,5],[0,5]], 28));
  }
  // Socket tenon shoulders, bell ferrule, two rolled rim beads.
  bands(b, m, socket + 6, -17, 5, 1.05);
  bands(b, m, wing - 16, -11, 7, 1.15);
  bands(b, m, boot + 11, -7, 10, 1.35);
  bands(b, m, bell, -11, 10.5, 1.48);
  const rim = station(length).center;
  b.add(m.ferrule, turn(rim, up, [
    [-8.4, 27.8], [-8.4, 29.3], [-7.9, 30.3], [-6, 30.55],
    [-3.1, 30.66], [-1.1, 30.23], [0.5, 29.65], [1.2, 28.2], [1.2, 19.5],
    [0.62, 18.54], [-0.28, 18.24], [-3.2, 18.32],
  ], 120));
  b.add(m.brass, hoop(rim.clone().addScaledVector(up, -8.65), up, 28.85, 0.45));
  b.add(m.silver, sweep(tip, socket + 0.1, 172, s => s >= socket - 5 ? 5.27 : station(s).r, 48));
  // Looking between the leaves, the light dies away around the crook.
  // A true inward-facing wall continues to the receiver.
  const tube = sweep(tip, socket, 172, s => station(s).bore, 48);
  for (let i = 0; i < tube.index!.count; i += 3) {
    const ix = tube.index!;
    const a = ix.getX(i);
    ix.setX(i, ix.getX(i + 1)); ix.setX(i + 1, a);
  }
  tube.computeVertexNormals();
  b.add(m.shade, tube);
  const receiver = station(socket + 1).center;
  b.add(m.silver, turn(receiver, up, [
    [-3, 16.3], [1.5, 16.3], [2, 15.5], [2.2, 6.9], [2.3, 6.15], [1.4, 5.15],
  ], 80));
  b.add(m.ebony, hoop(receiver.clone().addScaledVector(up, 2.2), up, 5.75, 0.45));
  // The flange on the wing joint fills the narrowing gap alongside
  // the long joint. Its round edge accommodates the thumb mechanisms.
  const points = [wing - 45, wing - 146, wing - 245, wing - 376, socket + 58];
  b.add(m.wood, rod(6.2, ...points.map(s => station(s).center.add(V(-14.2, 0, 0)))));
  for (const s of [wing - 107, socket + 108]) {
    const a = station(s).center;
    const c = station(u1 + a.y).center;
    b.add(m.antique, rod(2.5, c, a));
  }
}

function plate(group: T.Group, m: Finishes) {
  // A curved maker's tablet fitted to the bell, with a baked inscription.
  const paper = document.createElement("canvas");
  paper.width = 768; paper.height = 192;
  const ink = paper.getContext("2d")!;
  ink.fillStyle = "#bd9450";
  ink.fillRect(0, 0, 768, 192);
  ink.strokeStyle = "#714213"; ink.lineWidth = 5;
  ink.strokeRect(9, 9, 750, 174);
  ink.fillStyle = "#2a1609"; ink.textAlign = "center";
  ink.font = "bold 100px Georgia,serif";
  ink.fillText("FrankenSim", 384, 108);
  ink.font = "bold 32px Georgia,serif"; ink.fillText("•    K. 292    •", 384, 156);
  const map = new T.CanvasTexture(paper);
  map.colorSpace = T.SRGBColorSpace; map.anisotropy = 12;
  const face = finishPlate(map);
  const start = length - 143;
  const g = new T.PlaneGeometry(58, 14.5, 48, 8);
  const pos = g.getAttribute("position");
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i);
    const { center, r } = station(start + x);
    const v = center.addScaledVector(axis(-y / r), r + 0.42);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  show(group, g, face);
  for (const s of [start - 27, start + 27]) {
    const p = station(s);
    show(group, bead(p.center.add(V(0, 0, p.r + 0.5)), 0.82), m.antique);
  }
}
function finishPlate(map: T.Texture) {
  return new T.MeshStandardMaterial({ map, roughness: 0.37, metalness: 0.64 });
}

export const digitPorts = [3, 4, 5, 7, 8, 11, 19, 17, 0, 9] as const;
// Touchpieces for the two little fingers, thumbs, and right ring
// finger. Every other skin contact is on an unkeyed drilling.
const touches = new Map<number, T.Vector3>([
  [19, V(26, 490, 24)], [17, V(26, 163, 18)], [0, V(37, 564, -24)],
  [9, V(23, 239, -22)], [11, V(22, 192, 23)],
]);
export function touch(i: number) {
  const p = ports[i]!;
  return (touches.get(i) ?? p.at.clone().addScaledVector(p.n, 0.8)).clone();
}
function pivots(b: Bench, parent: T.Group, m: Finishes) {
  const moving: { group: T.Group; i: number; angle: number }[] = [];
  function screw(p: T.Vector3, r: number) {
    b.add(m.silver, bead(p, r, r * 0.92, r));
    b.add(m.antique, rod(0.19, p.clone().add(V(-r * 0.55, r * 0.79, 0)),
      p.clone().add(V(r * 0.55, r * 0.79, 0))));
  }
  for (const [i, p] of ports.entries()) {
    const { n, side, at, radius, pad, lift } = p;
    const relief = pad ? (i === 0 ? 2.25 : 1.38) : 0.64;
    // Rolled metal chimney or bevelled bare wood. The wall continues
    // inward to the opening on the bore shell.
    const lip = radius + (pad ? 0.96 : 0.85);
    b.add(i === 0 ? m.brass : pad ? m.silver : m.ebony, turn(at, n, [
      [-1.6, lip + 0.5], [relief - 0.47, lip], [relief - 0.1, lip - 0.11],
      [relief, lip - 0.27], [relief, radius + 0.1], [relief - 0.35, radius], [-1.5, radius],
    ]));
    if (!pad) continue;
    const center = at.clone().addScaledVector(n, relief);
    const span = pad + 5.6;
    const hand = [0, 1, 3, 6, 10, 11, 14, 16, 19, 22].includes(i) ? -1 : 1;
    const pivot = center.clone().addScaledVector(side, -hand * span).addScaledVector(n, 2.95);
    const offset = (tilt: number) => pivot.clone().addScaledVector(up, tilt);
    const c = new Bench();
    const metal = new T.Group();
    parent.add(metal);
    metal.position.copy(pivot);
    const point = (d: number) => center.clone().sub(pivot).addScaledVector(n, d);
    c.add(m.pad, turn(point(0), n, [[0, 0], [0, pad - 0.7], [0.54, pad - 0.23], [1.64, pad - 0.1], [1.65, 0]], 36));
    c.add(m.silver, turn(point(0), n, [
      [1.18, pad - 0.38], [1.38, pad + 0.12], [2.75, pad + 0.18],
      [3.2, pad - 0.16], [3.76, pad * 0.58], [3.92, 0],
    ]));
    c.add(m.brass, hoop(point(2.1), n, pad + 0.21, 0.15));
    c.add(m.silver, rod(1.27, V(), point(4.8).addScaledVector(side, -hand * pad * 0.74), point(3.6)));
    c.add(m.silver, turn(point(3.34), n, [[0, 1.54], [1.1, 1.8], [1.45, 0.94], [1.56, 0]], 18));
    const target = touches.get(i);
    const arm = Math.max(pad + 5, abs(target ? target.y - pivot.y : 0));
    const upper = target && target.y > pivot.y ? arm + 4 : pad + 5;
    const lower = target && target.y < pivot.y ? arm + 4 : pad + 5;
    const rail = 1.32;
    // On the whisper key the rod reaches the socket down the wing.
    // A fixed strut and a pivot pin at each end pick up the spring load.
    b.add(m.antique, rod(rail * 0.89, offset(-lower - 1), offset(upper + 1)));
    c.add(m.silver, rod(rail, V(0, -lower + 2.3, 0), V(0, upper - 2.3, 0)));
    for (const z of [-lower, upper]) {
      const end = offset(z);
      const outer = end.clone().addScaledVector(n, -11).addScaledVector(side, hand * span * 0.62);
      b.add(m.silver, rod(1.43, outer, end));
      b.add(m.antique, bead(outer, 2.15, 2.3, 2.15));
      screw(end, 2.36);
      b.add(m.brass, hoop(offset(z - Math.sign(z) * 2.9), up, 1.45, 0.24));
    }
    if (target) {
      const t = target.clone().sub(pivot);
      const join = V(0, t.y, 0);
      const push = V(0, 0, i === 0 || i === 9 ? -1 : 1);
      const branch = join.clone().lerp(t, 0.55).addScaledVector(push, 3.6);
      c.add(m.silver, rod(1.7, join, branch, t));
      c.add(m.silver, bead(t, 6.2, 9, 2.65));
      c.add(m.ferrule, bead(t.clone().addScaledVector(push, 2.36), 4.8, 7.06, 0.96));
    }
    c.flush(metal);
    // Pivot parallel to the shaft. The valve moves outward a measured
    // lift in the normal direction, with a small lateral arc.
    moving.push({ group: metal, i, angle: -hand * Math.asin(clamp(lift / span)) });
  }
  return (row?: Row) => {
    for (const p of moving) p.group.rotation.y = p.angle * clamp(row?.[66 + p.i] ?? 0);
  };
}

// Long nickel shafts and return springs along the wing, boot and long
// joint. Bridge tabs locate them on the same cup spindles as the levers.
function shafts(b: Bench, m: Finishes) {
  const shafts: [number, number, number][] = [
    [440, 817, 54], [483, 796, 69], [469, 713, 108], [575, 874, 127], [674, 878, 37],
    [960, 1180, 71], [978, 1120, 57], [964, 1200, 140], [975, 1225, 149],
    [1380, 1607, 305], [1386, 1581, 245], [1470, 1624, 237],
    [1660, 2150, 319], [1720, 2216, 306], [1717, 2010, 226], [1758, 2307, 242],
  ];
  for (const [start, end, angle] of shafts) {
    const n = axis(angle * PI / 180);
    const a = station(start), d = station(end);
    const base = a.center.clone().addScaledVector(n, a.r + 5.3);
    const last = d.center.clone().addScaledVector(n, d.r + 5.3);
    const axisY = last.clone().sub(base).normalize();
    b.add(m.silver, rod(1.09, base, last));
    const count = Math.ceil((end - start) / 130);
    for (let i = 0; i <= count; i++) {
      const p = base.clone().lerp(last, i / count);
      b.add(m.silver, turn(p, n, [
        [-6.8, 3.52], [-5, 3.3], [-4.47, 2.44], [-3.6, 1.59], [-1.55, 1.33], [-0.6, 1.85],
      ], 20));
      b.add(m.silver, bead(p, 2.13));
      if (i === count) continue;
      const L = base.distanceTo(last) / count;
      b.add(m.silver, turn(p, axisY, [
        [2.17, 1.24], [2.35, 1.67], [3.15, 1.67], [3.33, 1.47], [L * 0.58, 1.47],
        [L * 0.58 + 0.3, 1.66], [L * 0.58 + 1, 1.66], [L * 0.58 + 1.2, 1.11],
      ], 16));
      b.add(m.antique, rod(0.37, p, p.clone().addScaledVector(axisY, L * 0.64).addScaledVector(n, -2.7)));
    }
  }
  // Adjustable hand rest and the seat-strap eye at the boot cap.
  const start = V(-33.5, 220, 1), end = V(-56.8, 207, 2);
  b.add(m.silver, rod(3.46, start, V(-45, 216, 1.3), end));
  b.add(m.silver, turn(start, V(-1), [[-1, 6.35], [4.6, 6.35], [5.7, 4.33]], 32));
  b.add(m.ebony, bead(V(), 6.84, 26.6, 10.48).rotateZ(0.09).translate(end.x, end.y, end.z));
  b.add(m.silver, hoop(V(0, -47, 0), V(0, 0, 1), 9.6, 2));
  b.add(m.silver, bead(V(0, -39.3, 0), 4, 6, 4));
}

export class Bassoon {
  readonly group = new T.Group();
  private keyPose: (row?: Row) => void;
  constructor(m: Finishes) {
    const b = new Bench();
    casework(this.group, b, m);
    plate(this.group, m);
    shafts(b, m);
    this.keyPose = pivots(b, this.group, m);
    b.flush(this.group);
  }
  update(row?: Row) { this.keyPose(row); }
}
