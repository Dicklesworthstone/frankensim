import * as T from "three";
import { drilled } from "../oboeMechanism";
import { clamp, geometry, type Row } from "./data";
import { Bench, Finishes, V, PI, abs, cos, sin, axis, bead, enamel, frame, hoop, joints, length,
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
  // Translate the entire collar rigidly. Interpolation between the
  // centres would squash a circular cut and leave wood under the rim.
  const shifted = [[start, 0], ...active.flatMap(p => {
    const dy = p.at.y - station(p.x).center.y, span = p.radius + 1.3;
    return [[p.x - span, dy], [p.x + span, dy]];
  }), [end, 0]] as [number, number][];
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
  const brass = ink.createLinearGradient(0, 0, 0, 192);
  brass.addColorStop(0, "#cd9947");
  brass.addColorStop(0.27, "#ffdd90");
  brass.addColorStop(0.72, "#dfb366");
  brass.addColorStop(1, "#b97a36");
  ink.fillStyle = brass;
  ink.fillRect(0, 0, 768, 192);
  ink.strokeStyle = "#714213"; ink.lineWidth = 4;
  ink.strokeRect(9, 9, 750, 174);
  ink.lineWidth = 1.5;
  ink.strokeRect(16, 16, 736, 160);
  ink.fillStyle = "#321907"; ink.textAlign = "center";
  ink.font = "bold 100px Georgia,serif";
  ink.fillText("FrankenSim", 384, 108);
  ink.font = "bold 32px Georgia,serif"; ink.fillText("K. 292", 384, 156);
  for (const side of [-1, 1]) {
    ink.save();
    ink.translate(384, 145); ink.scale(side, 1);
    ink.beginPath();
    ink.moveTo(75, 0); ink.lineTo(105, -5); ink.lineTo(122, 0); ink.lineTo(105, 5);
    ink.fill();
    ink.fillRect(126, -1, 162, 2);
    ink.restore();
  }
  const map = enamel(ink);
  map.anisotropy = 12;
  const face = finishPlate(map);
  const start = length - 143;
  const g = new T.PlaneGeometry(58, 14.5, 48, 8);
  const pos = g.getAttribute("position");
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i);
    const { center, r } = station(start - x);
    const v = center.addScaledVector(axis(y / r), r + 0.42);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  show(group, g, face);
  for (const s of [start - 27, start + 27]) {
    const p = station(s);
    const pin = p.center.add(V(0, 0, p.r + 0.5));
    show(group, bead(pin, 0.8, 0.8, 0.42), m.antique);
    show(group, hoop(pin, axis(0), 0.94, 0.105), m.brass);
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
const sense = (i: number) => i === 0 || i === 9 ? -1 : 1;
const strokes = new Map<number, number>(digitPorts.map((k, digit) => [k, 5 * digit + 1]));
const travel = (i: number, row?: Row) => -sense(i) * 1000 * (row?.[strokes.get(i)!] ?? 0);
export function touch(i: typeof digitPorts[number], row: Row) {
  const p = ports[i]!;
  const key = touches.get(i);
  if (!key) return p.at.clone().addScaledVector(p.n, 0.8);
  return key.clone().add(V(0, 0, sense(i) * 3.32 + travel(i, row)));
}
function pivots(b: Bench, parent: T.Group, m: Finishes) {
  const moving: { group: T.Group; i: number; angle: number }[] = [];
  const buttons: { group: T.Group; i: number }[] = [];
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
      [relief, lip - 0.27], [relief, radius + 0.1], [relief - 0.35, radius],
      [0.08, radius], [-0.27, radius + 0.12], [-1.5, radius + 0.12],
    ]));
    if (!pad) continue;
    const center = at.clone().addScaledVector(n, relief);
    const span = pad + 5.6;
    const hand = [1, 6, 10, 11, 14, 16, 19, 22].includes(i) ? -1 : 1;
    const pivot = center.clone().addScaledVector(side, -hand * span).addScaledVector(n, i === 0 ? 6.7 : 2.95);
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
    const lower = target && i !== 0 && target.y < pivot.y ? arm + 4 : pad + 5;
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
      // The actuator and the rotating cup have different strokes.
      // Their sliding contact lets a little finger cross both bores
      // without swinging the long arm through the player's hand.
      const group = new T.Group(), driver = new Bench();
      const push = V(0, 0, sense(i));
      const y = target.y, join = i === 0 ? V(43, y, -16) : offset(y - pivot.y);
      if (i === 0) {
        const bend = V(43, 849, -16);
        b.add(m.silver, rod(1.33, offset(-lower), V(42, 878, -18), bend, join));
        for (const u of [bend, join]) {
          screw(u, 2.24);
          b.add(m.silver, rod(1.7, u, u.clone().add(V(-11, 0, 8))));
        }
      }
      const heel = join.clone().addScaledVector(push, 4);
      const path = i === 17 ? [V(-43, y, 8), V(-32, y, 22), V(0, y, 25)] :
        i === 19 ? [V(-36, y, 25), V(2, y, 27)] :
        i === 0 ? [V(41, y, -23)] :
        [heel.clone().lerp(target, 0.53).addScaledVector(push, 2)];
      b.add(m.antique, rod(1.05, join, join.clone().addScaledVector(push, 5.5)));
      b.add(m.brass, hoop(join, up, 1.6, 0.33));
      driver.add(m.silver, rod(1.6, heel, ...path, target));
      driver.add(m.silver, bead(heel, 2.23));
      driver.add(m.silver, bead(target, 6.2, 9, 2.65));
      driver.add(m.ferrule, bead(target.clone().addScaledVector(push, 2.36), 4.8, 7.06, 0.96));
      driver.flush(group);
      parent.add(group);
      buttons.push({ group, i });
    }
    if (i === 23 || i === 22 || i === 20) {
      // Bass-joint extensions. The top shaft breaks at the bell
      // ferrule. A pair of bridge feet meet across the joint.
      const x = i === 23 ? -12 : i === 22 ? -21.5 : -6;
      // The C extension must clear the D cup below at full lift.
      const z = i === 23 ? 27 : i === 22 ? 34.5 : 24;
      const root = i === 23 ? 588 : i === 22 ? 547 : 427;
      const run = (y: number) => V(x, y, z);
      const end = offset(-lower);
      if (i === 23) {
        b.add(m.silver, rod(1.55, end, V(-44, end.y - 6, 26), V(-21, end.y - 8, 30), run(end.y - 13)));
        const joint = station(bell).center.y;
        b.add(m.silver, rod(1.45, run(end.y - 13), run(joint + 6)));
        b.add(m.antique, rod(0.86, run(joint + 8), run(joint - 8)));
        for (const side of [1, -1]) {
          const p = run(joint + 6 * side), q = p.clone().add(V(-6, -3 * side, 0));
          b.add(m.silver, rod(1.62, p, q));
          b.add(m.silver, bead(q, 3.7, 2.69, 2.53));
        }
        b.add(m.silver, rod(1.45, run(joint - 6), run(root)));
      } else {
        b.add(m.silver, rod(1.46, end, end.clone().lerp(run(end.y - 18), 0.45).add(V(0, 0, 2.2)), run(end.y - 18)));
        b.add(m.silver, rod(1.46, run(end.y - 18), run(root)));
      }
      const anchors = Math.ceil((end.y - root) / 165);
      for (let j = 0; j < anchors; j++) {
        const p = run(mix(root, end.y - 26, j / anchors));
        const mount = station(u1 + p.y).center;
        const direction = p.clone().sub(mount).normalize();
        b.add(m.silver, rod(1.86, p, mount.clone().lerp(p, 0.57)));
        b.add(m.silver, turn(mount, direction, [
          [17, 4.7], [20, 4.6], [20.7, 3.3], [22.4, 2], [23.4, 1.78],
        ], 22));
        screw(p, 2.66);
        b.add(m.brass, hoop(p.clone().addScaledVector(up, 3.5), up, 1.6, 0.25));
      }
      // Wrap the extension to the thumb side of the long joint.
      const tail = V(-3, root - 31, -26);
      b.add(m.silver, rod(1.65, run(root), V(-4, root - 7, 24),
        V(4, root - 14, 9), V(4, root - 20, -12), tail));
      b.add(m.silver, bead(tail, 7.5, 14, 2.56));
      b.add(m.ebony, bead(tail.clone().add(V(0, 0, -2.1)), 5.35, 10.5, 0.8));
    }
    c.flush(metal);
    // Pivot parallel to the shaft. The valve moves outward a measured
    // lift in the normal direction, with a small lateral arc.
    moving.push({ group: metal, i, angle: -hand * Math.asin(clamp(lift / span)) });
  }
  return (row?: Row) => {
    for (const p of buttons) p.group.position.z = travel(p.i, row);
    for (const p of moving) p.group.rotation.y = p.angle * clamp(row?.[66 + p.i] ?? 0);
  };
}

// Long nickel shafts and return springs along the wing, boot and long
// joint. Bridge tabs locate them on the same cup spindles as the levers.
function shafts(b: Bench, m: Finishes) {
  const shafts: [number, number, number][] = [
    [440, 817, 54], [483, 796, 69], [469, 713, 108], [575, 874, 127], [674, 878, 37],
    [960, 1180, 71], [978, 1120, 57], [964, 1200, 137], [975, 1225, 147],
    // End the boot spindles below the palm and thumb saddle.
    [1380, 1487, 302], [1386, 1534, 243], [1470, 1517, 233],
    // The line past the E chimney terminates below the large D cup.
    [1660, 1879, 335], [1725, 2216, 306], [1717, 2010, 224], [1758, 2307, 237],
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
  // Short transverse axles for the two little-finger rollers. The
  // guards arch around the moving arm and leave the pads exposed.
  for (const [y, side] of [[472, 1], [143, -1]] as const) {
    const origin = V(7, y, 22.5);
    const axle = V(0.96, 0.28 * side, 0);
    const point = (s: number) => origin.clone().addScaledVector(axle, s);
    b.add(m.silver, rod(1.13, point(-10.5), point(10.5)));
    b.add(m.ebony, turn(origin, axle, [
      [-8, 1], [-8, 2.3], [-7.4, 2.85], [-5.7, 3.05], [5.7, 3.05], [7.4, 2.85], [8, 2.3], [8, 1],
    ], 32));
    for (const d of [-1, 1]) {
      const p = point(9.8 * d);
      screwHead(b, m, p);
      b.add(m.silver, rod(1.59, p, p.clone().add(V(-1, -5, 0)), V(-14, y - 8, 23)));
    }
    b.add(m.silver, rod(1.66, V(-14, y - 8, 23), V(-27, y - 8, 20), V(-35, y - 15, 6)));
  }
  // Adjustable hand rest and the seat-strap eye at the boot cap.
  // The saddle rests in the web between the thumb and index.
  const start = V(-33.5, 244, 1), end = V(-42, 248, 1.5);
  b.add(m.silver, rod(2.24, start, end));
  b.add(m.silver, turn(start, V(-1), [[-1, 5.35], [3.2, 5.35], [4.6, 3.33]], 32));
  b.add(m.ebony, bead(V(), 3.65, 18, 7.5).rotateZ(-0.26).translate(end.x, end.y, end.z));
  b.add(m.silver, hoop(V(0, -47, 0), V(0, 0, 1), 9.6, 2));
  b.add(m.silver, bead(V(0, -39.3, 0), 4, 6, 4));
}

function screwHead(b: Bench, m: Finishes, p: T.Vector3) {
  b.add(m.silver, bead(p, 2.29));
  b.add(m.antique, rod(0.2, p.clone().add(V(-0.86, 0.73, 2.08)), p.clone().add(V(0.86, -0.73, 2.08))));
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
