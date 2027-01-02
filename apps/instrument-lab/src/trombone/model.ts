// Geometry in mm. The origin is the rim against the player's lips. +X
// runs out along the slide, +Y up, +Z to the player's right. Both bends
// are tangent to their straight legs. The tuning bow runs in XZ.
import * as T from "three";
import { Bench, turning, v, X, Y, Z, type Profile, type V } from "./turning.ts";
import { engraving, medal } from "./engraving.ts";
import { clamp, mix } from "./positions.ts";
import type { Horn, Metal } from "./take.ts";

const { PI, sin, cos } = Math;
const mm = (m: number) => m * 1000;

// Pads meet opposite sides of the moving brace. Ordered thumb, index,
// middle. Both the hand and the force diagram use these contact sites.
export const contactY = [-32, -21, -42] as const;
// Sleeve on the stay that carries the player's left thumb [mm].
export const thumbRest = { width: 46, radius: 4.12 };

export function design(horn: Horn) {
  const g = horn.geometry, w = horn.wrap;
  const turn = mm(g.turn), end = mm(g.railEnd), rim = mm(g.rim);
  const bend = mm(w.bowRadius), back = mm(w.tuningRadius);
  const grip = mm(w.grip), fixed = mm(w.fixedBrace);
  const y = -2 * bend, z = -2 * back;
  const axis = v(rim, y, z), badge = v(turn + 17, y, -back);
  const stations = horn.stations.map(([s, r]) => [mm(s), mm(r)] as [number, number]);
  const length = mm(g.length), stem = mm(g.stem);
  const radius = (s: number) => {
    let i = 0;
    while (i + 2 < stations.length && stations[i + 1]![0] <= s) i++;
    const [a, ra] = stations[i]!, [b, rb] = stations[i + 1]!;
    return mix(ra, rb, clamp((s - a) / (b - a)));
  };
  return { turn, end, rim, bend, back, grip, fixed, y, z, axis, badge, length, stem, stations, radius };
}
export type Design = ReturnType<typeof design>;

// Half a torus with a linearly changing minor radius. Re-use a
// spindle's topology and rotate the radial frame through the hairpin.
function bow(r: number, a: number, b = a) {
  const rows = 100, sides = 48;
  const g = turning(Array.from({ length: rows + 1 }, (_, i) => [i, a] as [number, number]), sides);
  const p = g.getAttribute("position"), n = g.getAttribute("normal");
  const taper = (b - a) / PI;
  for (let i = 0; i <= rows; i++) {
    const u = i / rows, t = u * PI;
    for (let j = 0; j <= sides; j++) {
      const k = i * (sides + 1) + j, q = 2 * PI * j / sides;
      const h = mix(a, b, u), f = r + h * cos(q);
      const dx = -taper / f;
      p.setXYZ(k, f * sin(t), f * cos(t), h * sin(q));
      const norm = v(cos(q) * sin(t) + dx * cos(t), cos(q) * cos(t) - dx * sin(t), sin(q)).normalize();
      n.setXYZ(k, norm.x, norm.y, norm.z);
    }
  }
  return g;
}

// Bevels and the solder ferrules have real silhouettes. No coaxial
// cylinders sharing the same depth, even when the slide is home.
function fitting(b: Bench, m: T.Material, at: V, axis: V, width: number, r: number) {
  const p = width / 2, f = Math.min(r * .13, p * .3);
  b.turn(m, at, axis, [[-p, .68 * r], [-p, r - f], [-p + f * .2, r - f * .23], [-p + f, r],
    [p - f, r], [p - f * .2, r - f * .23], [p, r - f], [p, .68 * r]], 48);
  for (const x of [-1, 1]) b.ring(m, at.clone().addScaledVector(axis, x * (p - f * 1.48)), axis, r, f * .26, 48);
}

export function cupProfile(h: Design): Profile {
  // From the bottom of the shank up to the lip along the inside,
  // over its rounded rim and back down the outside.
  return [
    ...h.stations.filter(([x, r]) => x < 79 && r < 6 || x < 37).reverse(),
    [-.07, 13.34], [-.09, 14.2], [.05, 15.65], [.42, 16.85], [1.18, 17.62],
    [2.3, 18.04], [4.3, 18.04], [5, 17.83], [6, 17.1], [9, 16.55], [15, 16.44],
    [16.5, 16], [19, 15.55], [22.5, 14.61], [25.8, 12.93], [29, 10.62],
    [31, 9.76], [33, 9.55], [34, 9.14], [35, 8.18], [38, 7.41], [43, 7.14],
    [48, 7.04], [77.6, 5.95], [78, 5.72], [78.126, 5.23],
  ];
}

const standard = (color: number, roughness: number, metalness: number) =>
  new T.MeshStandardMaterial({ color, roughness, metalness });

function finish() {
  const brass = standard(0xffcd73, .188, .93), copper = standard(0xf5b175, .207, .92);
  const trim = standard(0xebe7dc, .206, .95), hard = standard(0xd1d6da, .146, .97);
  const recess = standard(0x3c2825, .35, .73), enamel = standard(0x291b17, .41, .16);
  const inlay = standard(0xffe9c9, .33, .49);
  inlay.map = medal();
  return { brass, copper, trim, hard, recess, enamel, inlay };
}
type Finish = ReturnType<typeof finish>;

function mouthpiece(b: Bench, h: Design, m: Finish) {
  b.turn(m.trim, v(), X, cupProfile(h), 96);
  for (const [x, r, w] of [[5.9, 17.1, .35], [14, 16.4, .33], [15.6, 16.19, .35],
    [33.7, 9.32, .42], [38.8, 7.32, .17]] as const) b.ring(m.trim, v(x), X, r, w, 80);
  b.ring(m.recess, v(14.75), X, 16.395, .11, 80);
  b.turn(m.trim, v(), X, [[51, 6.91], [51, 8.48], [51.9, 8.92], [53.1, 8.94],
    [54, 8.4], [56, 8.26], [94, 8.12], [100, 8.65], [112, 8], [126, 7.4]], 64);
  for (const x of [56.6, 58]) b.ring(m.trim, v(x), X, 8.19, .28);
}

function brace(b: Bench, m: Finish, a: V, axis: V, span: number, r: number) {
  b.pin(m.trim, a, axis, span, r, 40);
  for (const [start, sign] of [[a, 1], [a.clone().addScaledVector(axis, span), -1]] as const) {
    const d = axis.clone().multiplyScalar(sign);
    b.turn(m.trim, start, d, [[0, r * 1.51], [4, r * 1.51], [6.2, r * 1.26], [10, r * 1.14],
      [12, r * 1.12], [13, r * .98]], 40);
    for (const x of [9.6, 11.8]) b.ring(m.trim, start.clone().addScaledVector(d, x), d, r * 1.13, .4, 40);
  }
}

function lock(b: Bench, m: Finish, h: Design, w: Horn["wrap"]) {
  const { grip, fixed, y, end } = h;
  for (const height of [0, y]) {
    const r = mm(w.outerRadius - w.outerGauge) - .08;
    // Leave the stocking inside its bearing at maximum extension.
    const stop = end - 10, neck = stop - mm(w.stocking);
    b.turn(m.hard, v(0, height), X, [[fixed, 7.18], [neck - 6, 7.18], [neck, r], [stop, r]]);
    fitting(b, m.trim, v(fixed, height), X, 28, 9.24);
    fitting(b, m.trim, v(fixed + 20, height), X, 11, 8.32);
  }
  brace(b, m, v(fixed, y + 6), Y, -y - 12, 4.1);
  // Rotary slide lock swings clear of the upper slide.
  fitting(b, m.trim, v(grip - 34, 0), X, 9, 9.26);
  b.bend(m.trim, [v(grip - 34, 8), v(grip - 34, 11), v(grip - 25, 14), v(grip - 23, 12)], 1.5);
  b.bead(m.trim, v(grip - 23, 12), 1.7);
}

function counterweight(b: Bench, m: Finish, h: Design) {
  const { badge, z } = h;
  brace(b, m, v(badge.x, badge.y, z + 8), Z, -z - 16, 3.2);
  b.turn(m.trim, badge, Y, [[-8.6, 0], [-8.6, 26], [-8.21, 28], [-6, 29.5], [-5, 29.5],
    [-4.2, 26], [-3, 25], [3, 25], [4.2, 26], [5, 29.5], [6, 29.5], [8.21, 28], [8.6, 26], [8.6, 0]], 88);
  b.ring(m.brass, badge, Y, 25.15, 1.25, 88);
  for (const sign of [-1, 1]) {
    b.ring(m.trim, badge.clone().addScaledVector(Y, sign * 8.53), Y, 25.76, .76, 96);
    b.add(m.inlay, new T.CircleGeometry(25.3, 96).rotateX(-sign * PI / 2)
      .translate(badge.x, badge.y + sign * 8.74, badge.z));
  }
}

function rear(b: Bench, m: Finish, h: Design, w: Horn["wrap"]) {
  const { turn, rim, back, y, z } = h;
  const neck = mm(w.joint);
  b.turn(m.brass, v(0, y), X, [[turn, 7.75], [neck, 7.75]]);
  b.add(m.brass, bow(back, 7.75, 10.38).rotateX(PI / 2).rotateZ(PI).translate(turn, y, -back));
  b.turn(m.trim, v(0, y), X, [[neck - 49, 7.58], [neck - 42, 8.68], [neck - 34, 9.84],
    [neck - 31, 10.27], [neck - 25, 10.27], [neck - 22, 9.15], [neck - 10, 9.17]]);
  fitting(b, m.trim, v(neck - 22, y), X, 14, 10.88);
  for (const side of [0, z]) {
    const r = side === 0 ? 8.95 : 11.72;
    fitting(b, m.trim, v(turn + 30, y, side), X, 64, r);
    fitting(b, m.trim, v(turn + 70, y, side), X, 17, r + .3);
  }
  for (const [i, distance] of w.bracesFromRim.entries()) {
    const x = rim - mm(distance);
    fitting(b, m.trim, v(x, y), X, i ? 24 : 29, i ? 9.43 : 9.28);
    const radius = h.radius(h.length - mm(distance)) + 1.21;
    fitting(b, m.trim, v(x, y, z), X, 20, radius);
    brace(b, m, v(x, y, z + radius - 2), Z, -z - radius - 5.25, mm(w.braceRod));
    fitting(b, m.trim, v(x, y, z / 2), Z, i ? 28 : thumbRest.width, thumbRest.radius);
  }
  counterweight(b, m, h);
}

// Water key with nipple, cork, hinge pin and spring on the outside of the
// lower crook. The lever stays shut throughout this performance.
function waterKey(b: Bench, m: Finish, h: Design) {
  const a = v(h.end + 16, h.y + 3.08);
  const d = v(.37, -.929), pad = a.clone().addScaledVector(d, 14);
  b.pin(m.brass, a, d, 12, 3.22);
  b.pin(m.enamel, a.clone().addScaledVector(d, 12), d, 2, 4.1);
  b.pin(m.trim, pad, d, 2.8, 4.77);
  const base = v(h.end - 4, h.y - 13.27);
  for (const s of [-1, 1]) {
    b.pin(m.trim, v(base.x, h.y - 5.7, s * 4.12), v(0, -1), 8.1, 1.7);
    b.bead(m.trim, v(base.x, base.y, s * 4.12), 1.78, 1.91, 2.26);
  }
  b.pin(m.hard, base.clone().addScaledVector(Z, -6.58), Z, 13.16, 1.05);
  b.bend(m.trim, [pad.clone().addScaledVector(d, 1.8), v(h.end + 10, h.y - 14), base,
    v(h.end - 20, h.y - 17), v(h.end - 38, h.y - 17.2)], 1.4);
  b.bead(m.trim, v(h.end - 39, h.y - 16.95), 7.4, 1.42, 4.55);
  const coil = Array.from({ length: 49 }, (_, i) => {
    const u = 2 * PI * i / 16;
    return v(base.x + 2.06 * cos(u), base.y + 2.06 * sin(u), (i - 24) * .094);
  });
  b.bend(m.recess, coil, .35, 10);
  b.bend(m.recess, [coil[0]!, v(base.x + 4, h.y - 9.22, -2), v(base.x + 9, h.y - 8.09, -2)], .35, 10);
}

function carriage(b: Bench, m: Finish, h: Design, w: Horn["wrap"]) {
  const { grip, end, bend, y } = h;
  const r = mm(w.outerRadius);
  for (const height of [0, y]) {
    b.turn(m.brass, v(0, height), X, [[grip, r], [end, r]]);
    fitting(b, m.trim, v(grip + 10, height), X, 47, r + 1.2);
    fitting(b, m.trim, v(grip + 34, height), X, 5, r + .72);
    fitting(b, m.trim, v(end - 7, height), X, 23, r + .65);
  }
  brace(b, m, v(grip, y + 6), Y, -y - 12, mm(w.braceRadius));
  b.add(m.brass, bow(bend, r).translate(end, -bend, 0));
  // A second layer of metal protects the vulnerable end of the slide.
  const guard = Array.from({ length: 41 }, (_, i) => {
    const a = PI * (.2 + i * .015);
    return v(end + (bend + r - 2) * sin(a), -bend + (bend + r - 2) * cos(a));
  });
  b.bend(m.trim, guard, 2.64, 28);
  b.pin(m.trim, v(end + bend + r - .5, -bend), X, 5, 5.2);
  b.pin(m.enamel, v(end + bend + r + 4.5, -bend), X, 5, 4.7);
  waterKey(b, m, h);
}

function bell(h: Design, w: Horn["wrap"], m: Finish, fixed: T.Group) {
  const p: Profile = [[h.turn, h.radius(h.length - h.stem)]];
  const gauge = mm(w.bellGauge);
  for (const [s, r] of h.stations) {
    if (s >= h.length - h.stem + .05) p.push([h.rim + s - h.length, r]);
  }
  // Both faces are distinct and meet under the rolled wire.
  const outer = standard(0xffbf87, .197, .94), inner = standard(0xffbf7c, .203, .9);
  outer.map = engraving(h.stem);
  const inside = turning([...p].reverse(), 168);
  const outside = turning(p.map(([x, r]) => [x, r + gauge]), 168);
  // Very little light reaches the narrow end inside the bell.
  const pos = inside.getAttribute("position"), shade = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const r = Math.hypot(pos.getY(i), pos.getZ(i));
    const f = clamp((r - 12) / 36, 0, 1);
    shade.fill(.009 + .98 * f * f * (3 - 2 * f), i * 3, i * 3 + 3);
  }
  inner.vertexColors = true;
  inside.setAttribute("color", new T.BufferAttribute(shade, 3));
  for (const [g, material] of [[inside, inner], [outside, outer]] as const) {
    const mesh = new T.Mesh(g, material);
    mesh.position.set(0, h.y, h.z);
    mesh.castShadow = mesh.receiveShadow = true;
    fixed.add(mesh);
  }
  const bead = new Bench(), rad = p.at(-1)![1];
  bead.ring(m.brass, h.axis, X, rad + gauge / 2, mm(w.rimWire), 180);
  bead.join(fixed);
  return { inner, outer };
}

export function instrument(horn: Horn) {
  const h = design(horn), w = horn.wrap, root = new T.Group(), moving = new T.Group();
  const parts = new Bench(), m = finish();
  mouthpiece(parts, h, m);
  lock(parts, m, h, w);
  rear(parts, m, h, w);
  parts.join(root);
  carriage(parts, m, h, w);
  parts.join(moving);
  root.add(moving);
  const { inner, outer } = bell(h, w, m, root);
  const colors = [m.brass, m.copper, m.trim, m.hard, inner, outer];
  const original = colors.map(c => c.color.clone());
  let metal: Metal = "brass";
  return {
    root, moving, h,
    pose(extension: number, next: Metal) {
      moving.position.x = mm(extension);
      if (metal === next) return;
      metal = next;
      colors.forEach((c, i) => {
        if (metal === "brass") c.color.copy(original[i]!);
        else c.color.set([0xffc84f, 0xffce62, 0xffdd7c, 0xffe692, 0xffc551, 0xffca5c][i]!);
      });
    },
  };
}
export type Instrument = ReturnType<typeof instrument>;
