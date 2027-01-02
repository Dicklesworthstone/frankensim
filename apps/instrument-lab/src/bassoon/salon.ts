import * as T from "three";
import { Bench, V, PI, finish, hoop, rod, turn, up } from "./craft";

// Staggered boards with a recessed joint below each seam. Same stage
// under the player's feet when inspecting posture and when listening.
export function platform(group: T.Group) {
  const b = new Bench();
  const rose = finish(0x381d19, 0.49), walnut = finish(0x23151a, 0.59);
  const brass = finish(0xd3a967, 0.28, 0.69);
  const box = (m: T.Material, x: number, y: number, z: number, w: number, h: number, d: number) =>
    b.add(m, new T.BoxGeometry(w, h, d).translate(x, y, z));
  box(walnut, -150, -539, -920, 12300, 132, 5220);
  const oak = [0x492821, 0x301915, 0x48231b, 0x361e19, 0x39231c].map(c => finish(c, 0.72));
  for (let j = 0; j < 32; j++) {
    let left = -6300;
    for (let k = 0; left < 5999; k++) {
      const right = Math.min(6000, left + (k ? 2660 : 840 + j * 979 % 1850));
      box(oak[(13 * j + 17 * k + k * j) % 5]!, (left + right) / 2, -466, -3450 + 160 * j, right - left - 1, 12, 159);
      left = right;
    }
  }
  box(rose, -150, -466, 1640, 12300, 12, 100);
  for (const z of [1596, 1669]) box(brass, -150, -459, z, 12300, 2, 10);
  for (const r of [1380, 1415]) {
    b.add(brass, new T.RingGeometry(r, r + 9, 150).rotateX(-PI / 2).translate(0, -459, 0));
  }
  b.flush(group);
}

// Cutaway of the room_audition enclosure, millimetres. The acoustic
// boundary is a rectangle. Seats and joinery illustrate the scale.
export function furnish(group: T.Group) {
  const b = new Bench();
  const rose = finish(0x381d19, 0.49), walnut = finish(0x23151a, 0.59);
  const shadow = finish(0x0c0c13, 0.88), brass = finish(0xd3a967, 0.28, 0.69);
  const panel = finish(0x58332b, 0.42), blue = finish(0x16202a, 0.78);
  const damask = finish(0x571925, 0.89), welt = finish(0x7c2634, 0.68);
  const silk = new T.MeshBasicMaterial({ color: 0xffe3ab });
  const box = (m: T.Material, x: number, y: number, z: number, w: number, h: number, d: number) =>
    b.add(m, new T.BoxGeometry(w, h, d).translate(x, y, z));
  box(shadow, -150, -539, 10530, 12300, 132, 17680);
  // First tier, two aisles and the upper gallery. The balcony rail
  // lies below the sight line of the third stereo pair.
  const cushion = (x: number, y: number, z: number, rx: number, ry: number, rz: number, angle: number) => {
    const g = new T.SphereGeometry(1, 14, 8), p = g.getAttribute("position");
    const curve = (q: number) => Math.sign(q) * Math.abs(q) ** 0.39;
    for (let j = 0; j < p.count; j++) {
      const u = curve(p.getX(j)), v = curve(p.getY(j)), w = curve(p.getZ(j));
      p.setXYZ(j, rx * u, ry * (v - 0.09 * u * u), rz * w - (angle ? 47 * u * u : 0));
    }
    g.computeVertexNormals();
    return g.rotateX(angle).translate(x, y, z);
  };
  box(blue, -150, -466, 10530, 12300, 12, 17680);
  for (const s of [-1, 1]) box(rose, -150 + s * 4200, 644, 12950, 300, 2208, 11400);
  box(shadow, -150, 1870, 13205, 12300, 244, 12330);
  box(walnut, -150, 2282, 7060, 12300, 740, 220);
  for (let j = -7; j <= 7; j++) {
    const x = -150 + j * 812;
    box(panel, x, 2231, 6938, 783, 678, 34);
    box(blue, x, 2231, 6916, 709, 542, 22);
    b.add(brass, hoop(V(x, 2231, 6895), V(0, 0, 1), 180, 12));
    b.add(brass, new T.BoxGeometry(140, 140, 22).rotateZ(PI / 4).translate(x, 2231, 6891));
  }
  for (const y of [1790, 1888, 2590, 2650]) box(brass, -150, y, 6930, 12300, 28, 134);
  for (let j = 0; j < 18; j++) {
    const loft = j >= 5;
    const level = loft ? 1992 + (j - 5) * 150 : -460;
    const z = loft ? 8010 + (j - 5) * 906 : 2160 + j * 972;
    if (loft) box(blue, -150, level - 80, z, 12300, 160, 906);
    for (const sign of [-1, 1]) {
      for (const x of [315, 5100]) box(brass, -150 + sign * x, level + 1, z, 14, 2, loft ? 905 : 971);
      for (let i = 1; i <= 7; i++) {
        const x = -150 + 650 * sign * i;
        box(shadow, x, level + 196, z + 70, 90, 392, 125);
        box(walnut, x, level + 41, z, 365, 82, 339);
        b.add(damask, cushion(x, level + 421, z - 24, 270, 78, 218, 0));
        b.add(welt, cushion(x, level + 717, z + 208, 269, 324, 67, 0.13));
        b.add(rose, cushion(x, level + 682, z + 246, 277, 311, 64, 0.13));
        for (const side of [-1, 1]) {
          box(walnut, x + side * 286, level + 465, z + 102, 50, 443, 154);
          box(panel, x + side * 286, level + 696, z + 35, 72, 40, 338);
          box(brass, x + side * 286, level + 678, z - 137, 66, 35, 25);
        }
      }
    }
  }
  // Oak pilasters, fluted bays and double shaded wall lamps.
  function bays(count: number, width: number, start: T.Vector3, yaw: number) {
    const add = (m: T.Material, g: T.BufferGeometry) =>
      b.add(m, g.rotateY(yaw).translate(start.x, start.y, start.z));
    const board = (m: T.Material, x: number, y: number, z: number, w: number, h: number, d: number) =>
      add(m, new T.BoxGeometry(w, h, d).translate(x, y, z));
    board(walnut, width / 2, 4640, -48, width, 10200, 96);
    const bay = width / count;
    for (let j = 0; j < count; j++) {
      const x = (j + 0.5) * bay, level = yaw && x > 10600 ? 2380 : 0;
      board(panel, x, 4170, 14, bay - 170, 9000, 28);
      board(rose, x, 4240, 47, bay - 342, 8806, 46);
      for (const s of [-1, 1]) board(brass, x + s * (bay / 2 - 192), 4240, 82, 14, 8700, 25);
      board(blue, x, level + 2376, 83, bay - 532, 3078, 26);
      for (let i = -3; i <= 3; i++) {
        const h = 2580 - 290 * Math.abs(i);
        board(walnut, x + i * 130, level + 995 + h / 2, 131, 75, h, 76);
        board(brass, x + i * 130, level + 995 + h, 136, 76, 35, 82);
      }
      for (const s of [-1, 1]) {
        const a = x + s * 155, y = level + 2070;
        add(brass, rod(31, V(x, y - 532, 129), V(x, y - 532, 286), V(a, y - 435, 310), V(a, y - 155, 310)));
        add(brass, turn(V(a, y, 310), up, [[-211, 29], [-181, 53], [-150, 94], [-129, 96]], 18));
        add(silk, new T.CylinderGeometry(133, 84, 391, 18).translate(a, y + 61, 310));
        add(brass, new T.CylinderGeometry(138, 138, 20, 18).translate(a, y + 255, 310));
      }
    }
    for (const y of [-342, 518, 623, 6910, 8350]) {
      board(walnut, width / 2, y, 102, width, 86, 205);
      board(brass, width / 2, y + 26, 213, width, 22, 18);
    }
  }
  bays(7, 12300, V(-6300, 0, -3530), 0);
  bays(13, 22900, V(6000, 0, -3530), -PI / 2);
  b.flush(group);
}
