import * as T from "three";
import { geometry, clamp, type Row, type Room } from "./data";
import { Bench, V, axis, bead, finish, hoop, joints, length, mouth, rod, show, station, sweep } from "./craft";

const warm = new T.Color(0xff9b48), cold = new T.Color(0x53def5), night = new T.Color(0x233747);
function signed(c: T.Color, a: number, max: number) {
  return c.copy(night).lerp(a >= 0 ? warm : cold, clamp(Math.asinh(Math.abs(a) * 3 / max) / Math.asinh(3)));
}
const bendStart = joints[2]!, bendEnd = joints[3]!;

export class Air {
  group = new T.Group();
  private pipe: T.BufferGeometry;
  private colors: T.BufferAttribute;
  private holes: T.Mesh<T.SphereGeometry, T.MeshStandardMaterial>[] = [];
  private markers = new T.Group();
  private steps = 608;
  private edges = 24;
  constructor() {
    this.pipe = sweep(0, length, this.steps, s => station(s).bore, this.edges);
    this.colors = new T.BufferAttribute(new Float32Array(this.pipe.getAttribute("position").count * 3), 3);
    this.pipe.setAttribute("color", this.colors);
    show(this.group, this.pipe, new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.43 }));
    const wood = finish(0x8e4527, 0.55);
    const b = new Bench();
    const edge = finish(0xefbc88, 0.37, 0.48);
    // Two station lines give the outside wall, leaving the pressure
    // surface unobstructed from both sides of the section.
    for (const sign of [1, -1]) {
      for (const [s, t] of [[45, bendStart], [bendEnd, length]] as [number, number][]) {
        const v = Array.from({ length: 96 }, (_, i) => {
          const { center, r } = station(s + (t - s) * i / 95);
          return center.add(V(sign * r, 0, 0));
        });
        b.add(wood, rod(0.94, ...v));
      }
    }
    for (const x of joints) {
      const p = station(x);
      b.add(edge, hoop(p.center, V(0, 1, 0), p.r + 1.1, 0.77));
    }
    geometry.holes.forEach((h, i) => {
      const r = h[5] * 1000;
      const n = axis(h[4]), end = mouth(i).addScaledVector(n, 8);
      const channel = station(h[3] * 1e3).center;
      b.add(edge, rod(Math.max(0.6, r * 0.41), channel, end));
      const cap = new T.Mesh(new T.SphereGeometry(1, 18, 12), finish(0x498abf, 0.33));
      cap.position.copy(end);
      this.markers.add(cap);
      this.holes.push(cap);
    });
    this.group.add(this.markers);
    b.flush(this.group);
  }
  update(row: Row | undefined, mode: "pressure" | "flow") {
    const c = new T.Color();
    const pressure = mode === "pressure";
    const start = pressure ? 138 : 176;
    for (let i = 0; i <= this.steps; i++) {
      // The 38 samples represent cells 0,8,…,296 of the fine grid.
      const x = clamp((i * 304 / this.steps - 0.5) / 8, 0, 37);
      const j = Math.min(36, Math.floor(x));
      const value = row ? T.MathUtils.lerp(row[start + j]!, row[start + j + 1]!, x - j) : 0;
      signed(c, value, pressure ? 5200 : 0.00065);
      for (let k = 0; k <= this.edges; k++) this.colors.setXYZ(i * (this.edges + 1) + k, c.r, c.g, c.b);
    }
    this.colors.needsUpdate = true;
    this.holes.forEach((mesh, i) => {
      const value = row?.[(pressure ? 90 : 114) + i] ?? 0;
      const lift = row?.[66 + i] ?? 0;
      signed(mesh.material.color, value, pressure ? 3200 : 0.0005);
      mesh.scale.setScalar(1.6 + 1e3 * geometry.holes[i]![5] * (0.3 + 0.94 * lift));
    });
  }
}

// Transform the shoebox coordinates from room_audition --folded back
// into the same Z-front, Y-up model space as the instrument. One metre
// is 1000 drawing units. Markers are enlarged for inspection.
const listener = {
  near: V(100, 700, 440), seat: V(500, 920, 2010), loft: V(-1460, 3440, 7950),
};
export class Hall {
  group = new T.Group();
  private pointers = new Map<Room, T.Group>();
  constructor() {
    const floor = finish(0x734731), wall = finish(0x44343a), rail = finish(0xe8b579, 0.34, 0.62);
    const b = new Bench();
    b.add(floor, new T.BoxGeometry(12300, 80, 22900).translate(-150, -500, 7920));
    b.add(wall, new T.BoxGeometry(12300, 10200, 80).translate(-150, 4640, -3570));
    b.add(wall, new T.BoxGeometry(80, 10200, 22900).translate(-6340, 4640, 7920));
    const seats = finish(0x6c2533, 0.75);
    for (let y = 0; y < 18; y++) {
      for (let x = -7; x < 8; x++) {
        if (x === 0) continue;
        const seat = V(x * 656 - 150, -110, 2750 + y * 909);
        b.add(seats, new T.BoxGeometry(500, 580, 108).translate(seat.x, seat.y + 230, seat.z + 173));
        b.add(seats, new T.BoxGeometry(500, 132, 420).translate(seat.x, seat.y, seat.z));
      }
    }
    for (const [key, p] of Object.entries(listener)) {
      const group = new T.Group();
      group.position.copy(p);
      this.pointers.set(key as Room, group);
      this.group.add(group);
      for (const sign of [-1, 1]) {
        b.add(rail, bead(p.clone().add(V(85 * sign, 0, 0)), 46, 57, 60));
      }
      b.add(rail, rod(14, p.clone().add(V(-85, 0, 0)), p.clone().add(V(85, 0, 0))));
      const lamp = new T.MeshBasicMaterial({ color: 0x67efcf });
      show(group, hoop(V(), V(0, 1, 0), 225, 21), lamp);
      show(group, hoop(V(), V(0, 0, 1), 220, 12), lamp);
      // A direct path, from the tilted bell to this listener's centre.
      // The pointer group is already translated to the chosen seat.
      const bell = station(length).center.applyAxisAngle(V(0, 0, 1), 12 * Math.PI / 180);
      show(group, rod(5, V(), bell.sub(p)), lamp);
    }
    b.flush(this.group);
  }
  select(room: Room) {
    for (const [n, p] of this.pointers) p.visible = n === room;
  }
}
