import * as T from "three";
import { furnish } from "./salon";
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
    const fullScale = pressure ? 5200 : 0.00065;
    const start = pressure ? 138 : 176;
    for (let i = 0; i <= this.steps; i++) {
      // The 38 samples represent cells 0,8,…,296 of the fine grid.
      const x = clamp((i * 304 / this.steps - 0.5) / 8, 0, 37);
      const j = Math.min(36, Math.floor(x));
      const value = row ? T.MathUtils.lerp(row[start + j]!, row[start + j + 1]!, x - j) : 0;
      signed(c, value, fullScale);
      for (let k = 0; k <= this.edges; k++) this.colors.setXYZ(i * (this.edges + 1) + k, c.r, c.g, c.b);
    }
    this.colors.needsUpdate = true;
    this.holes.forEach((mesh, i) => {
      const value = row?.[(pressure ? 90 : 114) + i] ?? 0;
      const lift = row?.[66 + i] ?? 0;
      signed(mesh.material.color, value, fullScale);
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
const bell = station(length).center.applyAxisAngle(V(0, 0, 1), Math.PI / 15);
export const bellDistance = (room: Room) => bell.distanceTo(listener[room]) / 1000;

// Same image-source construction as room_audition, restricted to a
// few first arrivals from the bell. The rendered IR sums all sources
// and images through order seven. Coordinates in mm, flight times in ms.
export function arrivals(room: Room, mono: boolean) {
  const planes = [
    ["Direct", 0x67efcf, "x", 0], ["Floor", 0xffbe66, "y", -460],
    ["Back", 0xf997ab, "z", -3530], ["Side", 0x7edcff, "x", 6000],
  ] as const;
  return planes.slice(0, mono ? 1 : 4).map(([name, color, axis, wall]) => {
    const image = bell.clone();
    if (wall) image[axis] = 2 * wall - bell[axis];
    const paths = (mono ? [0] : [-85, 85]).map(x => {
      const end = listener[room].clone().add(V(x, 0, 0));
      const bounce = wall ? end.clone().lerp(image, (wall - end[axis]) / (image[axis] - end[axis])) : undefined;
      return { end, bounce, ms: image.distanceTo(end) / 343.2 };
    });
    return { name, color, paths };
  });
}
export class Hall {
  group = new T.Group();
  private pointers = new Map<Room, T.Group>();
  private routes = new Map<Room, T.Group>();
  private build() {
    furnish(this.group);
    const rail = finish(0xe8b579, 0.34, 0.62);
    const steel = finish(0x24232b, 0.42, 0.21), mesh = finish(0x474656, 0.5, 0.69);
    const b = new Bench();
    for (const [key, p] of Object.entries(listener)) {
      const group = new T.Group();
      group.position.copy(p);
      this.pointers.set(key as Room, group);
      this.group.add(group);
      const floor = key === "loft" ? 1992 : -460;
      const foot = V(p.x, floor, p.z + (key === "near" ? 384 : -261));
      const hanger = p.clone().add(V(0, -120, 0));
      b.add(steel, new T.CylinderGeometry(139, 156, 26, 36).translate(foot.x, floor + 14, foot.z));
      const neck = V(foot.x, hanger.y, foot.z);
      b.add(steel, rod(13, foot, neck));
      b.add(rail, new T.CylinderGeometry(19, 19, 45, 24).translate(foot.x, (floor + neck.y) / 2, foot.z));
      b.add(steel, rod(11, neck, hanger));
      b.add(steel, rod(10, hanger.clone().add(V(-100)), hanger.clone().add(V(100))));
      for (const sign of [-1, 1]) {
        const head = p.clone().add(V(85 * sign, 0, 0));
        b.add(mesh, bead(head, 34, 49, 34));
        b.add(rail, hoop(head, V(0, 1), 34, 4));
        b.add(rail, new T.CylinderGeometry(21, 16, 88, 24).translate(head.x, head.y - 79, head.z));
      }
      const lamp = new T.MeshBasicMaterial({ color: 0x67efcf });
      show(group, hoop(V(), V(0, 1, 0), 225, 21), lamp);
      show(group, hoop(V(), V(0, 0, 1), 220, 12), lamp);
      // A direct path, from the tilted bell to this listener's centre.
      // The pointer group is already translated to the chosen seat.
      show(group, rod(6, V(), bell.clone().sub(p)), lamp);
      const routes = new T.Group();
      this.routes.set(key as Room, routes);
      this.group.add(routes);
      for (const { color, paths } of arrivals(key as Room, false)) {
        const line = new T.MeshBasicMaterial({ color });
        for (const { end, bounce } of paths) {
          if (bounce) {
            show(routes, rod(10, bell, bounce), line);
            show(routes, bead(bounce, 52), line);
          }
          show(routes, rod(10, bounce ?? bell, end), line);
        }
      }
    }
    b.flush(this.group);
  }
  select(room: Room, paths: boolean) {
    if (!this.pointers.size) this.build();
    for (const [n, p] of this.pointers) p.visible = n === room && !paths;
    for (const [n, p] of this.routes) p.visible = n === room && paths;
  }
}
