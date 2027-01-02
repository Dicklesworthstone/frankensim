// A station on the lathe is [distance along the spindle, radius], in mm.
// The section may run back along the spindle, as at the lip of the cup.
import * as T from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

export const v = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);
export type V = T.Vector3;
export const X = v(1), Y = v(0, 1), Z = v(0, 0, 1);
export type Profile = [number, number][];
const { cos, sin, PI, hypot } = Math;

// Analytic meridian normals keep a round rim smooth even in a raking light.
// theta = 0 points up, theta = pi/2 faces the player’s right.
export function turning(section: Profile, sides = 64, arc = 2 * PI, from = 0) {
  const g = new T.BufferGeometry();
  const count = section.length * (sides + 1);
  const p = new Float32Array(3 * count), n = new Float32Array(3 * count);
  const uv = new Float32Array(2 * count);
  const tris: number[] = [];
  const tangent = (i: number) => {
    const a = section[i]!, b = section[i + 1]!, dx = b[0] - a[0], dr = b[1] - a[1];
    const len = hypot(dx, dr) || 1;
    return [dx / len, dr / len] as const;
  };
  const [x0] = section[0]!, span = section.at(-1)![0] - x0 || 1;
  for (let i = 0; i < section.length; i++) {
    const [x, r] = section[i]!;
    const [a, b] = tangent(Math.max(0, i - 1));
    const [c, d] = tangent(Math.min(section.length - 2, i));
    const length = hypot(a + c, b + d) || 1;
    const nx = -(b + d) / length, nr = (a + c) / length;
    for (let j = 0; j <= sides; j++) {
      const t = from + arc * j / sides, y = cos(t), z = sin(t);
      const k = i * (sides + 1) + j;
      p[k * 3] = x; p[k * 3 + 1] = y * r; p[k * 3 + 2] = z * r;
      n[k * 3] = nx; n[k * 3 + 1] = y * nr; n[k * 3 + 2] = z * nr;
      uv[k * 2] = (x - x0) / span; uv[k * 2 + 1] = j / sides;
      if (i && j) {
        const l = k - sides - 1;
        tris.push(l - 1, l, k, l - 1, k, k - 1);
      }
    }
  }
  g.setIndex(tris);
  g.setAttribute("position", new T.BufferAttribute(p, 3));
  g.setAttribute("normal", new T.BufferAttribute(n, 3));
  g.setAttribute("uv", new T.BufferAttribute(uv, 2));
  return g;
}

export function place(g: T.BufferGeometry, start: V, axis: V) {
  if (!axis.equals(X)) g.applyQuaternion(new T.Quaternion().setFromUnitVectors(X, axis.clone().normalize()));
  return g.translate(start.x, start.y, start.z);
}

// Batch parts which move as a unit, keeping the number of draws independent
// of the number of beads, solder joints or windings on the water key.
export class Bench {
  private parts = new Map<T.Material, T.BufferGeometry[]>();
  add(m: T.Material, g: T.BufferGeometry) {
    if (!this.parts.has(m)) this.parts.set(m, []);
    this.parts.get(m)!.push(g);
  }
  turn(m: T.Material, at: V, axis: V, section: Profile, sides?: number) {
    this.add(m, place(turning(section, sides), at, axis));
  }
  pin(m: T.Material, at: V, axis: V, length: number, r: number, sides = 32) {
    const f = Math.min(length / 6, r * .13);
    this.turn(m, at, axis, [[0, 0], [0, r - f], [.24 * f, r - .24 * f], [f, r],
      [length - f, r], [length - .24 * f, r - .24 * f], [length, r - f], [length, 0]], sides);
  }
  ring(m: T.Material, at: V, axis: V, r: number, wire: number, sides = 64) {
    const g = new T.TorusGeometry(r, wire, 16, sides).rotateY(PI / 2);
    this.add(m, place(g, at, axis));
  }
  bend(m: T.Material, path: V[], r: number, sides = 20) {
    const c = new T.CatmullRomCurve3(path);
    this.add(m, new T.TubeGeometry(c, Math.max(12, 2 * path.length), r, sides));
  }
  bead(m: T.Material, at: V, rx: number, ry = rx, rz = ry) {
    this.add(m, new T.SphereGeometry(1, 32, 20).scale(rx, ry, rz).translate(at.x, at.y, at.z));
  }
  join(target: T.Group) {
    for (const [metal, parts] of this.parts) {
      const mesh = new T.Mesh(mergeGeometries(parts), metal);
      mesh.castShadow = mesh.receiveShadow = true;
      target.add(mesh);
    }
    this.parts.clear();
  }
}
