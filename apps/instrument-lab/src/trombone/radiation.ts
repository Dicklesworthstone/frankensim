// Far-field pressure per unit source flow. This is a polar diagram,
// centred at the bell. Its radius is a ratio, never a wavefront distance.
import * as T from "three";
import { mix, clamp } from "./positions.ts";
import { v, type V } from "./turning.ts";
import type { Beam, Book, Seat } from "./take.ts";

const { sin, cos, PI } = Math;

// Same linear frequency interpolation and nearest 6° sector as the
// room solver. Interpolate between sectors for the drawing only.
export function pattern(beam: Beam, hz: number) {
  const { angle, f, lobe } = beam;
  let i = 0;
  while (i + 2 < f.length && hz > f[i + 1]!) i++;
  const u = clamp((hz - f[i]!) / (f[i + 1]! - f[i]!));
  const samples = lobe.map(row => mix(row[i]!, row[i + 1]!, u));
  const scale = Math.max(...samples);
  const at = (theta: number) => {
    let j = 0;
    while (j + 2 < angle.length && theta > angle[j + 1]!) j++;
    const s = clamp((theta - angle[j]!) / (angle[j + 1]! - angle[j]!));
    return mix(samples[j]!, samples[j + 1]!, s);
  };
  const nearest = (theta: number) => samples[angle.reduce((k, a, j) =>
    Math.abs(theta - a) < Math.abs(theta - angle[k]!) ? j : k, 0)]!;
  return { at, nearest, scale };
}

// Orient the pair of ears in the model's frame. +X is the acoustic
// axis, +Y the projection of the room vertical and +Z the player's right.
export function listener(room: Book["room"], seat: Seat) {
  const x = v().fromArray(room.axis).normalize(), z = x.clone().cross(v(0, 0, 1)).normalize();
  const y = z.clone().cross(x);
  const [a, b] = room.seats[seat];
  const offset = v().fromArray(a).lerp(v().fromArray(b), .5).sub(v().fromArray(room.source));
  const direction = v(x.dot(offset), y.dot(offset), z.dot(offset)).normalize();
  return { distance: offset.length(), angle: Math.acos(clamp(direction.x, -1, 1)), direction };
}

const RADIUS = 595;
const rows = 120, sides = 112, stride = sides + 1;
export function radiation(origin: V, beam: Beam, room: Book["room"]) {
  const root = new T.Group();
  root.position.copy(origin);
  const g = new T.BufferGeometry();
  const positions = new T.BufferAttribute(new Float32Array((rows + 1) * stride * 3), 3);
  const colours = new T.BufferAttribute(new Float32Array(positions.array.length), 3);
  g.setAttribute("position", positions); g.setAttribute("color", colours);
  const faces: number[] = [], web: number[] = [];
  for (let i = 0; i <= rows; i++) for (let j = 0; j <= sides; j++) {
    const a = i * stride + j, b = a + stride;
    if (j !== sides && i !== rows) faces.push(a, b, a + 1, a + 1, b, b + 1);
    if (i % 5 === 0 && j < sides) web.push(a, a + 1);
    if (j % 7 === 0 && j < sides && i !== rows) web.push(a, b);
  }
  g.setIndex(faces);
  const cloth = new T.Mesh(g, new T.MeshBasicMaterial({
    side: T.DoubleSide, vertexColors: true, transparent: true, opacity: .21, depthWrite: false,
  }));
  const lines = new T.BufferGeometry();
  lines.setAttribute("position", positions); lines.setAttribute("color", colours);
  lines.setIndex(web);
  const mesh = new T.LineSegments(lines, new T.LineBasicMaterial({
    vertexColors: true, transparent: true, opacity: .62, depthWrite: false,
  }));
  mesh.renderOrder = 1;
  for (const shape of [g, lines]) shape.boundingSphere = new T.Sphere(v(), RADIUS);
  root.add(cloth, mesh);

  const low = new T.Color(0x487ce3), mid = new T.Color(0x52ebd1), high = new T.Color(0xffc178);
  let last = -1, shape: ReturnType<typeof pattern>;
  // Include all four listener markers in the framing, so switching
  // seats doesn't move the bell or change the scale of the diagram.
  const markers = (Object.keys(room.seats) as Seat[]).map(seat =>
    origin.clone().addScaledVector(listener(room, seat).direction, RADIUS * 1.15));
  function bounds(include: (x: number, y: number, z: number, radius: number) => void) {
    // Each hoop fits in the ball at its axial station. Vertex zero
    // of each row is the positive Y extremum of the hoop.
    for (let i = 0; i <= rows; i++) {
      include(origin.x + positions.getX(i * stride), origin.y, origin.z, positions.getY(i * stride));
    }
    for (const m of markers) include(m.x, m.y, m.z, 12);
  }
  function set(hz: number) {
    if (last === hz) return;
    last = hz; shape = pattern(beam, hz);
    for (let i = 0; i <= rows; i++) {
      const a = PI * i / rows, p = shape.at(a) / shape.scale;
      const c = p < .5 ? low.clone().lerp(mid, 2 * p) : mid.clone().lerp(high, 2 * p - 1);
      const x = RADIUS * p * cos(a), r = RADIUS * p * sin(a);
      for (let j = 0; j <= sides; j++) {
        const b = j * 2 * PI / sides;
        positions.setXYZ(i * stride + j, x, r * cos(b), r * sin(b));
        colours.setXYZ(i * stride + j, c.r, c.g, c.b);
      }
    }
    positions.needsUpdate = colours.needsUpdate = true;
  }
  function ray(seat: Seat) {
    const ear = listener(room, seat), level = shape.nearest(ear.angle);
    const point = (r: number) => origin.clone().addScaledVector(ear.direction, RADIUS * r);
    return { ...ear, end: point(1.15), contact: point(shape.at(ear.angle) / shape.scale),
      gain: level, relative: level / shape.scale };
  }
  return { root, set, ray, bounds };
}
