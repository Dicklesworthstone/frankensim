// Surfaces made solely from the moving geometry and the solver probes.
// No harmonic inferred from a note name enters either drawing.
import * as T from "three";
import { turning, v, type V } from "./turning.ts";
import { clamp, mix } from "./positions.ts";
import type { Design } from "./model.ts";
import { BODY, type Horn, type Layout, type Snapshot } from "./take.ts";

const { PI, cos, sin, abs } = Math;
const neg = new T.Color(0x428fff), still = new T.Color(0xf2eeda), pos = new T.Color(0xff4e2f);
const quiet = new T.Color(0x102f59), middle = new T.Color(0x49d2ce), loud = new T.Color(0xffce69);
export function tint(c: T.Color, q: number, unsigned: boolean) {
  const t = Math.sqrt(clamp(abs(q)));
  if (unsigned) return t < .54 ? c.copy(quiet).lerp(middle, t / .54) : c.copy(middle).lerp(loud, (t - .54) / .46);
  return c.copy(still).lerp(q < 0 ? neg : pos, t);
}

export function surface(h: Design, horn: Horn, layout: Layout) {
  const root = new T.Group(), { bore, tract } = layout;
  const sides = 44, rows = 432;
  const sites = Array.from({ length: rows + 1 }, (_, i) => i * h.length / rows);
  for (const [s] of h.stations) if (!sites.includes(s)) sites.push(s);
  sites.sort((a, b) => a - b);
  const tube = turning(sites.map(s => [s, 1]), sides);
  const dye = new T.BufferAttribute(new Float32Array(sites.length * (sides + 1) * 3), 3);
  tube.setAttribute("color", dye);
  const air = new T.Mesh(tube, new T.MeshStandardMaterial({
    vertexColors: true, side: T.DoubleSide, roughness: .39, metalness: .32,
  }));
  air.frustumCulled = false;
  const skin = horn.metals.brass, n = skin.points.length, radial = 120;
  const shell = turning(skin.points.map(s => [h.rim - s * 1000, h.radius(h.length - s * 1000)]), radial);
  const coat = new T.BufferAttribute(new Float32Array(n * (radial + 1) * 3), 3);
  shell.setAttribute("color", coat);
  const flex = new T.Mesh(shell, air.material);
  flex.position.set(0, h.y, h.z); flex.frustumCulled = false;
  const reference = new T.Mesh(new T.TorusGeometry(h.radius(h.length), .45, 8, 120),
    new T.MeshBasicMaterial({ color: 0xffffff }));
  reference.rotation.y = PI / 2; reference.position.copy(h.axis);
  root.add(air, flex, reference);

  // Physical length and gas-grid coordinate are different during a
  // stroke. The two end cells of the stretch are rounded inwards.
  const low = horn.geometry.stretch[0] * 1000, high = horn.geometry.stretch[1] * 1000;
  const lengths = new Float32Array(bore.length), values = new Float32Array(bore.length);
  const p = v(), up = v(), cross = v(), color = new T.Color();
  function fold(s: number, x: number, at: V, n: V, b: V) {
    const end = h.end + x, home = end + PI * h.bend;
    const turn = home + end - h.turn;
    if (s <= end) {
      at.set(s, 0, 0); n.set(0, 1, 0); b.set(0, 0, 1);
    } else if (s < home) {
      const t = (s - end) / h.bend;
      at.set(end + h.bend * sin(t), h.bend * (cos(t) - 1), 0);
      n.set(sin(t), cos(t), 0); b.set(0, 0, 1);
    } else if (s <= turn) {
      at.set(end - (s - home), h.y, 0);
      n.set(0, -1, 0); b.set(0, 0, 1);
    } else if (s < turn + PI * h.back) {
      const t = (s - turn) / h.back;
      at.set(h.turn - h.back * sin(t), h.y, h.back * (cos(t) - 1));
      n.set(0, -1, 0); b.set(-sin(t), 0, cos(t));
    } else {
      at.set(h.rim + s - h.length - 2 * x, h.y, h.z);
      n.set(0, -1, 0); b.set(0, 0, -1);
    }
  }
  let extension = -1, grid: Layout | undefined;
  // Share the physical tap positions and the same time window between
  // the unfolded column and the moving tube. Only the latter updates
  // the mesh's cached extension and grid.
  function profile(f: Snapshot, rms: boolean) {
    const map = f.layout ?? layout, { bore, cells } = map;
    const a = cells ? h.length * Math.ceil(cells * low / h.length) / cells : low;
    const b = cells ? h.length * Math.floor(cells * high / h.length) / cells : high;
    const jac = (s: number) => clamp((s - a) / (b - a));
    const x = f.body[BODY.actual]! * 1000;
    bore.forEach((coordinate, j) => {
      const s = coordinate * h.length;
      lengths[j] = s + 2 * x * jac(s);
      if (!rms) values[j] = f.field[j]!;
      else if (f.energy) values[j] = Math.sqrt(Math.max(0, f.energy[j]!));
      else {
        const a = f.trace("field", j, .052).values;
        let sum = 0;
        for (let k = 0; k < a.length; k++) sum += a[k]! ** 2;
        values[j] = Math.sqrt(sum / a.length);
      }
    });
    return { x, jac, map };
  }
  function pressure(f: Snapshot, rms: boolean) {
    const { x, jac, map } = profile(f, rms), { bore } = map;
    const position = tube.getAttribute("position"), normal = tube.getAttribute("normal");
    const move = x !== extension || grid !== map;
    grid = map;
    extension = x;
    let left = 0;
    for (let i = 0; i < sites.length; i++) {
      const u = sites[i]!, s = u + 2 * x * jac(u);
      while (left < bore.length - 2 && u > h.length * bore[left + 1]!) left++;
      const t = clamp((s - lengths[left]!) / (lengths[left + 1]! - lengths[left]!));
      tint(color, mix(values[left]!, values[left + 1]!, t) / (rms ? 3450 : 5550), rms);
      if (move) fold(s, x, p, up, cross);
      const r = h.radius(u);
      for (let j = 0; j <= sides; j++) {
        const k = i * (sides + 1) + j;
        dye.setXYZ(k, color.r, color.g, color.b);
        if (move) {
          const t = j * 2 * PI / sides;
          const nx = up.x * cos(t) + cross.x * sin(t);
          const ny = up.y * cos(t) + cross.y * sin(t);
          const nz = up.z * cos(t) + cross.z * sin(t);
          position.setXYZ(k, p.x + r * nx, p.y + r * ny, p.z + r * nz);
          normal.setXYZ(k, nx, ny, nz);
        }
      }
    }
    if (move) {
      position.needsUpdate = true;
      tube.computeVertexNormals();
      weld(normal, sites.length, sides);
    }
    dye.needsUpdate = true;
  }

  // On a cylindrical stem axial motion is tangential. The same travel
  // can sweep a large volume at the flare. Project each mode onto the
  // outward normal of the resting profile *before* taking RMS, keeping
  // interference between axial and radial components as well as modes.
  function shapes(parts: typeof skin) {
    return parts.modes.map(({ axial, radial }) => {
      const result = new Float64Array(3 * n);
      result.set(axial); result.set(radial, n);
      for (let i = 0; i < n; i++) {
        const a = parts.points[Math.max(i - 1, 0)]! * 1000;
        const b = parts.points[Math.min(i + 1, n - 1)]! * 1000;
        const dx = a - b, dr = h.radius(h.length - b) - h.radius(h.length - a);
        result[2 * n + i] = (dx * radial[i]! - dr * axial[i]!) / Math.hypot(dx, dr);
      }
      return result;
    });
  }
  const bank = { brass: shapes(skin), gold: shapes(horn.metals.gold) };
  const field = new Float32Array(n * 3), instant = new Float32Array(n * 3);
  const wall = field.subarray(0, 2 * n), normal = field.subarray(2 * n);
  let normalScale = 0;
  function walls(f: Snapshot, mode: number, gain: number, rms: boolean) {
    const geometry = shell.getAttribute("position");
    field.fill(0);
    let amplitude = 0;
    const skin = horn.metals[f.metal], shapes = bank[f.metal];
    // At concert speed show the RMS envelope at each point. Sum the
    // actual mode responses *before* squaring so cancellation survives.
    // Pausing and slowing down expose the signed instantaneous shape.
    const offset = bore.length + tract.length;
    const gram = rms ? f.energy : undefined;
    const coeff = rms && !gram ? skin.modes.map((_, j) => f.trace("field", offset + j, .052).values) : [];
    const samples = coeff[0]?.length ?? 1;
    if (gram) {
      let slot = offset;
      for (const [j, a] of shapes.entries()) {
        for (let k = j; k < shapes.length; k++) {
          const term = gram[slot++]! * (j === k ? 1 : 2);
          if (mode >= 0 && (mode !== j || mode !== k)) continue;
          const b = shapes[k]!;
          for (let i = 0; i < field.length; i++) field[i] = field[i]! + term * a[i]! * b[i]!;
        }
      }
    } else for (let k = 0; k < samples; k++) {
      instant.fill(0);
      for (let j = 0; j < skin.modes.length; j++) {
        if (mode >= 0 && mode !== j) continue;
        const step = rms ? coeff[j]![k]! : f.field[offset + j]!;
        const shape = shapes[j]!;
        for (let i = 0; i < field.length; i++) instant[i] = instant[i]! + step * shape[i]!;
      }
      for (let i = 0; i < field.length; i++) field[i] = rms ? field[i]! + instant[i]! ** 2 : instant[i]!;
    }
    if (rms) for (let i = 0; i < field.length; i++) field[i] = Math.sqrt(Math.max(0, field[i]!) / samples);
    for (const q of wall) amplitude = Math.max(amplitude, abs(q));
    // A lower floor resolves nodes of the quiet, higher modes.
    normalScale = mode < 0 ? .05 : .0005;
    for (const q of normal) normalScale = Math.max(normalScale, abs(q));
    // Display gain in mm per micrometre. Keep the visible excursion
    // smaller than the depth of the turn round the bell.
    const scale = Math.min(.001 * gain, 13 / Math.max(amplitude, .00001));
    for (let i = 0; i < n; i++) {
      const s = skin.points[i]! * 1000;
      const x = h.rim - s + wall[i]! * scale;
      const r = h.radius(h.length - s) + wall[i + n]! * scale;
      tint(color, normal[i]! / normalScale, rms);
      for (let j = 0; j <= radial; j++) {
        const t = 2 * PI * j / radial, k = i * (radial + 1) + j;
        geometry.setXYZ(k, x, r * cos(t), r * sin(t));
        coat.setXYZ(k, color.r, color.g, color.b);
      }
    }
    geometry.needsUpdate = true; coat.needsUpdate = true;
    shell.computeVertexNormals();
    weld(shell.getAttribute("normal"), n, radial);
    return scale * 1000;
  }
  return {
    root, wall, lengths, values, profile, tap: Math.floor(bore.length / 4),
    get normalScale() { return normalScale; },
    centre(j: number) {
      const at = v();
      fold(lengths[j]!, extension, at, up, cross);
      return at;
    },
    display(lens: "bore" | "bell", f: Snapshot, rms: boolean, mode: number, gain: number) {
      air.visible = lens === "bore";
      flex.visible = reference.visible = lens === "bell";
      if (air.visible) pressure(f, rms);
      else return walls(f, mode, gain, rms);
    },
  };
}

function weld(normal: T.BufferAttribute | T.InterleavedBufferAttribute, rings: number, sides: number) {
  const p = v(), q = v();
  for (let i = 0; i < rings; i++) {
    const a = i * (sides + 1), b = a + sides;
    p.fromBufferAttribute(normal, a).add(q.fromBufferAttribute(normal, b)).normalize();
    normal.setXYZ(a, p.x, p.y, p.z); normal.setXYZ(b, p.x, p.y, p.z);
  }
  normal.needsUpdate = true;
}
