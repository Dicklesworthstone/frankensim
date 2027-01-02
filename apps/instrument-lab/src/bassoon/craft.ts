import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { clamp, geometry } from "./data";
export const { PI, sin, cos, sqrt, abs, hypot } = Math;
export const tau = PI * 2;
export const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);
export const up = V(0, 1, 0);
export const axis = (a: number) => V(sin(a), 0, cos(a));
export const mix = T.MathUtils.lerp;
export const joints = geometry.joints.map(v => v * 1e3);
export const length = joints[6]!;
export const mouth = (i: number) => V().fromArray(geometry.holes[i]!).multiplyScalar(1e3);

// All drawing tools use mm, upright in the +Y direction. Position and
// section follow arc length from the reed along both legs of the column.
export function station(s: number) {
  const points = geometry.stations;
  const u = clamp(s / length) * (points.length - 1);
  const i = Math.min(Math.floor(u), points.length - 2);
  const a = points[i]!, b = points[i + 1]!, t = u - i;
  const center = V(mix(a[1], b[1], t), mix(a[2], b[2], t), mix(a[3], b[3], t)).multiplyScalar(1e3);
  const r = mix(a[4], b[4], t) * 1e3, bore = mix(a[5], b[5], t) * 1e3;
  return { center, r, bore };
}
export function frame(s: number) {
  const z = station(s + 0.6).center.sub(station(s - 0.6).center).normalize();
  const x = V(0, 0, 1).cross(z).normalize();
  const y = z.clone().cross(x);
  return { x, y, z };
}

export function show(parent: T.Object3D, g: T.BufferGeometry, material: T.Material) {
  const part = new T.Mesh(g, material);
  part.castShadow = part.receiveShadow = !(material instanceof T.MeshBasicMaterial);
  parent.add(part);
  return part;
}

// Rigid pieces share a single draw per finish. Supply a normal and a UV
// even on untextured surfaces so the two renderers see the same buffers.
export class Bench {
  private parts = new Map<T.Material, T.BufferGeometry[]>();
  add(material: T.Material, piece: T.BufferGeometry) {
    if (!piece.hasAttribute("uv")) piece.setAttribute("uv", new T.BufferAttribute(new Float32Array(piece.getAttribute("position").count * 2), 2));
    if (!piece.hasAttribute("normal")) piece.computeVertexNormals();
    if (!piece.index) piece.setIndex(Array.from({ length: piece.getAttribute("position").count }, (_, i) => i));
    if (!this.parts.has(material)) this.parts.set(material, []);
    this.parts.get(material)!.push(piece);
  }
  flush(parent: T.Object3D) {
    for (const [m, pieces] of this.parts) {
      show(parent, mergeGeometries(pieces), m);
      for (const piece of pieces) piece.dispose();
    }
    this.parts.clear();
  }
}
export function turn(origin: T.Vector3, n: T.Vector3, profile: [number, number][], edges = 48) {
  const q = new T.Quaternion().setFromUnitVectors(up, n);
  return new T.LatheGeometry(profile.map(([y, r]) => new T.Vector2(r, y)), edges)
    .applyQuaternion(q).translate(origin.x, origin.y, origin.z);
}
export function hoop(origin: T.Vector3, n: T.Vector3, r: number, wire: number) {
  const q = new T.Quaternion().setFromUnitVectors(V(0, 0, 1), n);
  return new T.TorusGeometry(r, wire, 8, r > 13 ? 80 : 32)
    .applyQuaternion(q).translate(origin.x, origin.y, origin.z);
}
export const bead = (p: T.Vector3, x: number, y = x, z = x) =>
  new T.SphereGeometry(1, 20, 14).scale(x, y, z).translate(p.x, p.y, p.z);
export function rod(r: number, ...path: T.Vector3[]) {
  if (path.length < 2) throw new Error("Empty rod");
  const line = path.length === 2 ? new T.LineCurve3(path[0]!, path[1]!) : new T.CatmullRomCurve3(path);
  return new T.TubeGeometry(line, path.length === 2 ? 1 : 4 * path.length, r, 12);
}

// A continuous sweep keeps the socket, bocal and U bend round even
// where their axis is nearly parallel to the optical axis.
export function sweep(start: number, end: number, count: number,
  radius: (s: number) => number, sides = 40, arc = tau, angle = 0) {
  const pos: number[] = [], indices: number[] = [], coords: number[] = [];
  for (let i = 0; i <= count; i++) {
    const s = mix(start, end, i / count), p = station(s).center, { x, y } = frame(s), r = radius(s);
    for (let j = 0; j <= sides; j++) {
      const a = angle + arc * j / sides;
      const v = p.clone().addScaledVector(x, r * cos(a)).addScaledVector(y, r * sin(a));
      pos.push(v.x, v.y, v.z);
      coords.push(j / sides, s / 180);
      if (i < count && j < sides) {
        const n = i * (sides + 1) + j, m = n + sides + 1;
        indices.push(n, n + 1, m, m, n + 1, m + 1);
      }
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new T.Float32BufferAttribute(coords, 2));
  g.setIndex(indices);
  g.computeVertexNormals();
  if (arc === tau) {
    const norms = g.getAttribute("normal");
    for (let i = 0; i <= count; i++) {
      const a = i * (sides + 1), b = a + sides;
      const v = V().fromBufferAttribute(norms, a).add(V().fromBufferAttribute(norms, b)).normalize();
      for (const k of [a, b]) norms.setXYZ(k, v.x, v.y, v.z);
    }
  }
  return g;
}

// Static artwork. Freeze it once so a canvas update cannot invalidate
// the renderer's accumulation on an otherwise still frame.
export function enamel(ctx: CanvasRenderingContext2D) {
  const { width, height } = ctx.canvas;
  const data = ctx.getImageData(0, 0, width, height).data;
  const pixels = new Uint8Array(data.length);
  const stride = width * 4;
  for (let y = 0; y < height; y++) {
    pixels.set(data.subarray(y * stride, (y + 1) * stride), (height - 1 - y) * stride);
  }
  const map = new T.DataTexture(pixels, width, height);
  map.colorSpace = T.SRGBColorSpace;
  map.magFilter = T.LinearFilter;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return map;
}

function figuredMaple() {
  const w = 512, h = 1024;
  const bytes = new Uint8Array(4 * w * h), rough = new Uint8Array(bytes.length);
  let seed = 292;
  function noise() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296 - 0.5;
  }
  const fibres = Array.from({ length: w }, noise);
  for (let row = 0; row < h; row++) {
    const t = tau * row / h;
    for (let col = 0; col < w; col++) {
      const a = col * tau / w;
      const u = a + 0.013 * sin(3 * t + sin(a)) + 0.009 * cos(2 * t - a);
      const flame = 19 * t + 1.9 * sin(2 * a + 2 * t) + 1.2 * sin(5 * t + a) + 0.67 * sin(7 * a - t);
      const fibre = fibres[Math.round(u * w / tau + w) % w]!;
      const fleck = 0.055 * noise() + fibre * 0.147;
      const curl = (0.104 + 0.045 * sin(3 * a + t)) * sin(flame) + 0.038 * sin(2 * flame + 0.9);
      const v = 0.91 + curl + 0.033 * sin(22 * u + cos(t)) + 0.065 * sin(3 * a + 2 * t) + fleck;
      const i = (row * w + col) * 4;
      bytes[i] = 76 * v; bytes[i + 1] = 19 * v * v; bytes[i + 2] = 21 * v;
      bytes[i + 3] = rough[i + 3] = 255;
      rough[i] = rough[i + 1] = rough[i + 2] = clamp(166 - (v - 1) * 45, 0, 255);
    }
  }
  function make(data: Uint8Array) {
    const texture = new T.DataTexture(data, w, h);
    texture.generateMipmaps = true;
    texture.minFilter = T.LinearMipmapLinearFilter;
    texture.magFilter = T.LinearFilter;
    texture.wrapS = texture.wrapT = T.RepeatWrapping;
    texture.anisotropy = 8;
    texture.needsUpdate = true;
    return texture;
  }
  const map = make(bytes);
  map.colorSpace = T.SRGBColorSpace;
  return { map, roughnessMap: make(rough) };
}

export const finish = (color: number, roughness = 0.42, metalness = 0) =>
  new T.MeshStandardMaterial({ color, roughness, metalness });

export class Finishes {
  wood = new T.MeshPhysicalMaterial({ ...figuredMaple(), roughness: 0.49, clearcoat: 0.72, clearcoatRoughness: 0.215 });
  lining = finish(0x150b09, 0.85);
  silver = finish(0xf1f5ff, 0.15, 0.957);
  antique = finish(0x887358, 0.34, 0.86);
  brass = finish(0xd2a261, 0.28, 0.81);
  gold = finish(0xffbb50, 0.23, 0.94);
  satin = finish(0xe69634, 0.30, 0.88);
  pad = finish(0x7c4323, 0.69);
  ferrule = finish(0xffefd1, 0.32);
  ebony = finish(0x190e0b, 0.45);
  cane = finish(0xdca85a, 0.53);
  leaf = new T.MeshStandardMaterial({ color: 0xe3bc79, roughness: 0.51, vertexColors: true });
  laminate = new T.MeshStandardMaterial({ color: 0xffbd5a, roughness: 0.32, metalness: 0.79, vertexColors: true });
  binding = finish(0x671f30, 0.61);
  shade = new T.MeshBasicMaterial({ color: 0x130906 });
  // No geometry change or material mutation in the render loop.
  apply(group: T.Object3D, metal: boolean) {
    const polished = [this.silver, this.brass, this.ferrule];
    const satin = [this.wood, this.antique, this.cane, this.binding, this.pad];
    group.traverse(o => {
      if (!(o instanceof T.Mesh)) return;
      const initial = o.userData.finish ??= o.material;
      o.material = !metal ? initial : initial === this.leaf ? this.laminate : polished.includes(initial) ? this.gold
        : satin.includes(initial) ? this.satin : initial;
    });
  }
}
