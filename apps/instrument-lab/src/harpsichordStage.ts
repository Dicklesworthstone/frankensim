import * as T from "three";
import {frameReader,punchyAgx,recitalRenderer} from "./recitalRenderer";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import type { Playing } from "./harpsichordHands";
import { boardY, cavityY, diagram } from "./harpsichordAtlas";
import { armPose } from "./anatomy/arm.js";
import { makeHandView } from "./anatomy/hand.js";
import { armLayout, carriage, jointPose, manualKeys } from "./anatomy/manual.js";

import { canvas, decoration, platform, engraving, finishPainting, moulding, nameplate } from "./harpsichordMarquetry";
export type View =
  | "case"
  | "keys"
  | "field"
  | "jack"
  | "release"
  | "sound"
  | "wire"
  | "air"
  | "bridge"
  | "spectrum"
  | "touch"
  | "pair"
  | "cycle"
  | "modes";
export type Layer = "rms" | "signed";
export type Wire = {
  x: number;
  pivot?: number;
  key: number;
  length: number;
  mu: number;
  ei: number;
  pluck: number;
  diameter: number;
  overlap: number;
  thickness: number;
  tension: number;
  brass: boolean;
  clearance: number;
  lift: number;
};
export type Layout = {
  jackRange_m?: number;
  jackOrigin_m?: number;
  pivotZero?: number;
  action?: { hinge: number[]; stock: number[]; spring: number[]; rest: number[] };
  levers?: [number, number, number, number][];
  ribs: [number, number, number, number, number][];
  wires: Wire[];
  nodes: [number, number][];
  wood: string;
  card: {
    mesh: number;
    scale_ratio?: number;
    vent_y?: number;
    proof_pa?: number;
    pitch_m: number;
    lid_rad: number;
    hinge_m: number;
    overhang_m: number;
    pivot_to_nut_m: number;
    follower_kg?: number;
    section_m?: [number, number];
    stop_allowance_m?: number;
    tail_margin_m: number;
    travel_m: number;
    bridge_height_m: number;
    board_h_m: number;
    bridge_width_m: number;
    ranks: number;
    first_key: number;
    stagger_m: number;
    concert_hz: number;
    leaf_length_m: number;
    overlap_m: number;
    leaf_width_m: number;
    leaf_e: number;
    leaf_thickness_m: number;
    rho: number;
    el: number;
    eta: number;
  };
};
type GPUDriver = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "dispose" | "shadowMap"> & {
  backend: { device: GPUDevice };
  info: {
    f3d: {
      route: string;
      visualPreset: { name: string };
      presentedRenders: number;
      nativeDrawCalls: number;
      idle?: { reason: string; samples: number };
    };
  };
  init(): Promise<void>;
  getRenderScale(): number;
  renderAsync(s: T.Scene, c: T.Camera): Promise<void>;
  onDeviceLost: (info: { message: string }) => void;
};
type Driver = {
  createWebGPURendererClass(
    lib: typeof import("three/webgpu"),
    options: object,
  ): new (opts: T.WebGLRendererParameters) => GPUDriver;
};
const [load] = Object.values(
  import.meta.glob<Driver>("../../../../franken_threed/tools/ingest/three_renderer.mjs"),
);

// The browser compositor can skip entire wires when shrinking a large canvas.
// Resolve the Cinematic frame on its own device before handing it to the browser.
// Integrate a 4x4 footprint. At a silhouette, extend the filter along
// the tangent. Reuse stable reflections only with a stationary camera.
function presentation(device: GPUDevice, source: HTMLCanvasElement, display: HTMLCanvasElement) {
  const input = source.getContext("webgpu") as GPUCanvasContext;
  const output = display.getContext("webgpu") as GPUCanvasContext;
  // Cinematic already encoded the gamut and transfer function. Preserve
  // its P3 primaries and extended-range attachment on capable displays.
  const config = input.getConfiguration?.();
  const format = config?.format ?? navigator.gpu.getPreferredCanvasFormat();
  // The DOM declarations expose GPUTextureUsageFlags but omit the value namespace.
  const COPY_SRC = 0x01,
    COPY_DST = 0x02,
    TEXTURE_BINDING = 0x04,
    RENDER_ATTACHMENT = 0x10;
  output.configure({
    device, format, usage: RENDER_ATTACHMENT | COPY_SRC, alphaMode: "premultiplied",
    colorSpace: config?.colorSpace, toneMapping: config?.toneMapping,
  });
  const module = device.createShaderModule({
    code: `
    @group(0) @binding(0) var frame: texture_2d<f32>;
    @group(0) @binding(1) var linearFilter: sampler;
    @group(0) @binding(2) var previous: texture_2d<f32>;
    struct Varying {
      @builtin(position) position: vec4f, @location(0) uv: vec2f,
      @location(1) @interpolate(flat) sample: u32
    }
    @vertex fn vertex(@builtin(vertex_index) i: u32, @builtin(instance_index) sample: u32) -> Varying {
      let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
      return Varying(vec4f(uv * vec2f(2, -2) + vec2f(-1, 1), 0, 1), uv, sample);
    }
    fn readAt(uv: vec2f) -> vec4f {
      return textureSampleLevel(frame, linearFilter, uv, 0.0);
    }
    fn quadrant(u: vec2f, step: vec2f) -> vec4f {
      let a = u + step;
      let b = u + 3.0 * step;
      return (4.0 * readAt(a) + 2.0 * (readAt(vec2f(a.x,b.y)) +
              readAt(vec2f(b.x,a.y))) + readAt(b)) / 9.0;
    }
    fn spatial(u: vec2f, px: vec2f) -> vec4f {
      // Overlap adjacent pixels slightly so a long gilded edge does
      // not jump a whole pixel when its centre crosses the pixel grid.
      let r = 0.18 * px;
      let s = vec2f(r.x, -r.y);
      let nw = quadrant(u,-r);
      let se = quadrant(u,r);
      let ne = quadrant(u,s);
      let sw = quadrant(u,-s);
      let base = (nw+se+ne+sw) * 0.25;
      // Include coverage for the transparent scientific views.
      let luma = vec4f(0.213,0.715,0.072,0.22);
      let gradient = vec2f(dot(ne+se-nw-sw,luma),dot(sw+se-ne-nw,luma));
      let contrast = length(gradient);
      if (contrast < 0.055) { return base; }
      let dir = px * vec2f(-gradient.y,gradient.x) / contrast;
      let near = readAt(u-0.53*dir)+readAt(u+0.53*dir);
      let far = readAt(u-1.06*dir)+readAt(u+1.06*dir);
      let along = (2*near+far)/6;
      // Do not pull a corner or an isolated highlight along its neighbours.
      let coherence = 1.0-smoothstep(0.055,0.23,abs(dot(along-base,luma)));
      return mix(base,along,0.4*coherence*smoothstep(0.055,0.35,contrast));
    }
    @fragment fn resolve(v: Varying) -> @location(0) vec4f {
      let now = spatial(v.uv, fwidth(v.uv));
      if (v.sample == 0u) { return now; }
      let old = textureLoad(previous,vec2i(v.position.xy),0);
      if (v.sample > 1u) { return mix(old,now,1.0/f32(v.sample)); }
      // Reject changes in any channel, including equally bright colours.
      // A new attack or a moving key must be visible in this very frame.
      let delta = abs(now-old);
      let peak = max(max(delta.r,delta.g),max(delta.b,delta.a));
      let stable = 1.0-smoothstep(0.032,0.115,peak);
      return mix(now,old,0.8*stable);
    }`,
  });
  const pipeline = device.createRenderPipeline({
    layout: "auto",
    vertex: { module, entryPoint: "vertex" },
    fragment: { module, entryPoint: "resolve", targets: [{ format }] },
  });
  const sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const reader = frameReader(device, input);
  let history: GPUTexture | undefined, previousRevision = -1;
  return {
    dispose() {
      reader.dispose();
      history?.destroy();
      output.unconfigure();
    },
    show(sample: number, revision: number, steady: boolean) {
      const { width, height } = display;
      if (history?.width !== width || history.height !== height) {
        history?.destroy();
        history = device.createTexture({
          size: [width, height],
          format,
          usage: TEXTURE_BINDING | COPY_DST,
        });
        previousRevision = -1;
      }
      const encoder = device.createCommandEncoder();
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: reader.read(encoder).createView() },
          { binding: 1, resource: sampler },
          { binding: 2, resource: history.createView() },
        ],
      });
      const target = output.getCurrentTexture();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: target.createView(),
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      // First instance carries the resolve mode without a uniform upload.
      // A camera cut, take switch or resize always starts from a clean image.
      const mode = revision !== previousRevision ? 0 : sample > 1 ? sample : Number(steady);
      pass.draw(3, 1, 0, mode);
      pass.end();
      encoder.copyTextureToTexture({ texture: target }, { texture: history }, [width, height]);
      device.queue.submit([encoder.finish()]);
      previousRevision = revision;
    },
  };
}

const v = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
const mat = (color: number, metalness = 0, roughness = 0.48) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
function heatMap(width: number, height: number) {
  const pixels = new Uint8ClampedArray(width * height * 4);
  const tex = new T.DataTexture(new Uint8Array(pixels.buffer), width, height);
  tex.colorSpace = T.SRGBColorSpace;
  tex.minFilter = tex.magFilter = T.LinearFilter;
  return { tex, pixels };
}

// A hand-painted floral border on narrow planks. Only the small panel
// between the nut and the bridge changes its finish in the wood comparison.
function grain(cedar: boolean, side: T.Vector2[], wires: Wire[]) {
  const c = canvas(1024, 2048, 2);
  let seed = 208;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  c.fillStyle = cedar ? "#af6543" : "#e0ae6d";
  c.fillRect(0, 0, 1024, 2048);
  for (let i = 0; i < 2200; i++) {
    const x = rnd() * 1024;
    c.strokeStyle = rnd() < 0.5 ? "#4216000d" : "#ffefbc14";
    c.lineWidth = rnd() * 1.4;
    c.beginPath();
    c.moveTo(x, 0);
    c.bezierCurveTo(x + 8 * rnd(), 800, x - 11 * rnd(), 1200, x + 2, 2048);
    c.stroke();
  }
  c.strokeStyle = "#5f2e1744";
  for (let j = 1; j < 9; j++) c.strokeRect(115 * j, 0, 1, 2048);
  // Only the wood fibres change the varnish normal. Sample before
  // painting the flowers, the bridge shade and the contact shadows.
  const mask = canvas(512, 1024);
  mask.imageSmoothingQuality = "high";
  mask.drawImage(c.canvas, 0, 0, 512, 1024);
  const fibres = mask.getImageData(0, 0, 512, 1024);
  const p = fibres.data;
  for (let i = 0; i < p.length; i += 4) {
    const grain = p[i + 1]! - (cedar ? 101 : 174);
    p[i] = 128 + 3 * grain;
    p[i + 1] = 136 - grain;
  }
  const { normalMap, relief } = engraving(mask, fibres, 0.22);
  function blossom(x: number, y: number, scale: number) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    for (let i = 0; i < 7; i++) {
      c.rotate((2 * Math.PI) / 7);
      c.strokeStyle = "#465232";
      c.lineWidth = 2;
      c.beginPath();
      c.moveTo(0, 0);
      c.quadraticCurveTo(-32, 74, 13, 108);
      c.stroke();
      for (const side of [-1, 1]) {
        c.save();
        c.translate(-9, 56);
        c.scale(side, 1);
        c.fillStyle = side < 0 ? "#466448" : "#778248";
        c.beginPath();
        c.moveTo(0, 0);
        c.quadraticCurveTo(16, 37, 41, 28);
        c.quadraticCurveTo(14, 23, 0, 0);
        c.fill();
        c.strokeStyle = "#f0c580a6";
        c.lineWidth = 0.85;
        c.beginPath();
        c.moveTo(1, 1);
        c.quadraticCurveTo(16, 28, 37, 28);
        c.stroke();
        c.restore();
      }
      c.save();
      c.translate(13, 108);
      const petal = c.createRadialGradient(0, 0, 4, 0, 0, 20);
      petal.addColorStop(0, i % 2 ? "#67221c" : "#262339");
      petal.addColorStop(0.72, i % 2 ? "#b33e2a" : "#4d658c");
      petal.addColorStop(1, i % 2 ? "#f68a50" : "#88a7ba");
      c.fillStyle = petal;
      for (let k = 0; k < 6; k++) {
        c.rotate(Math.PI / 3);
        c.beginPath();
        c.moveTo(0, 1);
        c.bezierCurveTo(-10, 12, -6, 22, 0, 18);
        c.bezierCurveTo(6, 22, 10, 12, 0, 1);
        c.fill();
        c.strokeStyle = "#542619b0";
        c.lineWidth = 0.65;
        c.stroke();
        c.strokeStyle = "#ffdf9099";
        c.beginPath();
        c.moveTo(0, 4);
        c.quadraticCurveTo(-4, 11, -2, 16);
        c.stroke();
      }
      for (let k = 0; k < 12; k++) {
        c.rotate(Math.PI / 6);
        c.fillStyle = k % 2 ? "#e9ad50" : "#ffe097";
        c.beginPath();
        c.arc(0, 4, 1.35, 0, Math.PI * 2);
        c.fill();
      }
      c.restore();
    }
    c.restore();
  }
  blossom(278, 1294, 1.36);
  blossom(137, 532, 0.72);
  blossom(153, 893, 0.65);
  blossom(611, 1649, 0.75);
  // Ambient occlusion follows the actual plan. Lay the shadows into
  // the wood finish, never into a measured field or the wire traces.
  c.save();
  c.translate(0, 2048);
  c.scale(1024 / side.at(-1)!.x, -2048 / side[1]!.y);
  const seam = (points: T.Vector2[], width: number, color: string) => {
    c.beginPath();
    for (const p of points) c.lineTo(p.x, p.y);
    c.lineWidth = width;
    c.strokeStyle = color;
    c.stroke();
  };
  const bridge = wires.map((w) => new T.Vector2(w.x, w.length));
  for (const r of [0.11, 0.066, 0.038, 0.026]) {
    seam(side, r, "#230e002b");
    seam(bridge, r * 0.42, "#1e0c002e");
  }
  for (const w of wires) {
    const a = c.createRadialGradient(w.x, w.pluck, 0.001, w.x, w.pluck, 0.012);
    a.addColorStop(0, "#1d0a00cb");
    a.addColorStop(1, "#170a0000");
    c.fillStyle = a;
    c.fillRect(w.x - 0.012, w.pluck - 0.012, 0.024, 0.024);
  }
  c.restore();
  return new T.MeshPhysicalMaterial({
    map: finishPainting(c, 16), normalMap, roughnessMap: relief,
    roughness: 1, clearcoat: 0.12, clearcoatRoughness: 0.43,
  });
}

// Guilloché around the piercing. Register both the drawing and the
// relief against the actual displaced vent, in metres rather than UVs.
function engravedBoard(width: number, length: number, ordinate: number) {
  const c = canvas(1024, 1280, 2);
  const wash = c.createLinearGradient(0, 0, 860, 1280);
  for (const [stop, tone] of [
    [0, "#efb94d"],
    [0.3, "#ffdf88"],
    [0.68, "#d59a35"],
    [0.9, "#ffe4a1"],
    [1, "#f7cd70"],
  ] as const)
    wash.addColorStop(stop, tone);
  c.fillStyle = wash;
  c.fillRect(0, 0, 1024, 1280);
  c.translate((1024 * 0.223) / width, 1280 * (1 - ordinate / length));
  c.scale(1.024 / width, 1.28 / length);
  for (const radius of [72, 75, 122, 124, 143]) {
    c.beginPath();
    c.arc(0, 0, radius, 0, 2 * Math.PI);
    c.strokeStyle = "#68381e";
    c.lineWidth = 1.6;
    c.stroke();
  }
  for (let i = 0; i < 36; i++) {
    c.rotate(Math.PI / 18);
    c.beginPath();
    c.ellipse(0, 98, 5.3, 20, i % 2 ? 0.12 : -0.12, 0, 2 * Math.PI);
    c.fillStyle = i % 2 ? "#a96822" : "#f9e3a2";
    c.fill();
    c.strokeStyle = "#7d4a1f";
    c.lineWidth = 1.3;
    c.stroke();
    c.beginPath();
    c.moveTo(0, 126);
    c.lineTo(9, 133);
    c.lineTo(0, 140);
    c.lineTo(-9, 133);
    c.closePath();
    c.stroke();
  }
  return new T.MeshStandardMaterial({ map: finishPainting(c, 16), metalness: 0.77, roughness: 0.31 });
}

// Radiance of high windows in the polished case and metal work.
function studio() {
  const w = 512,
    h = 256,
    data = new Uint16Array(4 * w * h);
  for (let j = 0; j < h; j++)
    for (let i = 0; i < w; i++) {
      const a = (i / w - 0.5) * Math.PI * 2,
        b = (j / h - 0.5) * Math.PI;
      const window = (centre: number, width: number) => {
        const u = (a - centre) / width;
        const d = Math.max(Math.abs(u), Math.abs(b - 0.33) / 0.83);
        return (1 - T.MathUtils.smoothstep(d, 0.6, 1.1)) * (1 + 0.74 * b);
      };
      const warm = 6 * window(-2.3, 0.51) + 2.4 * window(1.6, 0.31) + 0.28 * Math.max(0, -Math.sin(b));
      const cool = 4.9 * window(0.22, 0.67) + 3 * window(-0.69, 0.11);
      const k = (j * w + i) * 4;
      data[k] = T.DataUtils.toHalfFloat(0.05 + warm + 0.53 * cool);
      data[k + 1] = T.DataUtils.toHalfFloat(0.05 + 0.76 * warm + 0.86 * cool);
      data[k + 2] = T.DataUtils.toHalfFloat(0.05 + 0.47 * warm + cool);
      data[k + 3] = T.DataUtils.toHalfFloat(1);
    }
  const map = new T.DataTexture(data, w, h, T.RGBAFormat, T.HalfFloatType);
  map.mapping = T.EquirectangularReflectionMapping;
  map.colorSpace = T.LinearSRGBColorSpace;
  map.needsUpdate = true;
  return map;
}

export type CrossSection = {
  board: Int16Array;
  air: Int16Array;
  height: Float32Array;
};
function player(root: T.Group, layout: Layout) {
  const centre = 500 * 61 * layout.card.pitch_m;
  const keys = manualKeys(36, 56, 42.5, 2 * centre - 85, 9.82);
  const natural = keys.filter(key => !key.sharp);
  const rise = new T.Group();
  rise.position.set(0, -.04332, .257);
  rise.rotation.x = -Math.PI / 2;
  rise.scale.setScalar(.001);
  root.add(rise);
  let draw: ReturnType<typeof makeHandView> | undefined;
  const vector = (a: number[]) => new T.Vector3(a[0], a[1], a[2]);
  return (frame?: Playing) => {
    rise.visible = !!frame && frame.mode !== "bare";
    if (!frame || !rise.visible) return;
    if (!draw) {
      draw = makeHandView(rise);
      // The fade at the sleeve cuff has no solid shadow silhouette.
      // Keep the fingers and tendons as full Cinematic casters.
      rise.traverse(part => {
        if (part instanceof T.Mesh && part.material.transparent) part.castShadow = false;
      });
    }
    const { time, angles, fingers, palms } = frame;
    // Plane through the individual balance pin, in the coordinate
    // system of the shared hand. Raised slips start 56 mm from the nose.
    const width = 2*centre-85, pitch = width/natural.length;
    const support = (x: number, y: number) => {
      if (x < 42.5 || x >= 42.5 + width || y < 0 || y > 135) return -100;
      const key = natural[Math.floor((x-42.5)/pitch)]!;
      let i = key.key - 36;
      if (y >= 56 && y < 132) {
        const near = i + (x < key.x ? -1 : 1);
        if (keys[near]?.sharp && Math.abs(keys[near]!.x - x) < 5.15) i = near;
      }
      return keys[i]!.z - angles[i]! * (257 - y - 1000*layout.levers![i]![0]);
    };
    const arms = palms.map((palm, j) => {
      const { wrist, shoulder, guide } = armLayout(palm, j ? 1 : -1, centre);
      return armPose(vector(wrist), vector(shoulder), vector(guide));
    });
    const tips = carriage(palms, fingers, frame.travel, time);
    const poses = tips.map((tip, id) => {
      const side = id < 5 ? -1 : 1, d = id % 5;
      const palm = palms[id < 5 ? 0 : 1]!, data = fingers[id]?.data;
      return {
        ...jointPose(palm, tip, d, side, data?.slice(3,6)),
        support, active: !!data && data[7]! > 0, pressure: data?.[7] ?? 0,
        indent: 1000 * (data?.[6] ?? 0), nailBend: 0,
        deep: data?.[8] ?? 0, shallow: data?.[9] ?? 0, ligament: data?.[10] ?? 0,
      };
    });
    draw({ poses, arms }, frame.mode === "tendons");
  };
}

// Exploded section on the native solver grid. The upper relief encodes
// velocity. The lower map is piecewise constant over the pressure volumes.
// Both layers are schematic offsets from z=0. Neither drives the solve.
function section(scene: T.Scene, layout: Layout, nx: number, ny: number, colour: (code: number) => T.Color) {
  const { nodes, wires, card } = layout,
    h = card.mesh;
  const root = new T.Group();
  scene.add(root);
  root.visible = false;
  const lookup = new Int32Array(nx * ny).fill(-1);
  const vertices = new Float32Array(nodes.length * 3);
  const pos = new T.BufferAttribute(vertices, 3);
  const uv = new T.BufferAttribute(new Float32Array(nodes.length * 2), 2);
  const triangles: number[] = [];
  nodes.forEach(([x, y], k) => {
    lookup[y * nx + x] = k;
    pos.setXYZ(k, x * h, 0, -y * h);
    uv.setXY(k, (x + 0.5) / nx, (y + 0.5) / ny);
  });
  for (let y = 0; y < ny - 1; y++)
    for (let x = 0; x < nx - 1; x++) {
      const i = y * nx + x,
        a = lookup[i]!,
        b = lookup[i + 1]!,
        c = lookup[i + nx]!,
        d = lookup[i + nx + 1]!;
      if (a >= 0 && b >= 0 && c >= 0) triangles.push(a, b, c);
      if (d >= 0 && c >= 0 && b >= 0) triangles.push(b, d, c);
    }
  const plate = new T.BufferGeometry();
  plate.setAttribute("position", pos);
  plate.setAttribute("uv", uv);
  plate.setIndex(triangles);
  const floor = plate.clone();
  // Only Y moves. Keep the fixed X/Z extrema from the stored Float32 grid.
  const bounds = new T.Box3().setFromBufferAttribute(pos);
  const make = (high: boolean) => {
    const { tex, pixels } = heatMap(nx, ny);
    tex.generateMipmaps = false;
    tex.minFilter = tex.magFilter = high ? T.LinearFilter : T.NearestFilter;
    // Lighting at shallow viewing angles must not wash out the velocity scale.
    const mat = new T.MeshBasicMaterial({ map: tex, side: T.DoubleSide });
    const mesh = new T.Mesh(high ? plate : floor, mat);
    mesh.position.y = high ? boardY : cavityY;
    mesh.frustumCulled = false;
    root.add(mesh);
    return {
      mesh,
      write(codes: Int16Array) {
        for (let j = 0; j < nodes.length; j++) {
          const [x, y] = nodes[j]!,
            k = 4 * (y * nx + x),
            col = colour(codes[j]!);
          pixels[k] = col.r;
          pixels[k + 1] = col.g;
          pixels[k + 2] = col.b;
          pixels[k + 3] = 255;
        }

        tex.needsUpdate = true;
      },
    };
  };
  const top = make(true),
    bottom = make(false);
  // Render the tapered sections at the same snapped positions used by
  // Grid::reinforce. The gap between the layers exposes each section.
  const wood = layout.card.scale_ratio ? mat(0xf3c356, 0.77, 0.31) : mat(0xecaf62, 0.08, 0.42);
  for (const [y, x0, x1, width, depth] of layout.ribs) {
    const a = Math.round(x0 / h),
      b = Math.round(x1 / h);
    const shape = new T.Shape();
    shape.moveTo(a * h, 0);
    shape.lineTo(b * h, 0);
    for (let j = b; j >= a; j--)
      shape.lineTo(j * h, -depth * Math.min(1, (Math.min(j - a, b - j) * h) / 0.065));
    shape.closePath();
    const rib = new T.Mesh(new T.ExtrudeGeometry(shape, { bevelEnabled: false, depth: width }), wood);
    rib.position.set(0, 0.021, -Math.round(y / h) * h - width / 2);
    root.add(rib);
  }
  // The bridge and the rose serve as landmarks within the opened view.
  const edge = mat(0xedba65, 0.56, 0.32);
  const path = new T.CatmullRomCurve3(wires.map((w) => v(w.x, 0.041, -w.length)));
  root.add(new T.Mesh(new T.TubeGeometry(path, wires.length, 0.004, 10, false), edge));
  const rose = new T.Mesh(new T.TorusGeometry(0.06, 0.0025, 8, 72), edge);
  rose.rotation.x = -Math.PI / 2;
  rose.position.set(0.223, cavityY + 0.003, -(layout.card.vent_y ?? 0.553));
  root.add(rose);
  const poles = new T.MeshBasicMaterial({
    color: 0xecdbb9,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  for (const [x, z] of [
    [0.04, -0.02],
    [0.04, -1.39 * (layout.card.scale_ratio ?? 1)],
    [0.764, -0.02],
    [0.21, -0.9 * (layout.card.scale_ratio ?? 1)],
    [0.741, -0.165],
  ] as const) {
    const post = new T.Mesh(new T.CylinderGeometry(0.001, 0.001, boardY - cavityY, 6), poles);
    post.position.set(x, (boardY + cavityY) / 2, z);
    root.add(post);
  }
  return {
    root,
    upper: top.mesh,
    lower: bottom.mesh,
    paint(data: CrossSection) {
      let minY = Infinity,
        maxY = -Infinity;
      for (let j = 0, i = 1; i < vertices.length; j++, i += 3) {
        vertices[i] = data.height[j]!;
        const y = vertices[i]!;
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
      }
      pos.needsUpdate = true;
      bounds.min.y = minY;
      bounds.max.y = maxY;
      const sphere = (plate.boundingSphere ??= new T.Sphere());
      const center = bounds.getCenter(sphere.center);
      // Match Three's distanceToSquared order for the exact picking radius.
      let radiusSq = 0;
      for (let i = 0; i < vertices.length; i += 3) {
        const dx = center.x - vertices[i]!,
          dy = center.y - vertices[i + 1]!,
          dz = center.z - vertices[i + 2]!;
        radiusSq = Math.max(radiusSq, dx * dx + dy * dy + dz * dz);
      }
      sphere.radius = Math.sqrt(radiusSq);
      if (Number.isNaN(sphere.radius)) plate.computeBoundingSphere(); // Preserve Three's diagnostic.
      top.write(data.board);
      bottom.write(data.air);
    },
  };
}

// At the bench the treble wires are a fraction of a display pixel wide.
// Integrate the projected cylinder across a pixel. The two symmetric
// shoulders and the plateau have area 2r even on unresolved wires.
// Curvature and depth come from the front semicircle. Only the filter support
// reaches past the physical radius. No second mesh for a sounding wire.
function stringBank(root: T.Group, wires: Wire[], height: number, metal: boolean) {
  const sections = 11,
    spans = 3,
    count = wires.length * spans * 2 * sections;
  const geometry = new T.BufferGeometry();
  const stream = (name: string, size: number) => {
    const a = new T.BufferAttribute(new Float32Array(count * size), size).setUsage(T.DynamicDrawUsage);
    geometry.setAttribute(name, a);
    return a;
  };
  const position = stream("position", 3),
    normal = stream("normal", 3),
    colour = stream("color", 4);
  const uv = new T.BufferAttribute(new Float32Array(count * 2), 2);
  const faces: number[] = [];
  const emission = new Uint8Array(wires.length * 8);
  const glow = new T.DataTexture(emission, 2, wires.length);
  glow.needsUpdate = true;
  const material = new T.MeshStandardMaterial({
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    roughness: 0.43,
    metalness: 0.55,
    emissive: 0xffffff,
    emissiveIntensity: 15,
    emissiveMap: glow,
  });
  // The studio blends light first and applies its film curve afterwards, so
  // a glowing wire thinner than a pixel still reads as a bright line. WebGL
  // applies the curve first and blends the result: only the covered sliver of
  // the glow was left. Widen the coverage by the light it carries. A silent
  // wire keeps its own coverage exactly.
  const direct = material.clone();
  direct.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace("#include <opaque_fragment>", `#include <opaque_fragment>
      float wireGlow = max( totalEmissiveRadiance.r, max( totalEmissiveRadiance.g, totalEmissiveRadiance.b ) );
      gl_FragColor.a = 1.0 - ( 1.0 - gl_FragColor.a ) / ( 1.0 + gl_FragColor.a * wireGlow );`);
  };
  const bank = wires.map((w, i) => {
    const y = height + w.diameter / 2;
    const points = [
      v(w.x, 0.009, pinAt(i)),
      v(w.x, y, 0),
      v(w.x, y, -w.length),
      v(w.x, 0.006, -w.length - 0.072),
    ];
    const ink = new T.Color(w.key >= 60 ? 0xff9e33 : 0x1bdbc0);
    emission[i * 8 + 3] = emission[i * 8 + 7] = 255;
    for (let j = 0; j < spans; j++) {
      const base = (i * spans + j) * sections * 2;
      // Nearest sampling: the active span and both silent tails share a row.
      for (let k = 0; k < 2 * sections; k++)
        uv.setXY(base + k, j === 1 ? 0.75 : 0.25, (i + 0.5) / wires.length);
      for (let k = base; k < base + sections - 1; k++) {
        const next = k + sections;
        faces.push(k, k + 1, next, next, k + 1, next + 1);
      }
    }
    return {
      points,
      ink,
      last: 0,
      radius: w.diameter / 2,
      tone: new T.Color(metal || w.brass ? 0x915821 : 0x60717c),
    };
  });
  geometry.setAttribute("uv", uv);
  geometry.setIndex(faces);
  const mesh = new T.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.visible = false;
  root.add(mesh);
  const axis = v(0, 0, 0),
    across = axis.clone(),
    front = axis.clone(),
    eye = axis.clone();
  // Three's two passes for packed XYZ without morph targets. Read the stored
  // Float32 values so sorting and picking see the same bounds as the renderer.
  function updateWireBounds() {
    const vertices = position.array;
    let minX = Infinity, minY = Infinity, minZ = Infinity,
      maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < vertices.length; i += 3) {
      const x = vertices[i]!, y = vertices[i + 1]!, z = vertices[i + 2]!;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      minZ = Math.min(minZ, z);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      maxZ = Math.max(maxZ, z);
    }
    const sphere = (geometry.boundingSphere ??= new T.Sphere());
    const center = sphere.center;
    if (vertices.length === 0) center.set(0, 0, 0);
    else center.set((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5);
    let radiusSq = 0;
    for (let i = 0; i < vertices.length; i += 3) {
      const dx = center.x - vertices[i]!,
        dy = center.y - vertices[i + 1]!,
        dz = center.z - vertices[i + 2]!;
      radiusSq = Math.max(radiusSq, dx * dx + dy * dy + dz * dz);
    }
    sphere.radius = Math.sqrt(radiusSq);
    if (Number.isNaN(sphere.radius)) geometry.computeBoundingSphere(); // Preserve Three's diagnostic.
  }
  let revision = -1;
  return (
    camera: T.PerspectiveCamera,
    pixels: number,
    rev: number,
    hidden: boolean,
    levels: Uint8Array,
    start: number,
  ) => {
    mesh.visible = !hidden;
    if (hidden) return;
    mesh.material = camera.coordinateSystem === T.WebGPUCoordinateSystem ? material : direct;
    const footprint = Math.tan(T.MathUtils.degToRad(camera.fov / 2)) / pixels;
    let index = 0,
      changed = false;
    for (let i = 0; i < bank.length; i++) {
      const wire = bank[i]!;
      const { points, ink, radius, tone } = wire;
      const intensity = start < 0 ? 0 : levels[start + bank.length + i]!;
      if (wire.last !== intensity) {
        wire.last = intensity;
        emission[8 * i + 4] = Math.round(ink.r * intensity);
        emission[8 * i + 5] = Math.round(ink.g * intensity);
        emission[8 * i + 6] = Math.round(ink.b * intensity);
        changed = true;
      }
      if (rev === revision) continue;
      for (let j = 0; j < spans; j++) {
        const a = points[j]!,
          b = points[j + 1]!;
        axis.subVectors(b, a).normalize();
        across.crossVectors(axis, eye.subVectors(camera.position, a)).normalize();
        front.crossVectors(across, axis);
        for (const point of [a, b]) {
          const t = Math.max(1e-8, -eye.copy(point).applyMatrix4(camera.matrixWorldInverse).z * footprint);
          // When the two edges are unresolved, taper across the full
          // footprint instead of leaving a subpixel step at each edge.
          const edge = radius + 2.1 * t,
            inner = Math.max(0.18 * t, radius - 2.1 * t),
            opacity = Math.min(1, (2 * radius) / (edge + inner));
          for (let k = 0; k < sections; k++, index++) {
            const u = k - 5, shoulder = Math.max(0, Math.abs(u) - 2) / 3;
            const x = shoulder > 0 ? Math.sign(u) * (inner + shoulder * (edge - inner)) : inner * u / 2;
            const nx = T.MathUtils.clamp(x / edge, -1, 1) * Math.sqrt(opacity),
              nz = Math.sqrt(1 - nx * nx);
            const depth = radius * nz;
            position.setXYZ(
              index,
              point.x + across.x * x + front.x * depth,
              point.y + across.y * x + front.y * depth,
              point.z + across.z * x + front.z * depth,
            );
            normal.setXYZ(
              index,
              front.x * nz + across.x * nx,
              front.y * nz + across.y * nx,
              front.z * nz + across.z * nx,
            );
            const coverage = 1 - shoulder * shoulder * (3 - 2 * shoulder);
            colour.setXYZW(index, tone.r, tone.g, tone.b, opacity * coverage);
          }
        }
      }
    }
    if (changed) glow.needsUpdate = true;
    if (revision !== rev) {
      position.needsUpdate = normal.needsUpdate = colour.needsUpdate = true;
      updateWireBounds();
      revision = rev;
    }
  };
}
const pinAt = (i: number) => 0.027 + 0.015 * (i % 4);

function build(scene: T.Scene, layout: Layout, floor: T.Group) {
  const metal = !!layout.card.scale_ratio;
  const { wires, card } = layout,
    ranks = card.ranks;
  const keyCount = wires.length / ranks;
  const root = new T.Group();
  scene.add(root);
  const jade = new T.MeshPhysicalMaterial({
      color: 0x102729,
      metalness: 0.1,
      roughness: 0.54,
      specularIntensity: 0.38,
      clearcoat: 0.19,
      clearcoatRoughness: 0.33,
    }),
    shade = mat(0x101017),
    gold = mat(0xf8c376, 0.72, 0.23),
    band = mat(0xeeba62, 0.65, 0.5),
    oldGold = mat(0x9e642b, 0.28),
    ivory = mat(0xffecbf),
    dark = mat(0x241915, 0.02, 0.29),
    maple = mat(0x995532),
    satin = mat(0x4f2316),
    ebony = mat(0x11181a, 0.04, 0.34),
    red = mat(0x932928),
    steel = mat(0xbfc5bc, 0.39);
  if (metal) {
    const finishes: [T.MeshStandardMaterial, number, number][] = [
      [jade, 0xca8421, 0.21],
      [shade, 0x734415, 0.52],
      [red, 0x884412, 0.29],
      [maple, 0xc98a33, 0.37],
      [ivory, 0xffdf82, 0.18],
      [dark, 0x301705, 0.3],
      [satin, 0x875619, 0.52],
      [ebony, 0x735022, 0.24],
      [steel, 0xffdb77, 0.19],
    ];
    for (const [m, hue, rough] of finishes) {
      m.color.setHex(hue);
      m.metalness = 0.81;
      m.roughness = rough;
    }
  }
  const groups = new Map<T.Material, T.BufferGeometry[]>();
  function piece(g: T.BufferGeometry, m: T.Material, x: number, y: number, z: number, rot = 0) {
    const parts = groups.get(m) ?? [];
    // Keep the shared vertices on the turned work.
    // Only the flat, unindexed extrusions need a sequential index for merging.
    if (!g.index) g.setIndex(Array.from({ length: g.attributes.position!.count }, (_, i) => i));
    parts.push(g.rotateY(rot).translate(x, y, z));
    groups.set(m, parts);
  }
  function box(m: T.Material, x: number, y: number, z: number, w: number, h: number, d: number, rot = 0) {
    piece(new T.BoxGeometry(w, h, d), m, x, y, z, rot);
  }
  const cyl = (m: T.Material, x: number, y: number, z: number, r: number, h: number, r2 = r) =>
    piece(new T.CylinderGeometry(r, r2, h, 24), m, x, y, z);
  const width = (keyCount + 5) * card.pitch_m,
    margin = card.tail_margin_m;
  const high = wires[wires.length - 1]!,
    low = wires[0]!;
  const overhang = card.overhang_m ?? 0.262;
  const side: T.Vector2[] = [new T.Vector2(0, -overhang), new T.Vector2(0, low.length + margin)];
  for (let i = 0; i < wires.length; i += ranks)
    side.push(new T.Vector2(wires[i]!.x, wires[i]!.length + margin));
  side.push(new T.Vector2(width, high.length + margin), new T.Vector2(width, -overhang));
  // The key rail closes the front of the floor. Stop the bottom board
  // against its inner face, leaving no shared face across the keyboard.
  const railBack = overhang - 0.016;
  const floorShape = new T.Shape(side.map((p) => new T.Vector2(p.x, Math.max(p.y, -railBack))));
  function slab(shape: T.Shape, top: number, h: number, m: T.Material) {
    piece(
      new T.ExtrudeGeometry(shape, { depth: h, bevelEnabled: false }).rotateX(-Math.PI / 2),
      m,
      0,
      top - h,
      0,
    );
  }
  // The case is closed above the floor board: the room's light comes in
  // through the rose alone. Straight below it, a disc of radius r at the
  // height d takes up r²/(r²+d²) of the sky. WebGL's ambient light knows
  // no walls, so the opening looked grey there instead of deep.
  const depth = 0.111, open = 0.06 ** 2 / (0.06 ** 2 + depth ** 2);
  const sky = new T.DataTexture(new Uint8Array([255 * open, 255 * open, 255 * open, 255]), 1, 1);
  sky.needsUpdate = true;
  shade.aoMap = sky;
  slab(floorShape, -depth, 0.019, shade);
  const outline = new T.Shape(side.map((p) => new T.Vector2(p.x, Math.max(0, p.y))));
  // Solver cells cover the full planform. Only the cabinet has a pierced rose.
  const fieldBoard = new T.ShapeGeometry(outline).rotateX(-Math.PI / 2);
  const rx = 0.223,
    rz = -(card.vent_y ?? 0.553);
  const hole = new T.Path();
  hole.absarc(rx, -rz, 0.06, 0, Math.PI * 2, false);
  outline.holes.push(hole);
  const board = new T.ShapeGeometry(outline, 96);
  piece(
    new T.CylinderGeometry(0.06, 0.06, card.board_h_m, 192, 1, true).scale(-1, 1, 1),
    satin,
    rx,
    -card.board_h_m / 2,
    rz,
  );
  const uv = board.getAttribute("uv");
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / width, uv.getY(i) / (low.length + margin));
  const skins: T.MeshPhysicalMaterial[] = [];
  const finish = (wood: string) => {
    const cedar = wood.startsWith("cedar");
    return (skins[Number(cedar)] ??= grain(cedar, side, wires));
  };
  const varnish = metal
    ? engravedBoard(width, low.length + margin, card.vent_y!)
    : finish(layout.wood);
  const plate: T.Mesh = new T.Mesh(board.rotateX(-Math.PI / 2), varnish);
  plate.receiveShadow = true;
  root.add(plate);
  // Map solver sites to texel centres. Stretching the decorative UVs
  // over the field shifts the probe by up to half a cell at each rim.
  const nx = Math.max(...layout.nodes.map(([x]) => x)) + 2,
    ny = Math.max(...layout.nodes.map(([, y]) => y)) + 2;
  const fieldUV = fieldBoard.getAttribute("uv");
  const positions = fieldBoard.getAttribute("position");
  for (let i = 0; i < positions.count; i++) {
    fieldUV.setXY(i, (positions.getX(i) / card.mesh + 0.5) / nx, (0.5 - positions.getZ(i) / card.mesh) / ny);
  }
  const { tex: heat, pixels } = heatMap(nx, ny);
  const cavity = new T.DataTexture(heat.image.data, nx, ny);
  cavity.colorSpace = T.SRGBColorSpace;
  const fieldMat = new T.MeshBasicMaterial({ map: heat });
  const ramps = [0x092027, 0x0d6670, 0x2cc9af, 0xffd16e, 0xff6c37, 0xfff4d8].map((x) => new T.Color(x));
  const colours = Array.from({ length: 256 }, (_, j) => {
    const f = j / 51,
      i = Math.min(4, Math.floor(f));
    return ramps[i]!.clone()
      .lerp(ramps[i + 1]!, f - i)
      .convertLinearToSRGB()
      .multiplyScalar(255);
  });
  const showLid = decoration(root, side, width, card, jade);

  // Keywell, liners, nameboard, wrest plank and nut.
  const mid = width / 2;
  box(satin, mid, -0.034, 0.057, width, 0.075, 0.114);
  box(maple, mid, 0.0045, 0.049, width - 0.022, 0.002, 0.09);
  piece(new RoundedBoxGeometry(width - 0.02, 0.08, 0.026, 3, 0.0028), jade, mid, 0.012, 0.104);
  for (const y of [0.05, 0.044, -0.026])
    piece(new RoundedBoxGeometry(width - 0.02, 0.002, 0.004, 2, 0.00065), band, mid, y, 0.119);
  root.add(nameplate(mid, metal));
  // The speaking span sits level on the nut and bridge crowns.
  const h = card.bridge_height_m;
  box(ebony, mid, h / 2, 0, width - 0.024, h, 0.008);
  box(red, mid, -0.035, 0.119, width - 0.079, 0.015, 0.004);
  piece(new RoundedBoxGeometry(width - 0.018, 0.0575, 0.016, 3, 0.002), jade, mid, -0.10125, railBack + 0.008);
  for (const y of [-0.121, -0.081, -0.075])
    piece(new RoundedBoxGeometry(width - 0.02, 0.002, 0.0025, 2, 0.00065), band, mid, y, overhang + 0.00125);
  for (const x of [0.023, width - 0.023]) {
    piece(new RoundedBoxGeometry(0.036, 0.116, 0.149, 3, 0.003), jade, x, -0.052, 0.186);
    piece(new RoundedBoxGeometry(0.038, 0.003, 0.15, 2, 0.001), gold, x, 0.0075, 0.186);
    piece(new RoundedBoxGeometry(0.032, 0.006, 0.146, 3, 0.0025), satin, x, 0.012, 0.186);
  }
  const sharp = (i: number) => [1, 3, 6, 8, 10].includes(i % 12);
  const step = (width - 0.085) / wires.filter((w, i) => i % ranks === 0 && !sharp(w.key)).length;
  const keys: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = [];
  // Each natural has a full head and a tail mortised around its neighbours.
  // Build in key-local coordinates with the balance pin as rotation centre.
  const balance = (wire: Wire) => wire.pivot ?? card.pivot_to_nut_m ?? 0.142;
  const resting = [0, 1, 2, 3, 4].map((kind) => {
    const black = kind === 4;
    const pivot = balance(wires.find(w => sharp(w.key) === black)!);
    const half = step / 2 - 0.00085;
    const l = -half + (kind & 1 ? 0.0056 : 0),
      r = half - (kind & 2 ? 0.0056 : 0);
    const shape = new T.Shape();
    shape.moveTo(l, pivot - 0.122);
    shape.lineTo(r, pivot - 0.122);
    if (kind & 2) {
      shape.lineTo(r, pivot - 0.204);
      shape.lineTo(half, pivot - 0.204);
    }
    const nose = pivot - 0.257;
    shape.lineTo(half, nose + 0.001);
    shape.quadraticCurveTo(half, nose, half - 0.001, nose);
    shape.lineTo(-half + 0.001, nose);
    shape.quadraticCurveTo(-half, nose, -half, nose + 0.001);
    if (kind & 1) {
      shape.lineTo(-half, pivot - 0.204);
      shape.lineTo(l, pivot - 0.204);
    }
    shape.closePath();
    // A separately rounded slip over a dark key stock. Keep the top,
    // front, travel and balance point identical to the one-piece key.
    const slip = (w: number, h: number, d: number, y: number, r: number, tint: number) => {
      const g = new RoundedBoxGeometry(w, h, d, 3, r).translate(0, y, 0.163 - pivot);
      const colors = new Float32Array(g.attributes.position!.count * 3);
      const color = new T.Color(tint);
      for (let i = 0; i < colors.length; i += 3) color.toArray(colors, i);
      g.setAttribute("color", new T.BufferAttribute(colors, 3));
      return g;
    };
    const profile = black
      ? mergeGeometries([
          slip(0.0096, 0.0216, 0.075, 0.0048, 0.00085, metal ? 0xa07a49 : 0x523828),
          slip(0.0103, 0.0044, 0.076, 0.0178, 0.0011, 0xffffff),
        ])
      : new T.ExtrudeGeometry(shape, {
          depth: 0.019,
          curveSegments: 5,
          bevelSize: 0.00034,
          bevelThickness: 0.00068,
          bevelSegments: 4,
        })
          .rotateX(-Math.PI / 2)
          .translate(0, -0.0095, 0);
    const material = black ? ivory.clone() : ebony;
    if (black) material.vertexColors = true;
    const bank = new T.InstancedMesh(profile, material, keyCount);
    bank.castShadow = bank.receiveShadow = true;
    bank.frustumCulled = false;
    bank.instanceMatrix.setUsage(T.DynamicDrawUsage);
    bank.count = 0;
    root.add(bank);
    return bank;
  });
  let cursor = 0.0425;
  for (let i = 0; i < keyCount; i++) {
    const black = sharp(wires[i * ranks]!.key);
    const x = cursor + (black ? 0 : step / 2);
    if (!black) cursor += step;
    const bank =
      resting[
        black
          ? 4
          : Number(i > 0 && sharp(wires[(i - 1) * ranks]!.key)) +
            2 * Number(i + 1 < keyCount && sharp(wires[(i + 1) * ranks]!.key))
      ]!;
    const mesh = new T.Mesh(bank.geometry, bank.material.clone());
    mesh.position.set(x, -0.0535, balance(wires[i * ranks]!));
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.userData.bank = bank;
    mesh.updateMatrix();
    mesh.visible = false;
    bank.setMatrixAt(bank.count++, mesh.matrix);
    keys.push(mesh);
    root.add(mesh);
  }
  for (const bank of resting) bank.visible = bank.count > 0;
  // The gilded rose and its two concentric filigree rings.
  cyl(dark, rx, -0.1105, rz, 0.08, 0.001);
  for (const r of [0.067, 0.062, 0.053, 0.023, 0.011])
    piece(new T.TorusGeometry(r, 0.0018, 12, 192).rotateX(-Math.PI / 2), gold, rx, 0.002, rz);
  // Bend round wire along each loop. Flattening a torus also pinched
  // its cross section at the sides, breaking the reflected highlight.
  const loop = new T.CatmullRomCurve3(
    new T.EllipseCurve(0, 0, 0.00672, 0.021)
      .getPoints(48)
      .slice(0, -1)
      .map((p) => v(p.x, 0, p.y)),
    true,
  );
  const filigree = new T.TubeGeometry(loop, 96, 0.00084, 10, true);
  for (let j = 0; j < 18; j++) {
    const a = (j * Math.PI) / 9;
    piece(filigree.clone(), gold, rx + Math.sin(a) * 0.033, 0.0028, rz + Math.cos(a) * 0.033, a);
  }
  const spine = wires.map((w) => new T.Vector2(w.x, w.length));
  const b = card.bridge_width_m / 2;
  // Seat the crown between the cheeks, keeping the underside open.
  for (const sign of [-1, 1]) {
    const cheek: [number, number][] = [
      [sign * b, 0],
      [sign * b, h * 0.72],
      [sign * 0.002, h - 0.001],
    ];
    piece(moulding(spine, sign < 0 ? cheek : cheek.reverse()), maple, 0, 0, 0);
  }
  piece(
    moulding(spine, [
      [-0.002, h - 0.001],
      [-0.001, h],
      [0.001, h],
      [0.002, h - 0.001],
    ]),
    dark,
    0,
    0,
    0,
  );
  const strings = stringBank(root, wires, h, metal);

  // Illustrative hardwood tongue, brass pivot, tongue spring and cloth flag.
  // Merge the coloured details per follower so each travels as one unit.
  const jackMat = new T.MeshStandardMaterial({
    vertexColors: true,
    roughness: metal ? 0.27 : 0.42,
    metalness: metal ? 0.76 : 0,
  });
  const jackBody = (face: number) => {
    const carved: T.BufferGeometry[] = [];
    function carve(g: T.BufferGeometry, x: number, y: number, z: number, ink: number) {
      const a = g.index ? g.toNonIndexed() : g;
      a.translate(face * x, y, z);
      const count = a.attributes.position!.count;
      const rgb = new T.Color(ink);
      if (metal) rgb.lerp(new T.Color(0xfbb946), 0.56);
      const colour = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) rgb.toArray(colour, 3 * i);
      a.setAttribute("color", new T.BufferAttribute(colour, 3));
      carved.push(a);
    }
    // Leave a shoulder on either side of the full-width gold leaf.
    const stock = Math.max(0.006, card.leaf_width_m + 0.0008);
    carve(new RoundedBoxGeometry(0.0033, 0.027, stock, 2, 0.00032), 0, -0.005, 0, 0x673619);
    for (const z of [-0.0024, 0.0024])
      carve(new T.BoxGeometry(0.0028, 0.01, 0.001), 0.0001, 0.004, z, 0xb5754a);
    carve(new T.BoxGeometry(0.0025, 0.008, 0.0037), 0.00052, 0.0025, 0, 0xe2a56e);
    carve(
      new T.CylinderGeometry(0.00058, 0.00058, stock + 0.00025, 20).rotateX(Math.PI / 2),
      0.0002,
      0.0032,
      0,
      0xf0c780,
    );
    carve(
      new T.BoxGeometry(card.leaf_length_m, card.leaf_thickness_m, card.leaf_width_m),
      card.leaf_length_m / 2,
      -card.leaf_thickness_m / 2,
      0,
      0xf8e0ba,
    );
    carve(new T.BoxGeometry(0.007, 0.0044, 0.0012), 0.0031, 0.0046, -0.0026, 0x72201b);
    carve(new T.BoxGeometry(0.003, 0.0011, 0.00135), 0.0055, 0.0021, -0.0026, 0x2b2420);
    carve(new T.BoxGeometry(0.00032, 0.013, 0.00042), -0.00177, 0.001, 0, 0xeab353);
    return mergeGeometries(carved);
  };
  // Two draws for all moving followers. Their stroke only changes the
  // vertical translation. Never rebuild the carving or resend it per key.
  const jacks = [1, -1].map((face) => {
    const bank = new T.InstancedMesh(jackBody(face), jackMat, keyCount);
    bank.instanceMatrix.setUsage(T.DynamicDrawUsage);
    bank.frustumCulled = false;
    root.add(bank);
    return bank;
  });
  // Recess the steel square into a turned brass shoulder. Terminating
  // the shaft below the crown avoids the old intersecting flat caps.
  const tuningPin = new T.LatheGeometry([
    new T.Vector2(0.0024, 0.0055), new T.Vector2(0.0024, 0.021),
    new T.Vector2(0.0023, 0.0214), new T.Vector2(0.00195, 0.0218),
    new T.Vector2(0.00155, 0.022), new T.Vector2(0, 0.022),
  ], 32);
  const head = new RoundedBoxGeometry(0.003, 0.0045, 0.004, 1, 0.00034);
  for (const [i, w] of wires.entries()) {
    const pin = pinAt(i);
    const zEnd = -w.length - 0.072;
    piece(tuningPin.clone(), gold, w.x, 0, pin);
    piece(head.clone(), steel, w.x, 0.02425, pin, (i * 2.4) % Math.PI);
    cyl(oldGold, w.x, 0.006, zEnd, 0.0016, 0.012);
    cyl(gold, w.x, h - 0.001, -w.length, 0.0012, 0.009);

    const jack = jacks[i % ranks]!;
    jack.setMatrixAt(
      Math.floor(i / ranks),
      new T.Matrix4().makeTranslation(
        w.x + (i % ranks ? 1 : -1) * (card.leaf_length_m - w.overlap),
        h - w.clearance,
        -w.pluck,
      ),
    );
  }
  for (const [m, parts] of groups) {
    const mesh = new T.Mesh(mergeGeometries(parts), m);
    mesh.castShadow = m !== steel && m !== gold && m !== band;
    mesh.receiveShadow = true;
    root.add(mesh);
  }

  const signed = Array.from({ length: 255 }, (_, i) => {
    const base = new T.Color(0x0b1927);
    return base
      .lerp(new T.Color(i < 127 ? 0x26bafe : 0xff7021), Math.abs(i - 127) / 127)
      .lerp(new T.Color(0xfff8d1), Math.max(0, (Math.abs(i - 127) - 94) / 33))
      .convertLinearToSRGB()
      .multiplyScalar(255);
  });
  const pickColour = (value: number) => (value >= 0 ? colours[value]! : signed[-value - 1]!);
  // Clamp each mapCells colour once. Both word views use native byte order,
  // so copying a word preserves the RGBA bytes shared by heat and cavity.
  const paletteBytes = new Uint8ClampedArray(511 * 4);
  for (let code = -255; code <= 255; code++) {
    const col = pickColour(code);
    const k = 4 * (code + 255);
    paletteBytes[k] = col.r;
    paletteBytes[k + 1] = col.g;
    paletteBytes[k + 2] = col.b;
    paletteBytes[k + 3] = 255;
  }
  const fieldPalette = new Uint32Array(paletteBytes.buffer);
  const fieldPixels = new Uint32Array(pixels.buffer);
  const cut = section(scene, layout, nx, ny, pickColour);
  const paintPlayer = layout.levers ? player(root, layout) : undefined;
  function frame(
    take: Layout,
    table: Uint8Array,
    offset: number,
    view: View,
    fieldCodes: Int16Array,
    split?: CrossSection,
    motion: "score" | "manual" = "score",
    posture?: Playing,
  ) {
    root.visible = !split;
    cut.root.visible = !!split;
    if (split) {
      floor.visible = false;
      cut.paint(split);
      return;
    }
    const n = wires.length;
    paintPlayer?.(posture);
    const read = (j: number) => (offset < 0 ? 0 : table[offset + j]!);
    const field = view === "field" || view === "air";
    plate.geometry = field ? fieldBoard : board;
    fieldMat.map = view === "air" ? cavity : heat;
    plate.material = field ? fieldMat : metal ? varnish : finish(take.wood);
    showLid(view === "case");
    floor.visible = !field && view !== "bridge";
    let moved = false,
      keyboardDirty = false;
    for (let i = 0; i < keyCount; i++) {
      let energy = 0;
      // The latest score includes the rail allowance in its jack range.
      // Live travel is normalized per jack. The worklet identifies the
      // row struck most recently so a returning jack cannot mask a repeat.
      const row = motion === "manual" ? read(2 * n + i) : 0;
      const dip = read(i * ranks + row);
      for (let j = i * ranks; j < (i + 1) * ranks; j++) {
        const a = read(n + j) / 255;
        energy += a * a;

        const follower = jacks[j % ranks]!.instanceMatrix.array;
        const wire = take.wires[j]!;
        const travel = read(j);
        const lift = motion === "manual" ? wire.lift : take.jackRange_m ?? card.travel_m;
        const floor = motion === "manual" ? 0 : take.jackOrigin_m ?? 0;
        const height = Math.fround(h - wire.clearance + floor + ((lift - floor) * travel) / 255);
        if (follower[16 * i + 13] !== height) {
          follower[16 * i + 13] = height;
          moved = true;
        }
      }
      const key = keys[i]!;
      const back = wires[i * ranks]!;
      const angle = posture?.angles[i] ?? Math.atan2((card.travel_m * dip) / 255, balance(back) + back.pluck);
      const lit = energy > 0 || angle !== 0;
      if (lit !== key.visible) {
        keyboardDirty = true;
        key.visible = lit;
        if (lit) key.material.emissive.setHex(wires[i * ranks]!.key >= 60 ? 0xff871e : 0x0ec6ac);
        else {
          key.rotation.x = 0;
          key.updateMatrix();
        }
      }
      if (!lit) continue;
      key.rotation.x = angle;
      key.material.emissiveIntensity = 2.5 * Math.sqrt(energy);
    }
    if (keyboardDirty) {
      for (const bank of resting) bank.count = 0;
      for (const key of keys) {
        if (key.visible) continue;
        const bank: T.InstancedMesh = key.userData.bank;
        // Each resting key already has its matrix from construction or its last release.
        bank.setMatrixAt(bank.count++, key.matrix);
      }
      for (const bank of resting) {
        bank.visible = bank.count > 0;
        bank.instanceMatrix.needsUpdate = true;
      }
    }
    if (moved) for (const bank of jacks) bank.instanceMatrix.needsUpdate = true;
    if (field) {
      for (let j = 0; j < layout.nodes.length; j++) {
        const [x, y] = layout.nodes[j]!;
        fieldPixels[y * nx + x] = fieldPalette[fieldCodes[j]! + 255]!;
      }

      fieldMat.map.needsUpdate = true;
    }
  }
  return { root, frame, strings, mid, keys, plate, cut };
}

// A section at the point of contact. The wire centre in this local view
// follows the sampled displacement with a radius offset so its lower
// surface just touches the leaf. The longitudinal extent is illustrative.
export type ActionFrame = {
  travel: number;
  lift: number;
  side: number;
  bend: number;
  load: number;
  wire: Wire;
  returning: boolean;
  turn?: number;
  station: number;
  sample: number;
  id: number;
};
function microscope(scene: T.Scene, {card, action}: Layout) {
  const root = new T.Group(),
    carrier = new T.Group();
  root.visible = false;
  root.add(carrier);
  // Local millimetres. The magnification is identical on all three axes.
  root.scale.setScalar(0.092);
  scene.add(root);
  const brass = mat(0xe6a347, 0.52, 0.29),
    ebony = mat(0x251617, 0, 0.5);
  const metal = !!card.scale_ratio;
  const maple = metal ? mat(0xd89838, 0.74, 0.31) : mat(0x87421f, 0, 0.4);
  const c = canvas(256, 768);
  c.fillStyle = "#f4c491";
  c.fillRect(0, 0, 256, 768);
  for (let i = 0; i < 400; i++) {
    const pos = (71 * i) % 256;
    c.strokeStyle = i % 3 ? "#58301b19" : "#ffffff0d";
    c.beginPath();
    c.moveTo(pos, 0);
    c.bezierCurveTo(pos + 6, 260, pos - 7, 391, pos + 4, 768);
    c.stroke();
  }
  if (!metal) maple.map = finishPainting(c);
  else {
    ebony.color.setHex(0x7b4618);
    ebony.metalness = 0.75;
  }
  const part = (g: T.BufferGeometry, m: T.Material, x: number, y: number, z: number, parent = carrier) => {
    const mesh = new T.Mesh(g, m);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.position.set(x, y, z);
    parent.add(mesh);
    return mesh;
  };
  const block = (x: number, y: number, z: number, w: number, h: number, d: number, m: T.Material) =>
    part(new RoundedBoxGeometry(w, h, d, 3, Math.min(w, h, d) * 0.09), m, x, y, z);
  const rod = (r: number, len: number) => new T.CylinderGeometry(r, r, len, 64).rotateX(Math.PI / 2);
  const tongue = new T.Group();
  const rise = action ? 1000 * action.hinge[0]! : 0;
  if (action) {
    // At zero angle the lower face of the quill is one rise above
    // the pin. The cheeks flank the slot, leaving the tongue free.
    const [heel, head, width, depth] = action.stock.map(x => x * 1000) as [number, number, number, number];
    const stock = new RoundedBoxGeometry(width, heel+head, depth, 5, .15);
    part(stock, maple, -width/2, (head-heel)/2, 0, tongue);
    for (const sign of [-1, 1]) {
      block(-width/2, -6.3, sign*(depth/2+.44), width+1.2, 19, .7, maple);
    }
    part(rod(.39, depth+2), brass, 0, -rise, 0);
    block(-width/2, -17.8, 0, width+1.2, 4, depth+1.58, maple);
  } else {
  block(-2.12, -4.84, 0, 3.22, 12.4, 4.62, maple);
  block(-0.37, -1.81, 0, 1.18, 5.6, 1.85, maple);
  block(-0.57, -0.18, 0, 1.53, 0.5, 1.75, ebony);
  for (const z of [-2, 2]) block(-1.65, -1.12, z, 2.77, 5.67, 0.64, maple);
  part(rod(0.39, 4.93), brass, -1.09, -1.77, 0);
  part(rod(0.232, 5), ebony, -1.09, -1.77, 0);
  part(rod(0.155, 5.05), brass, -1.09, -1.77, 0);
  block(-3.96, -3.05, 0, 0.18, 10, 0.56, brass);
  }
  carrier.add(tongue);
  const cloth = mat(0x661422, 0, 0.94);
  // The damper mount seats on the stock. Its back used to coincide
  // with the stock for over a millimetre below the shoulder.
  block(-2.05, 2.49, -1.64, 2.31, 2.31, 1.24, maple);
  block(-2.05, 1.78, -1.56, 2.5, 0.32, 1.71, brass);
  if (!action) {
  for (const x of [-2.66, -0.75]) {
    block(x, -2.1, 2.325, 0.062, 5.38, 0.042, brass);
  }
  block(-1.64, -4.42, 2.34, 1.94, 0.071, 0.025, brass);
  block(-1.64, 0.14, 2.34, 1.94, 0.071, 0.025, brass);
  }
  // Butt the end of the felt against the pad at x = 3.67 mm. Both
  // broad faces used to be drawn twice across the last 0.83 mm.
  const flag = block(0.035, 2.94, -1.64, 7.27, 2.02, 1.63, cloth);
  const pad = block(5.29, 2.65, -1.64, 3.24, 1.52, 1.63, ebony);
  const wireMat = mat(0xc2e4e3, 0.65, 0.21);
  const thread = part(rod(0.5, 11), wireMat, 0, 0, 0, root);
  const bore = part(rod(0.38, 0.02), brass, 0, 0, 5.508, root);
  // The supported part is the small-slope cubic at the measured
  // contact. The short free overhang continues along the tangent.
  const count = 36;
  const quill = metal ? mat(0xffd973, 0.72, 0.23) : mat(0xffe7ae, 0.09, 0.33);
  const leaf = part(new T.BoxGeometry(1, 1, 1, count, 1, 1), quill, 0, 0, 0, tongue);
  const pos = leaf.geometry.getAttribute("position");
  const rest = pos.clone();
  leaf.frustumCulled = false;
  // A Line is one *internal* pixel wide regardless of the display.
  // Use a solid shaft so the force vector survives the final resolve.
  const arrow = new T.Group();
  const indicator = new T.MeshBasicMaterial({ color: 0x68ffe6 });
  const stem = new T.Mesh(new T.CylinderGeometry(1, 1, 1, 16, 1, true), indicator);
  const tip = new T.Mesh(new T.ConeGeometry(1, 1, 32), indicator);
  const up = v(0, 1, 0);
  arrow.add(stem, tip);
  root.add(arrow);
  const g = canvas(1152, 768);
  g.fillStyle = "#071319";
  g.fillRect(0, 0, 1152, 768);
  for (let i = 0; i < 25; i++) {
    g.fillStyle = i % 5 ? "#95d0cf24" : "#95d0cf50";
    g.fillRect(i * 48, 0, 1, 768);
    g.fillRect(0, i * 48, 1152, 1);
  }
  const fade = g.createRadialGradient(576, 384, 70, 576, 384, 657);
  fade.addColorStop(0, "#14263012");
  fade.addColorStop(0.46, "#08121775");
  fade.addColorStop(1, "#000811f3");
  g.fillStyle = fade;
  g.fillRect(0, 0, 1152, 768);
  const grid = finishPainting(g);
  grid.wrapS = grid.wrapT = T.RepeatWrapping;
  grid.repeat.set(5, 5);
  const back = part(
    new T.PlaneGeometry(120, 80),
    new T.MeshBasicMaterial({ map: grid }),
    1.94,
    1.2,
    -6.1,
    root,
  );
  back.castShadow = false;
  function draw(a: ActionFrame) {
    const { wire: w, load, bend } = a;
    const x = (card.leaf_length_m - w.overlap) * 1000 + a.side;
    const t = w.thickness * 1000;
    const span = card.leaf_length_m * 1000 - (load ? (0.6 * bend * bend) / a.station : 0);
    const angle = a.turn ?? 0;
    tongue.position.y = -rise - t;
    tongue.rotation.z = angle;
    leaf.position.y = rise + t;
    carrier.position.y = a.travel - w.clearance * 1000;
    flag.position.y = w.clearance * 1000 + 1.43;
    pad.position.y = w.clearance * 1000 + w.diameter * 1000 + 0.68;
    for (const mesh of [thread, bore]) {
      mesh.position.x = x;
      mesh.position.y = a.lift + w.diameter * 500;
      mesh.scale.set(w.diameter * 1000, w.diameter * 1000, 1);
    }
    wireMat.color.setHex(metal || w.brass ? 0xeec379 : 0xd2edeb);
    leaf.visible = !a.returning || a.turn !== undefined;
    for (let i = 0; i < pos.count; i++) {
      const u = (rest.getX(i) + 0.5) * span,
        r = Math.min(1, u / a.station);
      const z = Math.sign(load) * bend * ((r * r * (3 - r)) / 2 + 1.5 * Math.max(0, u / a.station - 1));
      pos.setXYZ(i, u, (rest.getY(i) - 0.5) * t - z, rest.getZ(i) * card.leaf_width_m * 1000);
    }
    pos.needsUpdate = true;
    leaf.geometry.computeVertexNormals();
    arrow.visible = load !== 0;
    if (arrow.visible) {
      const direction = v((1.5 * bend) / a.station, Math.sign(load), 0)
        .applyAxisAngle(v(0, 0, 1), angle);
      const length = direction.length() * Math.abs(load / direction.y) * 5;
      arrow.position.set(x, a.lift + (load > 0 ? w.diameter * 1000 : 0), 0.04);
      arrow.quaternion.setFromUnitVectors(up, direction.normalize());
      const head = Math.min(length * 0.38, 0.36), radius = Math.min(length * 0.16, 0.14);
      stem.position.y = (length - head) / 2;
      stem.scale.set(radius * 0.29, length - head, radius * 0.29);
      tip.position.y = length - head / 2;
      tip.scale.set(radius, head, radius);
    }
  }
  return { root, draw };
}

export async function createStage(
  surface: HTMLCanvasElement,
  layout: Layout,
  badge: HTMLElement,
  wake: () => void,
) {
  const api = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  const studioLabel = "FrankenThreeD · WebGPU · Cinematic";
  const choice = recitalRenderer(surface, badge, !!(api && load), studioLabel);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(32, 1, 0.012, 18);
  const floor = platform(scene, (layout.wires.length / layout.card.ranks + 5) * layout.card.pitch_m);
  // Cedar and spruce share a scale. Retain at most two geometries and
  // a single room. Construct the pluck microscope only on first use.
  type Model = { instrument: ReturnType<typeof build>; action?: ReturnType<typeof microscope> };
  const models = new Map<number, Model>();
  function prepare(t: Layout) {
    const scale = t.card.scale_ratio ?? 1;
    let model = models.get(scale);
    if (!model) {
      const instrument = build(scene, t, floor);
      instrument.root.visible = instrument.cut.root.visible = false;
      model = { instrument };
      models.set(scale, model);
    }
    return model;
  }
  let current = prepare(layout),
    instrument = current.instrument;
  instrument.root.visible = true;
  scene.environmentIntensity = layout.card.scale_ratio ? 0.69 : 0.38;
  function activate(next: Layout) {
    const model = prepare(next);
    layout = next;
    if (model === current) return;
    instrument.root.visible = instrument.cut.root.visible = false;
    if (current.action) current.action.root.visible = false;
    current = model;
    instrument = model.instrument;
    actionStamp = "";
    scene.environmentIntensity = layout.card.scale_ratio ? 0.69 : 0.38;
    pose();
  }
  let actionStamp = "";
  scene.add(new T.HemisphereLight(0xe3efff, 0xbc805c, 0.5));
  const lamp = (p: T.Vector3, c: number, intensity: number) => {
    const light = new T.DirectionalLight(c, intensity);
    light.position.copy(p);
    scene.add(light);
    return light;
  };
  // One shadow caster keeps the three Cinematic cascades. Aim it
  // through the opening, with a grazing rim across the raised lid.
  const key = lamp(v(2.15, 2.65, 0.64), 0xffe7c2, 2.38);
  key.castShadow = true;
  Object.assign(key.shadow.camera, { left: -1.75, right: 1.75, top: 1.4, bottom: -1.4, near: 0.35, far: 6 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = 0.00065;
  key.shadow.bias = -0.00008;
  key.shadow.radius = 3;
  lamp(v(0.5, 0.64, -2.9), 0xaeceff, 1.68);
  lamp(v(-1.8, 0.54, 1.38), 0xffdcaf, 0.71);
  // A low warm bounce picks out the underside of the raised painting.
  lamp(v(1.55, -0.62, 0.38), 0xffcf8e, 0.64);

  let driver: GPUDriver | T.WebGLRenderer;
  let present: ReturnType<typeof presentation> | undefined;
  let fast: T.WebGLRenderer | undefined, native: GPUDriver | undefined;
  let resolve: typeof present, rendering: Promise<void> | undefined;
  const el = surface, glShadow = key.shadow, studioShadow = glShadow.clone();
  const gallery = studio();
  let view: View = "case",
    yaw = 0,
    alt = 0,
    dolly = 1;
  let dirty = true,
    busy = false,
    rev = 0,
    lastFrame = -2,
    lastId = "",
    refine = 0;
  const jitterCycle = 16;
  const pan = v(0, 0, 0);
  const handCentre = v(instrument.mid, 0, .24);
  let follow = -1;
  let lens: "full" | "desk" | "rose" | "pluck" | "lid" | "plaque" = "desk",
    opened = false;
  const pose = () => {
    const w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    const aspect = w / h;
    const ratio = layout.card.scale_ratio ?? 1;
    const shots = {
      action: [v(0.185, 0.103, 0), 0.252, 0.167, 1.54, 1.25],
      full: [v(0.345, -0.161, -0.47 * ratio), 1.1, 0.215, 0.85 + 1.31 * ratio, 1.955 + 0.16 * ratio],
      desk: [v(0.391, 0.143, -0.266 * ratio), 1.008, 0.347, 0.95 + 1.04 * ratio, 1.37],
      keys: [v(instrument.mid, -0.04, 0.079), 0.03, 0.77, 1.08, 0.453],
      hand: [handCentre, follow === 0 ? .54 : -.54, .87, .295, .184],
      plaque: [v(instrument.mid, 0.005, 0.125), -0.11, 0.108, 0.318, 0.123],
      field: [v(0.4, 0, -0.66 * ratio), 1.569, 1.56, 0.47 + 1.57 * ratio, 1.11],
      cut: [v(0.365, -0.014, -0.68 * ratio), 1.43, 0.425, 0.61 + 1.35 * ratio, 1.28],
      bridge: [v(0.404, 0, -0.724 * ratio), 1.52, 1.21, 0.565 + 1.47 * ratio, 1.178],
      rose: [v(0.223, 0.004, -(layout.card.vent_y ?? 0.553)), 0.86, 0.96, 0.42, 0.29],
      pluck: [v(0.394, 0.019, -0.059 * ratio), 0.32, 0.674, 0.34, 0.161],
      lid: [v(0.15, 0.285, -0.526 * ratio), 1.465, 0.17, 0.54 + 1.44 * ratio, 0.89],
    } as const;
    const shot =
      view === "jack"
        ? "action"
        : view === "keys"
          ? follow >= 0 ? "hand" : "keys"
          : view === "field" || view === "air"
            ? opened
              ? "cut"
              : "field"
            : view === "bridge"
              ? "bridge"
              : lens;
    const [centre, az, elv, width, height] = shots[shot];
    const target = centre.clone().add(pan);
    const azimuth = yaw + az;
    const elevation = T.MathUtils.clamp(alt + elv, 0.04, 1.569);
    const span = Math.max(width / aspect, height);
    const distance = ((span * 0.5) / Math.tan((camera.fov * Math.PI) / 360)) * dolly;
    camera.aspect = aspect;
    camera.position.setFromSphericalCoords(distance, Math.PI / 2 - elevation, azimuth).add(target);
    camera.lookAt(target);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    dirty = true;
    rev++;
    wake();
  };
  function resize() {
    const w = el.clientWidth,
      h = el.clientHeight;
    if (w && h) {
      // Cinematic uses a single coverage sample before temporal reconstruction.
      const density = T.MathUtils.clamp(devicePixelRatio, 1, 4);
      // Keep the sample footprint stable when playback starts. Bound the
      // whole stack of HDR targets on large screens and high-density phones.
      const desired = present ? Math.max(3.5, 2 * density) : 2 * density;
      const budget = present && w >= 760 ? 6_000_000 : 4_500_000;
      const scale = Math.min(desired, Math.sqrt(budget / (w * h)), 4096 / Math.max(w, h));
      if (present) {
        choice.film.width = Math.round(w * density);
        choice.film.height = Math.round(h * density);
      }
      driver.setDrawingBufferSize(w, h, scale);
      pose();
    }
  }
  function configure(next: typeof driver) {
    driver = next;
    present = driver === fast ? undefined : resolve;
    scene.environment = present ? null : gallery;
    key.shadow = present ? studioShadow : glShadow;
    camera.coordinateSystem = key.shadow.camera.coordinateSystem =
      present ? T.WebGPUCoordinateSystem : T.WebGLCoordinateSystem;
    key.shadow.camera.updateProjectionMatrix();
    busy = false;
    dirty = true;
    rev++;
    driver.shadowMap.enabled = true;
    driver.shadowMap.type = T.PCFShadowMap;
    resize();
  }
  async function render(sample = 0, steady = false) {
    if ("renderAsync" in driver) {
      const start = rev, active = driver;
      try {
        await active.renderAsync(scene, camera);
      } catch (error) {
        // Rapid resizes can leave old targets charged until the GPU
        // finishes their last frame. Drain once, then retry only this view.
        if ((error as { code?: string } | null)?.code !== "GPU_TARGET_BUDGET") throw error;
        await active.backend.device.queue.onSubmittedWorkDone();
        if (start !== rev || driver !== active) return;
        await active.renderAsync(scene, camera);
      }
      if (start === rev && driver === active) present?.show(sample, start, steady);
    } else {
      driver.render(scene, camera);
    }
  }
  const bounds = new ResizeObserver(resize);
  function webgl() {
    // Resolve the multisampled stage directly in the display canvas.
    // No readback through a second 2D context on every key stroke.
    const gl = new T.WebGLRenderer({
      canvas: el,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    punchyAgx();
    gl.toneMapping = T.AgXToneMapping;
    gl.toneMappingExposure = 1.18;
    gl.domElement.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      if (gl === driver) badge.textContent = "Graphics interrupted";
    });
    gl.domElement.addEventListener("webglcontextrestored", () => {
      if (driver !== gl) return;
      badge.textContent = el.dataset.renderer!;
      resize();
    });
    return gl;
  }
  function fallback(error: unknown) {
    console.warn("Harpsichord Cinematic unavailable", error);
    choice.unavailable();
    const failed = native;
    native = undefined;
    resolve?.dispose();
    resolve = undefined;
    if (fast) configure(fast);
    else badge.textContent = "Graphics interrupted · Reload to restore 3D";
    failed?.dispose();
  }
  async function cinematic() {
    const first = await api?.requestAdapter();
    if (!load || !first) throw Error("No WebGPU adapter");
    const [engine, lib] = await Promise.all([load(), import("three/webgpu")]);
    const Renderer = engine.createWebGPURendererClass(lib, {
      firstAdapter: { gpu: api, adapter: first },
      visualPreset: "cinematic",
      visualStaging: "none",
      autoIbl: "studio-softbox",
      agxLook: "punchy",
      maxDraws: 512,
      renderScale: 1,
      idleRefine: true,
      idleMaxSamples: 12,
    });
    const source = document.createElement("canvas");
    const gpu = new Renderer({ canvas: source, alpha: true, antialias: true });
    native = gpu;
    await gpu.init();
    resolve = presentation(gpu.backend.device, source, choice.film);
    gpu.onDeviceLost = info => { if (native === gpu) fallback(info.message); };
    return gpu;
  }
  try { fast = webgl(); }
  catch (e) { if (!api || !load) throw e; }
  configure(fast ?? await cinematic());
  if (fast) choice.bind(async useStudio => {
    try {
      if (!useStudio) await rendering;
      configure(useStudio ? native ?? await cinematic() : fast!);
    } catch (e) { fallback(e); }
  });
  const pointers = new Map<number, T.Vector2>();
  const zoom = (factor: number) => {
    dolly = T.MathUtils.clamp(dolly * factor, 0.18, 2.2);
    pose();
  };
  function attach() {
    bounds.observe(el);
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    el.addEventListener("pointerdown", (e) => {
      pointers.set(e.pointerId, new T.Vector2(e.clientX, e.clientY));
      el.setPointerCapture(e.pointerId);
    });
    el.addEventListener("pointermove", (e) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const p = new T.Vector2(e.clientX, e.clientY);
      const [other] = [...pointers.values()].filter((x) => x !== prev);
      if (other) zoom(prev.distanceTo(other) / Math.max(1, p.distanceTo(other)));
      const dx = p.x - prev.x,
        dy = p.y - prev.y;
      if (e.buttons === 2 || e.shiftKey || other) {
        const scale = dolly * (other ? 0.00055 : 0.0011);
        pan.add(v(-dx * scale, dy * scale, 0).applyQuaternion(camera.quaternion));
      } else {
        yaw -= dx * 0.007;
        alt = T.MathUtils.clamp(alt + dy * 0.005, -1.5, 1.5);
      }
      pointers.set(e.pointerId, p);
      pose();
    });
    el.addEventListener("lostpointercapture", (e) => {
      pointers.delete(e.pointerId);
    });
    el.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        zoom(Math.exp(e.deltaY * 0.001));
      },
      { passive: false },
    );
    el.addEventListener("dblclick", () => aim(lens));
  }
  attach();
  function aim(name: typeof lens) {
    lens = name;
    select(view);
  }
  function cameraOffset() {
    return { yaw, alt, dolly, pan: pan.clone() };
  }
  const caster = new T.Raycaster();
  function probe(x: number, y: number) {
    caster.setFromCamera(new T.Vector2((2 * x) / el.clientWidth - 1, 1 - (2 * y) / el.clientHeight), camera);
    const [hit] = caster.intersectObject(
      opened ? (view === "air" ? instrument.cut.lower : instrument.cut.upper) : instrument.plate,
    );
    if (!hit) return -1;
    const { point: p } = hit;
    let best = -1,
      dist = layout.card.mesh ** 2;
    layout.nodes.forEach(([a, b], i) => {
      const ds = (a * layout.card.mesh - p.x) ** 2 + (b * layout.card.mesh + p.z) ** 2;
      if (ds < dist) {
        best = i;
        dist = ds;
      }
    });
    return best;
  }
  function select(next: View) {
    pan.setScalar(0);
    if (view !== next) lens = "desk";
    view = next;
    yaw = alt = 0;
    dolly = 1;
    lastFrame = -2;
    actionStamp = "";
    // Pose changes share the same canvas. The observer handles real
    // size changes, including a view returning from display:none.
    pose();
  }
  function update(
    take: Layout & { id: string },
    table: Uint8Array,
    index: number,
    codes: Int16Array,
    split?: CrossSection,
    close?: ActionFrame,
    live = false,
    motion: "score" | "manual" = "score",
    posture?: Playing,
  ) {
    if (busy || (diagram(view) && !close)) return;
    const stamp = close ? [close.id, close.returning, close.sample].join("/") :
      posture && posture.mode !== "bare" ? posture.mode + "/" + Math.round(posture.time * 1000) : "";
    const changed = stamp !== actionStamp || dirty || index !== lastFrame || take.id !== lastId;
    if (!changed && (live || !refine)) return;
    const offset = motion === "manual" ? 0 : index * 2 * take.wires.length;
    if (changed) {
      if (current.action) current.action.root.visible = !!close;
      actionStamp = stamp;
      if (close) {
        instrument.root.visible = instrument.cut.root.visible = false;
        floor.visible = false;
        const action = (current.action ??= microscope(scene, layout));
        action.root.visible = true;
        action.draw(close);
      } else {
        const palm = posture?.palms[follow];
        if (view === "keys" && palm) {
          // Keep the wrist in frame without snapping from key to key.
          // User rotation, zoom and pan remain relative to this hand.
          const x = .001 * palm[0]!, z = .257 - .001 * (palm[1]! + 20);
          if (x !== handCentre.x || z !== handCentre.z) {
            handCentre.set(x, -.019, z);
            pose();
          }
        }
        instrument.frame(take, table, offset, view, codes, split, motion, posture);
        instrument.strings(
          camera,
          Math.max(1, el.clientHeight) * T.MathUtils.clamp(devicePixelRatio, 1, 4),
          rev,
          view === "field" || view === "air" || !!split,
          table,
          offset,
        );
      }
      // Lighting probes may still be settling when Cinematic tries to
      // accumulate. Average one jitter cycle only while the view is frozen.
      refine = "renderAsync" in driver ? jitterCycle : 0;
    } else refine--;
    const steady = (view === "case" || view === "keys") && lastId === take.id &&
      index >= lastFrame && index - lastFrame <= 6;
    lastFrame = index;
    lastId = take.id;
    dirty = false;
    busy = true;
    const start = rev,
      active = driver;
    rendering = render(changed ? 0 : jitterCycle - refine, steady)
      .then(() => {
        if (start === rev) {
          el.dataset.frame = String(index);
          if (posture) el.dataset.hands = posture.mode;
          else delete el.dataset.hands;
          if ("renderAsync" in active) {
            const info = active.info.f3d;
            if (!el.dataset.preset && (info.route !== "general-webgpu" || info.visualPreset.name !== "cinematic" ||
                !info.presentedRenders || !info.nativeDrawCalls)) throw Error("Cinematic frame not presented");
            el.dataset.preset = info.visualPreset.name;
            el.dataset.resolution = String(active.getRenderScale());
            if (info.nativeDrawCalls) el.dataset.draws = String(info.nativeDrawCalls);
            if (info.idle) {
              el.dataset.idle = info.idle.reason;
              if (info.idle.reason === "converged-reuse") refine = 0;
            }
          } else if (el.dataset.preset) {
            for (const key of ["preset", "idle", "resolution", "draws"]) delete el.dataset[key];
          }
          const name = active === fast ? "WebGL 2 · Fast" : studioLabel;
          if (el.dataset.renderer !== name) el.dataset.renderer = badge.textContent = name;
          choice.show(active !== fast);
          el.dataset.take = take.id;
          el.dataset.view = view;
          el.dataset.action = stamp;
        }
      })
      .catch((e) => {
        if (driver !== active) return;
        if (active === native && fast) { fallback(e); return; }
        badge.textContent = "3D frame failed · Reload to retry";
        console.error(e);
      })
      .finally(() => {
        if (active === driver) {
          busy = false;
          wake();
        }
      });
  }
  return {
    select,
    followHand(which: number) {
      if (which === follow) return;
      follow = which;
      if (view === "keys") select(view);
    },
    resize,
    prepare,
    activate,
    update,
    zoom,
    aim,
    cameraOffset,
    restoreCamera(offset: ReturnType<typeof cameraOffset>) {
      // Reproject the user's adjustments at the current canvas size.
      ({ yaw, alt, dolly } = offset);
      pan.copy(offset.pan);
      pose();
    },
    // Read the current canvas size once per synchronous label or picking pass.
    get project() {
      const width = el.clientWidth,
        height = el.clientHeight;
      return function project(x: number, y: number, z: number) {
        const p = v(x, y, z).project(camera);
        return { x: (p.x + 1) * 0.5 * width, y: (1 - p.y) * 0.5 * height, z: p.z };
      };
    },
    probe,
    get revision() {
      return rev;
    },
    // Like a new playback frame, a fresh key sample must not cancel a
    // presentation in flight. The next update takes the latest sample.
    keysChanged() {
      dirty = true;
    },
    invalidate() {
      dirty = true;
      rev++;
    },
    open(value: boolean) {
      opened = value;
      select(view);
    },
  };
}
