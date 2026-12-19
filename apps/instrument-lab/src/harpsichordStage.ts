import * as T from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

export type View = "case" | "keys" | "field" | "jack";
export type Wire = {
  x: number;
  key: number;
  length: number;
  pluck: number;
  diameter: number;
  brass: boolean;
  clearance: number;
};
export type Layout = {
  wires: Wire[];
  nodes: [number, number][];
  wood: string;
  card: {
    mesh: number;
    pitch_m: number;
    tail_margin_m: number;
    travel_m: number;
    bridge_height_m: number;
    bridge_width_m: number;
    ranks: number;
    first_key: number;
    leaf_length_m: number;
    overlap_m: number;
    leaf_thickness_m: number;
    rho: number;
    el: number;
    eta: number;
  };
};
type GPUDriver = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "dispose" | "shadowMap"> & {
  info: {
    f3d: { route: string; visualPreset: { name: string }; presentedRenders: number; nativeDrawCalls: number };
  };
  init(): Promise<void>;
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
const v = (x: number, y: number, z: number) => new T.Vector3(x, y, z);
const mat = (color: number, metalness = 0, roughness = 0.48) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
function canvas(w: number, h: number) {
  const el = document.createElement("canvas");
  el.width = w;
  el.height = h;
  const tex = new T.CanvasTexture(el);
  tex.colorSpace = T.SRGBColorSpace;
  return { tex, ctx: el.getContext("2d")! };
}

// A hand-painted floral border on narrow planks. Only the small panel
// between the nut and the bridge changes its finish in the wood comparison.
function grain(cedar: boolean) {
  const { tex, ctx: c } = canvas(1024, 2048);
  let seed = 208;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  c.fillStyle = cedar ? "#af6543" : "#e0ae6d";
  c.fillRect(0, 0, 1024, 2048);
  for (let i = 0; i < 2200; i++) {
    const x = rnd() * 1024;
    c.strokeStyle = rnd() < 0.5 ? "#42160018" : "#ffefbc26";
    c.lineWidth = rnd() * 1.4;
    c.beginPath();
    c.moveTo(x, 0);
    c.bezierCurveTo(x + 8 * rnd(), 800, x - 11 * rnd(), 1200, x + 2, 2048);
    c.stroke();
  }
  c.strokeStyle = "#5f2e1744";
  for (let j = 1; j < 9; j++) c.strokeRect(115 * j, 0, 1, 2048);
  function blossom(x: number, y: number, scale: number) {
    c.save();
    c.translate(x, y);
    c.scale(scale, scale);
    for (let i = 0; i < 7; i++) {
      c.rotate(0.9);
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
        c.restore();
      }
      c.fillStyle = i % 2 ? "#993728" : "#424f68";
      for (let k = 0; k < 6; k++) {
        const a = (k * Math.PI) / 3;
        c.beginPath();
        c.ellipse(13 + 9 * Math.cos(a), 108 + 9 * Math.sin(a), 10, 6, a, 0, Math.PI * 2);
        c.fill();
      }
      c.fillStyle = "#f6d486";
      c.beginPath();
      c.arc(13, 108, 5, 0, Math.PI * 2);
      c.fill();
    }
    c.restore();
  }
  blossom(278, 1294, 1.36);
  blossom(137, 532, 0.72);
  blossom(153, 893, 0.65);
  blossom(611, 1649, 0.75);
  tex.anisotropy = 8;
  return tex;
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
        if (Math.abs(u) > 1 || Math.abs(b - 0.33) > 0.83 || Math.abs(b - 0.23) < 0.02) return 0;
        return Math.abs(Math.sin(2 * Math.PI * u)) < 0.14 ? 0 : 1 + 0.74 * b;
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

function build(scene: T.Scene, layout: Layout) {
  const { wires, card } = layout,
    ranks = card.ranks;
  const keyCount = wires.length / ranks;
  const root = new T.Group();
  scene.add(root);
  const jade = mat(0x0e3735, 0.28, 0.18),
    shade = mat(0x0b2224),
    gold = mat(0xf8c376, 0.72, 0.23),
    oldGold = mat(0x9e642b, 0.28),
    ivory = mat(0xffecbf),
    dark = mat(0x241915, 0.02, 0.29),
    maple = mat(0x995532),
    satin = mat(0x4f2316),
    ebony = mat(0x151917, 0.05, 0.25),
    red = mat(0x932928),
    steel = mat(0xbfc5bc, 0.39);
  const groups = new Map<T.Material, T.BufferGeometry[]>();
  const stationary = [steel.clone(), gold.clone()];
  function piece(g: T.BufferGeometry, m: T.Material, x: number, y: number, z: number, rot = 0) {
    const parts = groups.get(m) ?? [];
    parts.push((g.index ? g.toNonIndexed() : g).rotateY(rot).translate(x, y, z));
    groups.set(m, parts);
  }
  function box(m: T.Material, x: number, y: number, z: number, w: number, h: number, d: number, rot = 0) {
    piece(new T.BoxGeometry(w, h, d), m, x, y, z, rot);
  }
  const cyl = (m: T.Material, x: number, y: number, z: number, r: number, h: number, r2 = r) =>
    piece(new T.CylinderGeometry(r, r2, h, 16), m, x, y, z);
  function line(m: T.Material, a: T.Vector3, b: T.Vector3, w: number, h: number) {
    const p = a.clone().lerp(b, 0.5);
    box(m, p.x, p.y, p.z, w, h, a.distanceTo(b) + w * 0.23, Math.atan2(b.x - a.x, b.z - a.z));
  }
  const width = (keyCount + 5) * card.pitch_m,
    margin = card.tail_margin_m;
  const high = wires[wires.length - 1]!,
    low = wires[0]!;
  const side: T.Vector2[] = [new T.Vector2(0, -0.262), new T.Vector2(0, low.length + margin)];
  for (let i = 0; i < wires.length; i += ranks)
    side.push(new T.Vector2(wires[i]!.x, wires[i]!.length + margin));
  side.push(new T.Vector2(width, high.length + margin), new T.Vector2(width, -0.262));
  const floorShape = new T.Shape(side);
  function slab(shape: T.Shape, top: number, h: number, m: T.Material) {
    piece(
      new T.ExtrudeGeometry(shape, { depth: h, bevelEnabled: false }).rotateX(-Math.PI / 2),
      m,
      0,
      top - h,
      0,
    );
  }
  slab(floorShape, -0.111, 0.019, shade);
  const board = new T.ShapeGeometry(new T.Shape(side.map((p) => new T.Vector2(p.x, Math.max(0, p.y)))));
  const uv = board.getAttribute("uv");
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / width, uv.getY(i) / (low.length + margin));
  const skins = [grain(false), grain(true)];
  const varnish = new T.MeshStandardMaterial({ map: skins[0]!, roughness: 0.57 });
  const plate: T.Mesh = new T.Mesh(board.rotateX(-Math.PI / 2), varnish);
  plate.receiveShadow = true;
  root.add(plate);
  const nx = Math.round(width / card.mesh) + 1,
    ny = Math.round((low.length + margin) / card.mesh) + 1;
  const heat = canvas(nx, ny),
    pixels = heat.ctx.createImageData(nx, ny);
  const fieldMat = new T.MeshBasicMaterial({ map: heat.tex });
  heat.tex.generateMipmaps = false;
  heat.tex.minFilter = T.LinearFilter;
  const ramps = [0x092027, 0x0d6670, 0x2cc9af, 0xffd16e, 0xff6c37, 0xfff4d8].map((x) => new T.Color(x));
  const colours = Array.from({ length: 256 }, (_, j) => {
    const f = j / 51,
      i = Math.min(4, Math.floor(f));
    return ramps[i]!.clone()
      .lerp(ramps[i + 1]!, f - i)
      .convertLinearToSRGB()
      .multiplyScalar(255);
  });
  for (let i = 1; i < side.length; i++) {
    const a = side[i - 1]!,
      b = side[i]!;
    for (const [y, h, w, m] of [
      [-0.037, 0.191, 0.021, jade],
      [-0.117, 0.012, 0.029, oldGold],
      [-0.1, 0.003, 0.024, gold],
      [0.057, 0.006, 0.026, gold],
      [0.05, 0.006, 0.024, oldGold],
      [0.035, 0.003, 0.022, gold],
      [-0.128, 0.005, 0.027, gold],
    ] as const)
      line(m, v(a.x, y, -a.y), v(b.x, y, -b.y), w, h);
  }
  // Turned feet and collars. The five supports sit beneath the case.
  for (const [x, z] of [
    [0.04, 0.212],
    [width - 0.04, 0.212],
    [0.04, -1.39],
    [0.245, -0.87],
    [width - 0.055, -0.16],
  ] as const) {
    cyl(jade, x, -0.368, z, 0.034, 0.47, 0.018);
    cyl(gold, x, -0.16, z, 0.048, 0.066, 0.037);
    cyl(satin, x, -0.219, z, 0.037, 0.056, 0.034);
    for (const y of [-0.204, -0.245, -0.259, -0.53, -0.565, -0.592])
      cyl(gold, x, y, z, y < -0.4 ? 0.024 : 0.038, 0.009);
    cyl(oldGold, x, -0.612, z, 0.022, 0.025, 0.026);
  }
  // Keywell, liners, nameboard, wrest plank and nut.
  const mid = width / 2;
  box(satin, mid, -0.034, 0.057, width, 0.075, 0.114);
  box(maple, mid, 0.001, 0.047, width - 0.022, 0.009, 0.094);
  box(jade, mid, -0.014, 0.104, width, 0.13, 0.026);
  for (const y of [0.051, 0.04, -0.04, -0.047]) box(gold, mid, y, 0.119, width, 0.003, 0.006);
  box(oldGold, mid, 0, 0.12, 0.324, 0.054, 0.006);
  box(ivory, mid, 0, 0.124, 0.312, 0.044, 0.004);
  const label = canvas(1024, 144);
  label.ctx.fillStyle = "#ffe5ac";
  label.ctx.fillRect(0, 0, 1024, 144);
  label.ctx.fillStyle = "#351812";
  label.ctx.font = "56px Georgia";
  label.ctx.textAlign = "center";
  label.ctx.fillText("✦   F R A N K E N S I M   ✦", 512, 94);
  const plaque = new T.Mesh(new T.PlaneGeometry(0.302, 0.042), new T.MeshBasicMaterial({ map: label.tex }));
  plaque.position.set(mid, 0, 0.127);
  root.add(plaque);
  box(ebony, mid, 0.007, 0, width, 0.013, 0.009);
  box(red, mid, -0.05, 0.139, width, 0.016, 0.016);
  box(jade, mid, -0.105, 0.257, width, 0.047, 0.019);
  for (const y of [-0.125, -0.089, -0.077]) box(gold, mid, y, 0.266, width, 0.005, 0.008);
  for (const x of [0.023, width - 0.023]) {
    box(jade, x, -0.055, 0.186, 0.037, 0.124, 0.153);
    box(gold, x, 0.01, 0.187, 0.038, 0.006, 0.154);
    for (let i = 0; i < 5; i++) cyl(oldGold, x, 0.016, 0.139 + i * 0.024, 0.006, 0.006);
  }
  const sharp = (i: number) => [1, 3, 6, 8, 10].includes(i % 12);
  const step = (width - 0.085) / wires.filter((w, i) => i % ranks === 0 && !sharp(w.key)).length;
  const keys: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = [];
  let cursor = 0.0425;
  for (let i = 0; i < keyCount; i++) {
    const black = sharp(wires[i * ranks]!.key);
    const x = cursor + (black ? 0 : step / 2);
    if (!black) cursor += step;
    const mesh = new T.Mesh(
      new RoundedBoxGeometry(
        black ? 0.011 : step - 0.001,
        black ? 0.021 : 0.025,
        black ? 0.077 : 0.135,
        2,
        0.0016,
      ),
      (black ? ivory : ebony).clone(),
    );
    mesh.position.set(x, black ? -0.035 : -0.056, black ? 0.162 : 0.191);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.userData.y = mesh.position.y;
    keys.push(mesh);
    root.add(mesh);
    if (!black) {
      box(maple, x, -0.075, 0.252, step - 0.001, 0.012, 0.013);
      box(gold, x, -0.07, 0.26, step - 0.003, 0.001, 0.002);
    }
  }
  // The gilded rose and its two concentric filigree rings.
  const rx = width * 0.271,
    rz = -(low.length + margin) * 0.368;
  cyl(dark, rx, 0.0007, rz, 0.065, 0.001);
  for (const r of [0.067, 0.062, 0.053, 0.023, 0.011])
    piece(new T.TorusGeometry(r, 0.0018, 6, 64).rotateX(-Math.PI / 2), gold, rx, 0.002, rz);
  for (let j = 0; j < 18; j++) {
    const a = (j * Math.PI) / 9;
    piece(
      new T.TorusGeometry(0.021, 0.0012, 6, 26).rotateX(-Math.PI / 2).scale(0.32, 1, 1),
      gold,
      rx + Math.sin(a) * 0.033,
      0.0028,
      rz + Math.cos(a) * 0.033,
      a,
    );
  }
  const bridge = (w: Wire) => v(w.x, card.bridge_height_m / 2, -w.length);
  const wires3: T.Mesh<T.BoxGeometry, T.MeshStandardMaterial>[] = [];
  const jacks: T.Mesh[] = [];
  for (const [i, w] of wires.entries()) {
    if (i % ranks === 0 && i) {
      const a = bridge(wires[i - ranks]!),
        b = bridge(w);
      line(maple, a, b, card.bridge_width_m, card.bridge_height_m);
      line(dark, a.add(v(0, 0.006, 0)), b.add(v(0, 0.006, 0)), 0.004, 0.001);
    }
    const pin = 0.027 + 0.015 * (i % 4);
    const tone = stationary[Number(w.brass)]!;
    const zEnd = -w.length - 0.072;
    cyl(gold, w.x, 0.013, pin, 0.0024, 0.022);
    box(steel, w.x, 0.024, pin, 0.003, 0.005, 0.004);
    cyl(oldGold, w.x, 0.006, zEnd, 0.0016, 0.012);
    cyl(gold, w.x, 0.011, -w.length, 0.0012, 0.009);
    const radius = Math.min(0.0009, w.diameter * 3.5);
    box(tone, w.x, 0.012, (pin + zEnd) / 2, radius, radius, pin - zEnd);
    const wire = new T.Mesh(new T.BoxGeometry(0.0021, 0.001, -zEnd - 0.072), tone.clone());
    wire.position.set(w.x, 0.013, -w.length / 2);
    wire.visible = false;
    root.add(wire);
    wires3.push(wire);
    const jack = new T.Mesh(new T.BoxGeometry(0.0045, 0.022, 0.0065), satin);
    jack.position.set(w.x + (i % ranks ? 0.003 : -0.003), 0.012, -w.pluck);
    jacks.push(jack);
    root.add(jack);
  }
  for (const [m, parts] of groups) {
    const mesh = new T.Mesh(mergeGeometries(parts), m);
    mesh.castShadow = m !== steel && m !== gold;
    mesh.receiveShadow = true;
    root.add(mesh);
  }
  // Soft pool of contact shadow beneath the legs, outside the solved domain.
  const shadow = canvas(256, 256);
  const pool = shadow.ctx.createRadialGradient(128, 128, 10, 128, 128, 128);
  pool.addColorStop(0, "#000b");
  pool.addColorStop(1, "#0000");
  shadow.ctx.fillStyle = pool;
  shadow.ctx.fillRect(0, 0, 256, 256);
  const shadePlane = new T.Mesh(
    new T.PlaneGeometry(1.7, 2.7),
    new T.MeshBasicMaterial({ map: shadow.tex, transparent: true, depthWrite: false }),
  );
  shadePlane.rotation.x = -Math.PI / 2;
  shadePlane.position.set(0.35, -0.63, -0.51);
  root.add(shadePlane);
  function frame(take: Layout, table: Uint8Array, offset: number, field: boolean) {
    const n = wires.length;
    const read = (j: number) => (offset < 0 ? 0 : table[offset + j]!);
    varnish.map = skins[Number(take.wood.startsWith("cedar"))]!;
    plate.material = field ? fieldMat : varnish;
    for (const m of stationary) m.visible = !field;
    for (let i = 0; i < keyCount; i++) {
      let energy = 0;
      for (let j = i * ranks; j < (i + 1) * ranks; j++) {
        const a = read(n + j) / 255;
        energy += a * a;
        const wire = wires3[j]!;
        wire.visible = a > 0 && !field;
        wire.material.color.setScalar(0.15 * a);
        wire.material.emissive.setHex(wires[j]!.key >= 60 ? 0xff9e33 : 0x1bdbc0);
        wire.material.emissiveIntensity = 6 * a;
        jacks[j]!.position.y = 0.012 + (card.travel_m * read(j)) / 255;
      }
      const key = keys[i]!;
      key.position.y = key.userData.y - (card.travel_m * read(i * ranks)) / 255;
      key.material.emissive.setHex(wires[i * ranks]!.key >= 60 ? 0xff871e : 0x0ec6ac);
      key.material.emissiveIntensity = 2.5 * Math.sqrt(energy);
    }
    if (field) {
      for (let j = 0; j < layout.nodes.length; j++) {
        const [x, y] = layout.nodes[j]!,
          k = 4 * ((ny - 1 - y) * nx + x);
        const col = colours[read(2 * n + j)]!;
        pixels.data[k] = col.r;
        pixels.data[k + 1] = col.g;
        pixels.data[k + 2] = col.b;
        pixels.data[k + 3] = 255;
      }
      heat.ctx.putImageData(pixels, 0, 0);
      heat.tex.needsUpdate = true;
    }
  }
  return { root, frame, mid };
}

export async function createStage(surface: HTMLCanvasElement, layout: Layout, badge: HTMLElement) {
  const api = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  const adapter = api?.requestAdapter().catch(() => null);
  const scene = new T.Scene();
  scene.environment = studio();
  scene.environmentIntensity = 0.55;
  const camera = new T.PerspectiveCamera(32, 1, 0.012, 18);
  const instrument = build(scene, layout);
  scene.add(new T.HemisphereLight(0xffefdc, 0xaca491, 0.62));
  const lamp = (p: T.Vector3, c: number, intensity: number) => {
    const light = new T.DirectionalLight(c, intensity);
    light.position.copy(p);
    scene.add(light);
    return light;
  };
  const key = lamp(v(-1.6, 3, 1.2), 0xffebca, 2.05);
  key.castShadow = true;
  Object.assign(key.shadow.camera, { left: -1.9, right: 1.9, top: 1.9, bottom: -1.9, near: 0.15, far: 7 });
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = 0.001;
  lamp(v(1.8, 1, -3.2), 0xc4e8ff, 2.1);
  lamp(v(2, 0.5, 2), 0xffe0be, 0.54);

  let driver: GPUDriver | T.WebGLRenderer;
  let el = surface;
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
  const pose = () => {
    const w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    const aspect = w / h,
      keys = view === "keys",
      field = view === "field";
    const target = keys
      ? v(instrument.mid, -0.035, 0.092)
      : field
        ? v(0.4, 0, -0.59)
        : v(0.35, -0.245, -0.44);
    const azimuth = yaw + (keys ? 0.085 : field ? 1.567 : 1.01);
    const elevation = T.MathUtils.clamp(alt + (keys ? 0.66 : field ? 1.559 : 0.72), 0.09, 1.569);
    const span = keys
      ? Math.max(1.13 / aspect, 0.53)
      : field
        ? Math.max(2.14 / aspect, 1.18)
        : Math.max(2.05 / aspect, aspect < 1.25 ? 2.35 : 1.79);
    const distance = ((span * 0.5) / Math.tan((camera.fov * Math.PI) / 360)) * dolly;
    camera.aspect = aspect;
    camera.position.setFromSphericalCoords(distance, Math.PI / 2 - elevation, azimuth).add(target);
    camera.lookAt(target);
    camera.updateProjectionMatrix();
    dirty = true;
    rev++;
  };
  function resize() {
    if (el.clientWidth && el.clientHeight) {
      const scale = Math.min(2, Math.max(1, Math.sqrt(2100000 / (el.clientWidth * el.clientHeight))));
      driver.setDrawingBufferSize(el.clientWidth, el.clientHeight, scale);
      pose();
    }
  }
  function configure() {
    driver.shadowMap.enabled = true;
    driver.shadowMap.type = T.PCFShadowMap;
    resize();
  }
  async function render() {
    if ("renderAsync" in driver) await driver.renderAsync(scene, camera);
    else driver.render(scene, camera);
  }
  function fallback() {
    if (driver) {
      driver.dispose();
      const replacement = el.cloneNode(false) as HTMLCanvasElement;
      el.replaceWith(replacement);
      el = replacement;
    }
    const gl = new T.WebGLRenderer({ canvas: el, antialias: true, alpha: true });
    gl.toneMapping = T.AgXToneMapping;
    gl.toneMappingExposure = 1.13;
    driver = gl;
    configure();
    el.dataset.renderer = badge.textContent = "WebGL 2 fallback · Cinematic unavailable";
    badge.classList.add("fallback");
    el.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      badge.textContent = "Graphics interrupted";
    });
    el.addEventListener("webglcontextrestored", () => {
      badge.textContent = el.dataset.renderer!;
      resize();
    });
  }
  const first = await adapter;
  if (load && first) {
    try {
      const [engine, lib] = await Promise.all([load(), import("three/webgpu")]);
      const Renderer = engine.createWebGPURendererClass(lib, {
        firstAdapter: { gpu: api, adapter: first },
        visualPreset: "cinematic",
        visualStaging: "none",
        autoIbl: "none",
        agxLook: "punchy",
        maxDraws: 512,
        idleRefine: true,
        idleMaxSamples: 12,
      });
      const gpu = new Renderer({ canvas: el, alpha: true, antialias: true });
      driver = gpu;
      await gpu.init();
      configure();
      await render();
      const info = gpu.info.f3d;
      if (
        info.route !== "general-webgpu" ||
        info.visualPreset.name !== "cinematic" ||
        !info.presentedRenders ||
        !info.nativeDrawCalls
      )
        throw Error("Cinematic frame not presented");
      el.dataset.preset = info.visualPreset.name;
      el.dataset.renderer = badge.textContent = "FrankenThreeD · WebGPU · Cinematic";
      gpu.onDeviceLost = () => {
        badge.textContent = "Device lost · Reload to restore 3D";
      };
    } catch (e) {
      console.warn("WebGPU unavailable", e);
      fallback();
    }
  } else fallback();
  new ResizeObserver(resize).observe(el);
  let pointer: number | undefined,
    px = 0,
    py = 0;
  el.addEventListener("pointerdown", (e) => {
    pointer = e.pointerId;
    px = e.clientX;
    py = e.clientY;
    el.setPointerCapture(pointer);
  });
  el.addEventListener("pointermove", (e) => {
    if (pointer !== e.pointerId) return;
    yaw -= (e.clientX - px) * 0.007;
    alt = T.MathUtils.clamp(alt + (e.clientY - py) * 0.005, -1.5, 1.5);
    px = e.clientX;
    py = e.clientY;
    pose();
  });
  el.addEventListener("lostpointercapture", () => {
    pointer = undefined;
  });
  el.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      dolly = T.MathUtils.clamp(dolly * Math.exp(e.deltaY * 0.001), 0.37, 1.55);
      pose();
    },
    { passive: false },
  );
  function select(next: View) {
    view = next;
    yaw = alt = 0;
    dolly = 1;
    lastFrame = -2;
    resize();
  }
  function update(take: Layout & { id: string }, table: Uint8Array, index: number) {
    if (busy || view === "jack") return;
    const changed = dirty || index !== lastFrame || take.id !== lastId;
    if (!changed && !refine) return;
    const stride = take.nodes.length + 2 * take.wires.length;
    if (changed) {
      instrument.frame(take, table, index * stride, view === "field");
      refine = "renderAsync" in driver ? 11 : 0;
    } else refine--;
    lastFrame = index;
    lastId = take.id;
    dirty = false;
    busy = true;
    const start = rev;
    render()
      .then(() => {
        if (start === rev) {
          el.dataset.frame = String(index);
          el.dataset.take = take.id;
          el.dataset.view = view;
        }
      })
      .catch((e) => {
        badge.textContent = "3D frame failed · Reload to retry";
        console.error(e);
      })
      .finally(() => {
        busy = false;
      });
  }
  return { select, update };
}
