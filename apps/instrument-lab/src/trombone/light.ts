import * as T from "three";
import { film, punchyAgx, recitalRenderer, sample, stillSamples } from "../recitalRenderer.ts";
import { v } from "./turning.ts";

type GPU = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "shadowMap" | "dispose"> & {
  backend: { device: GPUDevice };
  init(): Promise<void>;
  renderAsync(scene: T.Scene, camera: T.Camera): Promise<void>;
  info: { f3d: { visualPreset: { name: string }; idle: { reason: string } } };
  onDeviceLost: (reason: { message: string }) => void;
};
type Bridge = {
  createWebGPURendererClass(api: typeof import("three/webgpu"), options: object):
    new(options: T.WebGLRendererParameters) => GPU;
};
const [load] = Object.values(import.meta.glob<Bridge>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));
const CINEMA = "FrankenThreeD · Cinematic", FAST = "WebGL 2 · Fast";

// A curved metal surface reflects almost the whole room. Dark cloth
// between the lights makes the brass legible at a distance. Linear HDR.
function softboxes() {
  const w = 768, h = 384;
  const rgb = new Float32Array(w * h * 4);
  const card = (u: number, v: number, a: number, b: number, r: number, g: number, blue: number) => {
    const row = Float32Array.from({ length: w }, (_, i) => Math.exp(-(((i / w - u) / a) ** 6)));
    for (let j = 0; j < h; j++) {
      const y = Math.exp(-(((j / h - v) / b) ** 6));
      if (y < .0001) continue;
      for (let i = 0; i < w; i++) {
        const k = 4 * (i + w * j), q = row[i]! * y;
        rgb[k] = rgb[k]! + r * q; rgb[k + 1] = rgb[k + 1]! + g * q; rgb[k + 2] = rgb[k + 2]! + blue * q;
      }
    }
  };
  card(.5, .55, 2, 2, .043, .05, .059);
  card(.5, .81, .48, .19, .14, .19, .25);
  card(.235, .63, .072, .142, 4.2, 5, 6.3);
  card(.125, .65, .018, .159, 3.1, 3.5, 3.7);
  card(.63, .54, .063, .18, 4.5, 3.4, 2.3);
  card(.827, .6, .055, .085, 1.1, 1.22, 1.45);
  card(.908, .47, .017, .109, 5.8, 3.9, 2.8);
  card(.43, .947, .29, .051, 5.8, 5.8, 5.8);
  card(.26, .25, .154, .041, 2.6, 2, 1.65);
  card(.77, .278, .16, .039, 1.6, 1.76, 2.2);
  const data = Uint16Array.from(rgb, (x, i) => T.DataUtils.toHalfFloat(i % 4 === 3 ? 1 : x));
  const t = new T.DataTexture(data, w, h, T.RGBAFormat, T.HalfFloatType);
  t.mapping = T.EquirectangularReflectionMapping; t.magFilter = t.minFilter = T.LinearFilter; t.needsUpdate = true;
  return t;
}

export function lighting(scene: T.Scene, camera: T.PerspectiveCamera, canvas: HTMLCanvasElement,
                         still: HTMLCanvasElement, label: HTMLElement, wake: () => void) {
  const lamp = (x: number, y: number, z: number, hue: number, power: number) => {
    const light = new T.DirectionalLight(hue, power);
    light.position.set(x, y, z).normalize().multiplyScalar(1600);
    scene.add(light, light.target);
    return light;
  };
  const key = lamp(.42, 1, .7, 0xfff1de, 2.02);
  lamp(-.68, .55, -.63, 0xd1ecef, 1.49);
  lamp(.69, -.55, .09, 0xffc184, .62);
  scene.add(new T.HemisphereLight(0xf0f5ff, 0x72514c, .62));
  key.castShadow = true; key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -770, right: 770, top: 770, bottom: -770, near: 200, far: 3200 });
  key.shadow.normalBias = .35; key.shadow.bias = -.00008; key.shadow.radius = 2.25;
  const quickShadow = key.shadow, filmShadow = key.shadow.clone();
  const api = navigator.gpu, choice = recitalRenderer(canvas, label, !!(api && load), CINEMA);
  let gl: T.WebGLRenderer | undefined, native: GPU | undefined, resolve: ReturnType<typeof film> | undefined;
  let gpu = false, busy = false, lost = false, redo = false, serial = 0, width = 0, height = 0, dpr = 0;
  let soft: T.DataTexture | undefined;
  const stills = still.getContext("2d");
  let timer = 0, exposures = 0;
  function select(on: boolean) {
    serial++; gpu = on;
    key.shadow = gpu ? filmShadow : quickShadow;
    camera.coordinateSystem = key.shadow.camera.coordinateSystem = gpu ? T.WebGPUCoordinateSystem : T.WebGLCoordinateSystem;
    key.shadow.camera.updateProjectionMatrix(); camera.updateProjectionMatrix();
    // A Three environment would select its node path, bypassing film AA.
    scene.environment = gpu ? null : soft ??= softboxes();
    scene.environmentIntensity = .91;
    dpr = 0; wake();
  }
  function recover(e: unknown) {
    const old = native;
    label.dataset.reason = String(e);
    console.warn("Trombone renderer", e);
    choice.unavailable();
    native = resolve = undefined;
    if (gl) select(false);
    else label.textContent = "No 3D · music and graphs available";
    old?.dispose();
  }
  async function install() {
    if (!api || !load) throw Error("No WebGPU bridge");
    const [adapter, { createWebGPURendererClass }, three] = await Promise.all([api.requestAdapter(), load(), import("three/webgpu")]);
    if (!adapter) throw Error("No hardware adapter");
    const Renderer = createWebGPURendererClass(three, {
      firstAdapter: { gpu: api, adapter }, maxDraws: 768, visualPreset: "cinematic", visualStaging: "none",
      agxLook: "punchy", autoIbl: "studio-softbox", skinScattering: true, idleRefine: true, idleMaxSamples: 16,
      adaptiveGovernor: { targetFrameMs: 22, minDwellFrames: 48 },
    });
    const source = document.createElement("canvas");
    const device = native = new Renderer({ canvas: source, alpha: true, antialias: true });
    device.shadowMap.enabled = true; device.shadowMap.type = T.PCFShadowMap;
    await device.init();
    resolve = film(device.backend.device, source, choice.film);
    device.onDeviceLost = info => { if (device === native) recover(info.message); };
  }
  try {
    punchyAgx();
    gl = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
    gl.toneMapping = T.AgXToneMapping;
    gl.toneMappingExposure = 1.09;
    gl.shadowMap.enabled = true; gl.shadowMap.type = T.PCFShadowMap;
    canvas.addEventListener("webglcontextlost", e => {
      e.preventDefault(); lost = true;
      if (!gpu) label.textContent = "Waiting for graphics…";
    });
    canvas.addEventListener("webglcontextrestored", () => { lost = false; dpr = 0; wake(); });
    select(false);
  } catch (error) { console.warn("WebGL 2 unavailable", error); }
  choice.bind(async on => {
    try {
      if (on && !native) await install();
      select(on);
    } catch (error) { recover(error); }
  });
  if (!gl) {
    choice.unavailable();
    void install().then(() => select(true)).catch(recover);
  }

  const present = () => {
    choice.show(gpu);
    const name = gpu ? CINEMA : FAST;
    if (name !== label.textContent) label.textContent = name;
    canvas.dataset.ready = "1";
    canvas.dataset.samples = String(exposures);
  };
  function expose() {
    if (!stills) return;
    if (still.width !== canvas.width || still.height !== canvas.height) {
      still.width = canvas.width; still.height = canvas.height;
    }
    stills.globalAlpha = 1 / (exposures + 1);
    if (exposures) {
      stills.globalCompositeOperation = "destination-out";
      stills.fillRect(0, 0, still.width, still.height);
    }
    stills.globalCompositeOperation = exposures ? "lighter" : "copy";
    stills.drawImage(canvas, 0, 0);
    still.hidden = false; exposures++;
  }
  function render(w: number, h: number, rest: boolean, refine = false) {
    if (!w || !h || (!gpu && (!gl || lost)) || (gpu && !native)) return;
    if (busy) { redo = true; return; }
    clearTimeout(timer);
    const engine = gpu ? native! : gl!;
    if (!refine) { still.hidden = true; exposures = 0; serial++; }
    if (width !== w || height !== h || dpr !== devicePixelRatio) {
      width = w; height = h; dpr = devicePixelRatio;
      const limit = Math.sqrt(3_500_000 / (w * h));
      engine.setDrawingBufferSize(w, h, Math.min(limit, Math.max(2, Math.min(2.5, dpr))));
      if (gpu) {
        const target = Math.min(limit, Math.max(1, Math.min(2, dpr)));
        choice.film.width = Math.round(w * target); choice.film.height = Math.round(h * target);
      }
    }
    const ticket = serial;
    const next = () => {
      if (ticket !== serial) { redo = false; wake(); return; }
      present();
      if (redo) { redo = false; wake(); return; }
      if (rest && exposures < (gpu ? 16 : stillSamples)) {
        timer = window.setTimeout(() => { if (ticket === serial) render(w, h, rest, true); }, exposures < 2 ? 80 : 18);
      }
    };
    if (gpu) {
      const device = native!;
      busy = true;
      device.renderAsync(scene, camera).then(() => {
        if (ticket !== serial || native !== device) return;
        const { visualPreset, idle } = device.info.f3d;
        if (visualPreset.name !== "cinematic") throw Error("Cinematic unavailable");
        canvas.dataset.preset = visualPreset.name;
        canvas.dataset.idle = idle.reason;
        if (!refine || idle.reason !== "converged-reuse") {
          resolve!(refine ? "refine" : "fresh"); exposures++;
        } else exposures = 16;
      }).catch(e => { if (native === device) recover(e); }).finally(() => { busy = false; next(); });
    } else {
      if (refine) sample(camera, canvas.width, canvas.height, exposures);
      gl!.render(scene, camera);
      canvas.dataset.preset = "webgl2";
      if (rest && stills) expose(); else exposures = stillSamples;
      if (refine) camera.updateProjectionMatrix();
      next();
    }
  }
  return {
    render,
    get busy() { return busy; },
    defer() { redo = true; },
    aim(at: T.Vector3, radius: number, dir = v(.42, 1, .7)) {
      key.target.position.copy(at);
      key.position.copy(at).addScaledVector(dir, 1600 / dir.length());
      const s = Math.max(75, Math.min(900, radius * 1.35));
      const c = key.shadow.camera;
      if (s !== c.right) {
        Object.assign(c, { right: s, top: s, left: -s, bottom: -s });
        c.updateProjectionMatrix();
      }
    },
  };
}
