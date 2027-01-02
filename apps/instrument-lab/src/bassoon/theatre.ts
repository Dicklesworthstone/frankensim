import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { film, punchyAgx, recitalRenderer } from "../recitalRenderer";
import { V, PI, enamel, finish, show } from "./craft";

type Cine = Pick<T.WebGLRenderer, "setDrawingBufferSize" | "shadowMap" | "dispose"> & {
  backend: { device: GPUDevice };
  init(): Promise<void>;
  renderAsync(scene: T.Scene, camera: T.Camera): Promise<void>;
  info: { f3d: { visualPreset: { name: string }; idle: { reason: string } | null } };
  onDeviceLost: (info: { message: string }) => void;
};
type Factory = {
  probeWebGLHost(): Promise<unknown>;
  createWebGPURendererClass(three: typeof import("three/webgpu"), options: Record<string, unknown>):
    new(options: T.WebGLRendererParameters) => Cine;
};
const [factory] = Object.values(import.meta.glob<Factory>("../../../../../franken_threed/tools/ingest/three_renderer.mjs"));
const cinemaName = "FrankenThreeD · Cinematic", fastName = "WebGL 2 · Fast";
async function cinema(display: HTMLCanvasElement) {
  const { probeWebGLHost, createWebGPURendererClass } = await factory!();
  const firstAdapter = await probeWebGLHost();
  if (!firstAdapter) throw new Error("WebGPU adapter unavailable");
  const Native = createWebGPURendererClass(await import("three/webgpu"), {
    firstAdapter, maxDraws: 448, visualPreset: "cinematic", visualStaging: "none",
    autoIbl: "studio-softbox", agxLook: "punchy", idleRefine: true, idleMaxSamples: 16,
  });
  const source = document.createElement("canvas");
  const renderer = new Native({ canvas: source, antialias: true });
  try {
    await renderer.init();
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = T.PCFShadowMap;
    return { renderer, resolve: film(renderer.backend.device, source, display) };
  } catch (err) { renderer.dispose(); throw err; }
}

// The backdrop is the stage end of the acoustic enclosure, softly lit
// from floor level. The listening view has its own room in true scale.
function wall() {
  const canvas = document.createElement("canvas");
  canvas.width = 2048; canvas.height = 1024;
  const ink = canvas.getContext("2d")!;
  const halo = ink.createRadialGradient(1040, 555, 0, 1040, 555, 600);
  for (const [s, col] of [[0, "#353239"], [0.28, "#222329"], [0.67, "#12171e"], [1, "#090d11"]] as const)
    halo.addColorStop(s, col);
  ink.fillStyle = halo;
  ink.fillRect(0, 0, 2048, 1024);
  for (let i = 0; i < 52; i++) {
    const x = i * 40;
    const linear = ink.createLinearGradient(x, 0, x + 40, 0);
    linear.addColorStop(0, "rgba(0,0,0,.09)");
    linear.addColorStop(0.06, "rgba(225,192,150,.012)");
    linear.addColorStop(0.55, "rgba(65,38,35,.02)");
    linear.addColorStop(1, "rgba(10,9,10,.09)");
    ink.fillStyle = linear;
    ink.fillRect(x, 0, 40, 1024);
  }
  return new T.MeshBasicMaterial({ map: enamel(ink) });
}
function lighting(scene: T.Scene, room: T.Group) {
  scene.background = new T.Color(0x1b1b21);
  const pane = show(room, new T.PlaneGeometry(12.3, 6.15), wall());
  pane.position.set(0, 0.9, -3.53);
  const ground = show(room, new T.PlaneGeometry(12.3, 22.9),
    new T.MeshStandardMaterial({ color: 0x18171d, roughness: 0.73 }));
  ground.rotation.x = -PI / 2;
  ground.position.set(0, -1.48, -3.53 + 22.9 / 2);
  ground.castShadow = false;
  const key = new T.DirectionalLight(0xffe4c2, 2.6);
  key.position.set(-1.8, 2.8, 1.8);
  key.target.position.y = 0.65;
  key.castShadow = true;
  Object.assign(key.shadow.camera, { left: -1.15, right: 1.15, top: 1.15, bottom: -1.15, near: 0.6, far: 6.5 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.normalBias = 0.00062;
  key.shadow.bias = -0.0001;
  const rim = new T.DirectionalLight(0xffb275, 3.15);
  rim.position.set(1.1, 1.8, -1.1);
  const fill = new T.DirectionalLight(0xc8e4ff, 1.12);
  fill.position.set(1.9, 0.25, 1);
  scene.add(key, key.target, rim, fill, new T.HemisphereLight(0xe0ecff, 0xd57743, 0.68));
  return ground;
}

export interface Shot {
  // Camera direction, centre and vertical coverage in stage millimetres.
  from: T.Vector3; target: T.Vector3; height: number;
  roll?: number; far?: number;
}
export function theatre(canvas: HTMLCanvasElement, label: HTMLElement, frame: (aspect: number) => Shot) {
  const scene = new T.Scene(), room = new T.Group(), stand = new T.Group(), model = new T.Group();
  scene.add(room, stand);
  stand.add(model);
  stand.scale.setScalar(0.001);
  const camera = new T.PerspectiveCamera(24, 1, 0.001, 36);
  const ground = lighting(scene, room);
  punchyAgx();
  const gl = new T.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: "high-performance" });
  gl.outputColorSpace = T.SRGBColorSpace;
  gl.toneMapping = T.AgXToneMapping;
  gl.toneMappingExposure = 1.23;
  gl.shadowMap.enabled = true;
  gl.shadowMap.type = T.PCFShadowMap;
  const pmrem = new T.PMREMGenerator(gl);
  const softbox = new RoomEnvironment();
  const sky = pmrem.fromScene(softbox, 0.02);
  scene.environment = sky.texture;
  scene.environmentIntensity = 0.92;
  softbox.dispose();
  pmrem.dispose();

  const abort = new AbortController(), { signal } = abort;
  const choice = recitalRenderer(canvas, label, Boolean(navigator.gpu && factory), cinemaName);
  const orbit = new OrbitControls(camera, canvas);
  orbit.minDistance = 0.008; orbit.maxDistance = 50;
  orbit.zoomToCursor = true;
  orbit.screenSpacePanning = true;
  orbit.rotateSpeed = 0.62;
  let modified = false, framing = false, entered = Infinity;
  let width = 0, height = 0, queued = 0, drawing = false, lost = false;
  let pending = true, refits = true, resize = true, still = 0;
  let wantNative = false, native: Awaited<ReturnType<typeof cinema>> | undefined;
  let loading = false, recoveries = 0;
  canvas.tabIndex = 0;
  canvas.style.touchAction = "pan-y";
  canvas.addEventListener("pointerenter", e => { entered = e.timeStamp; }, { signal });
  canvas.addEventListener("wheel", e => {
    if (e.metaKey || (canvas !== document.activeElement && e.timeStamp - entered < 300)) e.stopImmediatePropagation();
  }, { signal, capture: true, passive: true });
  orbit.addEventListener("change", () => {
    if (!framing) { modified = true; draw(); }
  });
  const pivot = V(0, 630, 0);
  function refit() {
    framing = true;
    const p = frame(camera.aspect);
    model.position.copy(pivot).negate();
    stand.position.copy(pivot).multiplyScalar(0.001);
    stand.rotation.z = p.roll ?? 0;
    stand.updateMatrixWorld(true);
    const target = model.localToWorld(p.target.clone());
    const back = p.from.clone().normalize().applyQuaternion(stand.quaternion);
    camera.position.copy(target).addScaledVector(back, 0.0005 * p.height / Math.tan(camera.fov * PI / 360));
    camera.far = p.far ?? 36;
    orbit.target.copy(target);
    orbit.update();
    modified = framing = false;
  }
  function reset() { refits = true; draw(); }
  canvas.addEventListener("dblclick", reset, { signal });
  canvas.addEventListener("keydown", e => {
    if (e.key === "Home") { e.preventDefault(); reset(); }
  }, { signal });
  function zoom(factor: number) {
    const eye = camera.position.clone().sub(orbit.target);
    const size = T.MathUtils.clamp(eye.length() / factor, orbit.minDistance, orbit.maxDistance);
    camera.position.copy(orbit.target).addScaledVector(eye.normalize(), size);
    orbit.update();
  }

  function measure(quality: boolean) {
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return false;
    const dpr = devicePixelRatio;
    const ratio = Math.min(quality ? Math.max(2.25, dpr * 1.5) : Math.max(2, dpr),
      Math.sqrt((width < 600 ? 1_850_000 : 2_850_000) / (width * height)), 4096 / Math.max(width, height));
    if (quality && native) {
      const density = Math.min(dpr, ratio);
      choice.film.width = Math.round(width * density);
      choice.film.height = Math.round(height * density);
      native.renderer.setDrawingBufferSize(width, height, ratio);
    } else gl.setDrawingBufferSize(width, height, ratio);
    camera.aspect = width / height;
    refits ||= !modified;
    resize = false;
    return true;
  }
  function retire(reason: unknown, retry = false) {
    if (signal.aborted) return;
    console.warn("Cinematic renderer", reason);
    const old = native;
    native = undefined;
    wantNative = false;
    old?.renderer.dispose();
    choice.show(false);
    if (retry && recoveries++ === 0) void change(true);
    else choice.unavailable();
    resize = true;
    draw();
  }
  async function change(value: boolean) {
    if (signal.aborted || loading) return;
    if (value && !native) {
      loading = true;
      label.textContent = "Preparing cinematic light…";
      try {
        const result = await cinema(choice.film);
        if (signal.aborted) { result.renderer.dispose(); return; }
        native = result;
        native.renderer.onDeviceLost = why => { if (native === result) retire(why.message, true); };
      } catch (err) { retire(err); return; }
      finally { loading = false; }
    }
    wantNative = value;
    resize = true;
    draw();
  }
  function draw() {
    pending = true;
    if (!queued && !drawing && !signal.aborted) queued = requestAnimationFrame(render);
  }
  async function render() {
    queued = 0;
    if (signal.aborted || document.hidden || drawing) return;
    const active = wantNative ? native : undefined;
    if (!active && lost) return;
    if (resize && !measure(!!active)) return;
    if (refits) { refits = false; refit(); }
    camera.near = Math.max(0.00016, Math.min(0.018, camera.position.distanceTo(orbit.target) * 0.013));
    camera.updateProjectionMatrix();
    if (pending) still = 0;
    pending = false;
    drawing = true;
    try {
      if (active) {
        scene.environment = null;
        // The bridge can defer a render() after a tab or material
        // change. Wait for submission before copying the film.
        await active.renderer.renderAsync(scene, camera);
        if (signal.aborted || active !== native) return;
        const info = active.renderer.info.f3d;
        canvas.dataset.refinement = info.idle?.reason ?? "initial";
        if (info.visualPreset.name !== "cinematic") throw new Error("Cinematic lighting unavailable");
        if (info.idle?.reason !== "converged-reuse") active.resolve(still ? "refine" : "fresh");
        canvas.dataset.exposures = String(++still);
      } else {
        scene.environment = sky.texture;
        gl.render(scene, camera);
      }
      choice.show(!!active);
      if (!loading) label.textContent = active ? cinemaName : fastName;
      canvas.dataset.renderer = active ? "cinematic" : "webgl";
      canvas.dataset.ready = "true";
    } catch (err) {
      if (active) retire(err);
      else throw err;
    } finally {
      drawing = false;
      if (!signal.aborted && (pending || (active && still < 16))) queued = requestAnimationFrame(render);
    }
  }
  const observer = new ResizeObserver(() => { resize = true; draw(); });
  observer.observe(canvas);
  window.addEventListener("resize", () => { resize = true; draw(); }, { signal });
  document.addEventListener("visibilitychange", draw, { signal });
  canvas.addEventListener("webglcontextlost", e => {
    e.preventDefault(); lost = true;
    if (!wantNative) label.textContent = "Restoring WebGL…";
  }, { signal });
  canvas.addEventListener("webglcontextrestored", () => { lost = false; resize = true; draw(); }, { signal });
  choice.bind(change);
  draw();
  if (navigator.gpu && factory) requestAnimationFrame(() => { void change(true); });
  function dispose() {
    abort.abort();
    observer.disconnect(); orbit.dispose(); cancelAnimationFrame(queued);
    const mats = new Set<T.Material>();
    scene.traverse(o => {
      if (o instanceof T.Mesh) {
        o.geometry.dispose();
        for (const m of [o.material, o.userData.finish].flat()) if (m) mats.add(m);
      }
    });
    for (const m of mats) {
      for (const v of Object.values(m)) if (v instanceof T.Texture) v.dispose();
      m.dispose();
    }
    native?.renderer.dispose();
    choice.show(false); sky.dispose(); gl.dispose();
  }
  return { model, room, ground, camera, draw, reset, zoom, dispose,
    point(local: T.Vector3) { return model.localToWorld(local.clone()).project(camera); } };
}
