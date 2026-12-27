import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { dpr, el, asset } from "./util";
import { galleryLight } from "./violinLight";
import { replayDisplacement, replayProbe, type ReplayBody } from "../music-plan/study-physics";

interface Blob { offset: number; length: number; dtype: string }
interface Body {
  kind: "head" | "shell";
  head?: number;
  modes: number;
  frequencies_hz: number[];
  nodes: Blob;
  shapes: Blob;
  tris: Blob;
  q: Blob;
}
interface VizHeader { bodies: Body[]; frames: number; dt_s: number }

const DRUM_DEPTH = 0.1651;
const DOWN = new THREE.Color("#fa682f");
const UP = new THREE.Color("#3df4e3");
const BRONZE = new THREE.Color("#c9954d");
const SKIN = new THREE.Color("#d7c9ab");

function unpack(buf: ArrayBuffer, b: Body, frames: number): ReplayBody {
  const floats = (r: Blob) => new Float32Array(buf, r.offset, r.length);
  const nodes = floats(b.nodes), shapes = floats(b.shapes), q = floats(b.q);
  const tris = new Uint32Array(buf, b.tris.offset, b.tris.length);
  const count = nodes.length / (b.kind === "head" ? 2 : 3);
  if (!Number.isInteger(count) || !count || !Number.isInteger(b.modes) || b.modes < 1 ||
      b.frequencies_hz.length !== b.modes || q.length !== frames * b.modes ||
      !nodes.every(Number.isFinite) || !shapes.every(Number.isFinite) || !q.every(Number.isFinite) ||
      shapes.length !== count * b.modes * (b.kind === "head" ? 1 : 3) || !tris.length || tris.length % 3 ||
      tris.some(v => v >= count)) throw new Error("Incomplete archived surface");
  return { ...b, nodes, shapes, tris, q };
}

interface Surface {
  body: ReplayBody;
  geo: THREE.BufferGeometry;
  base: Float32Array;
  delta: Float32Array;
  marker: THREE.Mesh;
  node: number;
}

function tracePlot(values: Float32Array, extent: number) {
  // Preserve both extrema of each time interval, even on the one-second decays.
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 600 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  let d = "";
  for (let x = 0; x < 600; x++) {
    const first = Math.floor(x * values.length / 600), last = Math.floor((x + 1) * values.length / 600);
    let lo = values[first]!, hi = lo;
    for (let i = first + 1; i < last; i++) {
      lo = Math.min(lo, values[i]!);
      hi = Math.max(hi, values[i]!);
    }
    d += `M${x + .5} ${(50 - 45 * hi / extent).toFixed(2)}V${(50 - 45 * lo / extent).toFixed(2)}`;
  }
  path.setAttribute("d", d);
  path.setAttribute("stroke", "var(--trace)");
  path.setAttribute("stroke-width", "1.4");
  path.setAttribute("stroke-linecap", "round");
  svg.append(path);
  return svg;
}

const reading = (z: number) => `${(z * 1e3).toFixed(3)} mm`;
const clock = (t: number) => `${(t * 1e3).toFixed(3)} ms`;

/** Replays saved modal coordinates on their native meshes. Nothing here integrates a strike. */
export class ModalViewer {
  private stage: HTMLElement;
  private play: HTMLButtonElement;
  private prev: HTMLButtonElement;
  private next: HTMLButtonElement;
  private probes: HTMLButtonElement[];
  private flex: HTMLInputElement;
  private scrub: HTMLInputElement;
  private actual: HTMLButtonElement;
  private status: HTMLElement;
  private time: HTMLElement;
  private scaleLabel: HTMLElement;
  private reset: HTMLButtonElement;
  private renderer!: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(36, 1, 0.005, 10);
  private controls!: OrbitControls;
  private surfaces: Surface[] = [];
  private indicators: ((f: number, percent: string) => void)[] = [];
  private header?: VizHeader;
  private pending?: AbortController;
  private frame = 0;
  private raf = 0;
  private fresh = true;
  private visible = false;
  private lost = false;
  private radius = 0;
  private scale = 1;
  private slowdown = 1;

  constructor(private panel: HTMLDetailsElement) {
    const part = <T extends HTMLElement = HTMLElement>(name: string) => panel.querySelector<T>(`[data-viz${name}]`)!;
    const stage = this.stage = part("");
    this.play = part<HTMLButtonElement>("-play");
    this.prev = part<HTMLButtonElement>("-prev");
    this.next = part<HTMLButtonElement>("-next");
    this.probes = [...part("-probe").querySelectorAll("button")];
    this.flex = part("-flex").querySelector("input")!;
    this.scrub = part<HTMLInputElement>("-scrub");
    this.actual = part<HTMLButtonElement>("-true");
    this.status = part("-status");
    this.time = part("-clock");
    this.scaleLabel = part("-scale");
    this.reset = part<HTMLButtonElement>("-reset");
    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      this.status.textContent = "WebGL is unavailable. The archived motion needs a 3D display.";
      for (const b of part("-pick").querySelectorAll("button")) b.disabled = true;
      return;
    }
    const canvas = this.renderer.domElement;
    canvas.setAttribute("aria-label", "Recorded motion at the saved mesh vertices");
    stage.prepend(canvas);
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.scene.environment = galleryLight();
    this.scene.environmentRotation.x = Math.PI / 2;
    const key = new THREE.DirectionalLight(0xffe8cd, 1.55);
    key.position.set(-.6, -.4, 1);
    const rim = new THREE.DirectionalLight(0xc4e7ff, 1.15);
    rim.position.set(.8, 1, .35);
    const fill = new THREE.HemisphereLight(0xfff4db, 0xc2d8ed, .63);
    fill.position.set(0, 0, 1);
    this.scene.add(key, rim, fill);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enablePan = false;
    this.controls.addEventListener("change", () => this.render());

    this.play.addEventListener("click", () => this.toggle());
    this.prev.addEventListener("click", () => this.seek(this.frame - 1));
    this.next.addEventListener("click", () => this.seek(this.frame + 1));
    this.probes.forEach(button => button.addEventListener("click", () => {
      for (const b of this.probes) b.setAttribute("aria-pressed", String(b === button));
      this.traces();
      this.update();
    }));
    this.flex.addEventListener("change", () => {
      this.traces();
      this.update();
    });
    this.scrub.addEventListener("input", () => this.seek(this.scrub.valueAsNumber));
    this.actual.addEventListener("click", () => {
      this.actual.setAttribute("aria-pressed", String(this.actual.getAttribute("aria-pressed") !== "true"));
      this.update();
    });
    this.reset.addEventListener("click", () => this.frameView());
    const pick = part("-pick");
    pick.addEventListener("click", e => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>("[data-viz-file]");
      if (!b) return;
      for (const x of pick.querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
      void this.load(b.dataset.vizFile!);
    });
    new IntersectionObserver(entries => {
      this.visible = entries.some(x => x.isIntersecting);
      if (this.visible) this.render();
      else this.pause();
    }).observe(stage);
    panel.addEventListener("toggle", () => { if (!panel.open) this.pause(); });
    document.addEventListener("visibilitychange", () => { if (document.hidden) this.pause(); });
    new ResizeObserver(() => this.resize()).observe(stage);
    canvas.addEventListener("webglcontextlost", e => {
      e.preventDefault();
      this.lost = true;
      this.pause();
      this.state();
    });
    canvas.addEventListener("webglcontextrestored", () => {
      this.lost = false;
      this.state();
      this.render();
    });
    this.resize();
    void this.load(stage.dataset.viz!);
  }

  private state() {
    const note = this.lost ? "3D paused. Waiting for the graphics device…" : this.pending ? "Loading the archived strike…"
      : !this.header ? "This archive is unavailable. Select another strike or retry this one." : "";
    this.status.hidden = !note;
    this.status.textContent = note;
    for (const control of [this.play, this.scrub, this.actual, this.reset, this.flex, ...this.probes]) control.disabled = !!note;
    this.prev.disabled = !!note || this.frame === 0;
    this.next.disabled = !!note || this.frame === this.header!.frames - 1;
    for (const b of this.panel.querySelectorAll<HTMLButtonElement>(".motion-trace button")) b.disabled = !!note;
  }

  private async load(name: string) {
    this.pause();
    this.pending?.abort();
    const { signal } = this.pending = new AbortController();
    this.header = undefined;
    this.time.textContent = this.scaleLabel.textContent = "";
    this.scrub.value = "0";
    this.scrub.style.setProperty("--fill", "0%");
    this.scrub.removeAttribute("aria-valuetext");
    this.renderer.domElement.style.visibility = "hidden";
    this.flex.checked = false;
    this.panel.querySelector<HTMLElement>("[data-viz-flex]")!.hidden = true;
    this.probes.forEach((b, i) => b.setAttribute("aria-pressed", String(i === 0)));
    this.state();
    this.panel.querySelector("[data-viz-traces]")!.replaceChildren();
    this.panel.querySelector("[data-viz-location]")!.textContent = "";
    const label = this.panel.querySelector("[data-viz-label]")!;
    label.textContent = name.startsWith("cymbal") ? "A wave in bronze" : "Two heads, one strike";
    try {
      const [meta, data] = await Promise.all(["json", "bin"].map(async ext => {
        const r = await fetch(asset(`viz/${name}.${ext}`), { signal });
        if (!r.ok) throw new Error("Strike archive unavailable");
        return r;
      }));
      const [h, buf]: [VizHeader, ArrayBuffer] = await Promise.all([meta!.json(), data!.arrayBuffer()]);
      if (signal.aborted) return;
      const drum = !name.startsWith("cymbal");
      if (!Number.isInteger(h.frames) || h.frames < 2 || !Number.isFinite(h.dt_s) || h.dt_s <= 0 ||
          h.bodies.length !== (drum ? 2 : 1) ||
          h.bodies.some((b, i) => drum ? b.kind !== "head" || b.head !== i : b.kind !== "shell")) throw new Error("Invalid strike");
      const bodies = h.bodies.map(b => unpack(buf, b, h.frames));
      for (const obj of [...this.scene.children]) {
        if (!(obj instanceof THREE.Mesh)) continue;
        this.scene.remove(obj);
        obj.geometry.dispose();
        obj.material.dispose();
      }
      this.scale = drum ? 12 : 28;
      this.slowdown = h.frames * h.dt_s < .1 ? 500 : 60;
      this.radius = 0;
      this.surfaces = bodies.map(b => this.surface(b));
      this.header = h;
      this.panel.querySelector<HTMLElement>("[data-viz-flex]")!.hidden = drum;
      this.probes[1]!.textContent = drum ? "Centre" : "Bell";
      this.scrub.max = String(h.frames - 1);
      this.fresh = true;
      this.frame = this.traces();
      this.play.textContent = "Play strike";
      this.frameView();
      this.update();
      this.renderer.domElement.style.visibility = "";
    } catch {
      if (!signal.aborted) this.header = undefined;
    } finally {
      if (!signal.aborted) {
        this.pending = undefined;
        this.state();
        this.render();
      }
    }
  }

  private surface(body: ReplayBody): Surface {
    const head = body.kind === "head";
    const stride = head ? 2 : 3;
    const base = new Float32Array(body.nodes.length / stride * 3);
    for (let i = 0; i < base.length / 3; i++) {
      const x = base[3 * i] = body.nodes[stride * i]!;
      const y = base[3 * i + 1] = body.nodes[stride * i + 1]!;
      base[3 * i + 2] = head ? (body.head === 0 ? .5 : -.5) * DRUM_DEPTH : body.nodes[3 * i + 2]!;
      this.radius = Math.max(this.radius, Math.hypot(x, y));
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(base.slice(), 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(base.length), 3).setUsage(THREE.DynamicDrawUsage));
    geo.setIndex(new THREE.BufferAttribute(body.tris, 1));
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: head ? .68 : .32, metalness: head ? .07 : .72, side: THREE.DoubleSide,
    }));
    mesh.frustumCulled = false;
    this.scene.add(mesh);
    if (head) {
      const rim = new THREE.Mesh(new THREE.TorusGeometry(this.radius, .0029, 10, 96),
        new THREE.MeshStandardMaterial({ color: 0xcdbd98, roughness: .28, metalness: .84 }));
      rim.position.z = base[2]!;
      this.scene.add(rim);
    }
    const marker = new THREE.Mesh(new THREE.SphereGeometry(this.radius * .024, 16, 12),
      new THREE.MeshBasicMaterial({ color: body.head === 1 ? 0x97ccff : 0xffcf69, toneMapped: false }));
    this.scene.add(marker);
    return { body, geo, base, delta: new Float32Array(base.length), marker, node: 0 };
  }

  private traces() {
    const { dt_s } = this.header!;
    const probe = this.probes.findIndex(b => b.getAttribute("aria-pressed") === "true");
    const series = this.surfaces.map(m => {
      const head = m.body.kind === "head";
      // The clamped membrane edge has no travel. Use its last free ring.
      const x = probe === 1 ? 0 : probe === 2 ? this.radius * (head ? .8 : 1) : head ? .06 : .068;
      const result = replayProbe(m.body, x, head && probe === 0 ? .01 : 0, this.flex.checked);
      m.node = result.node;
      return result;
    });
    const extent = Math.max(...series.map(s => Math.abs(s.values[s.peak]!)), 1e-12);
    const { node, base, body } = this.surfaces[0]!;
    const x = base[node * 3]! * 1e3, y = base[node * 3 + 1]! * 1e3;
    this.panel.querySelector("[data-viz-location]")!.textContent = body.kind === "head"
      ? `Both heads at (${x.toFixed(1)}, ${y.toFixed(1)}) mm from centre · same scale`
      : `${this.flex.checked ? "Bending" : "Shell"} at ${Math.hypot(x, y).toFixed(1)} mm from centre`;
    const traces = this.panel.querySelector("[data-viz-traces]")!;
    traces.replaceChildren();
    this.indicators = series.map(({ values, peak }, i) => {
      const name = body.kind === "head" ? i ? "Lower" : "Upper" : "Splash";
      const value = el("strong"), cursor = el("i");
      const jump = el("button", { "aria-label": `Jump to ${name} peak, ${clock(peak * dt_s)}` },
        `Peak ${reading(values[peak]!)} at ${clock(peak * dt_s)}`);
      jump.addEventListener("click", () => this.seek(peak));
      const row = el("div", { class: "motion-trace" }, el("div", {}, name, value), cursor, tracePlot(values, extent), jump);
      row.style.setProperty("--trace", i ? "#97ccff" : "#ffcf69");
      traces.append(row);
      return (f, percent) => {
        value.textContent = reading(values[f]!);
        cursor.style.left = percent;
      };
    });
    return series[0]!.peak;
  }

  private update() {
    if (!this.header) return;
    const f = this.frame, scale = this.actual.getAttribute("aria-pressed") === "true" ? 1 : this.scale;
    for (const { body, geo, base, delta, marker, node } of this.surfaces) {
      replayDisplacement(body, f, delta, this.flex.checked ? -2 : -1);
      const pos = geo.getAttribute("position"), col = geo.getAttribute("color");
      const rest = body.kind === "head" ? SKIN : BRONZE;
      for (let j = 0; j < base.length; j += 3) {
        pos.setXYZ(j / 3, base[j]! + delta[j]! * scale, base[j + 1]! + delta[j + 1]! * scale,
          base[j + 2]! + delta[j + 2]! * scale);
        const dz = delta[j + 2]!, target = dz < 0 ? DOWN : UP;
        const a = Math.min(1, Math.abs(dz) * this.scale / (this.radius * .12));
        col.setXYZ(j / 3, rest.r + (target.r - rest.r) * a, rest.g + (target.g - rest.g) * a, rest.b + (target.b - rest.b) * a);
      }
      pos.needsUpdate = col.needsUpdate = true;
      geo.computeVertexNormals();
      marker.position.fromBufferAttribute(pos, node);
    }
    const percent = `${100 * f / (this.header.frames - 1)}%`;
    this.time.textContent = clock(f * this.header.dt_s);
    this.scrub.value = String(f);
    this.prev.disabled = f === 0;
    this.next.disabled = f === this.header.frames - 1;
    this.scrub.setAttribute("aria-valuetext", this.time.textContent);
    this.scrub.style.setProperty("--fill", percent);
    this.scaleLabel.textContent = `Travel ×${scale} · ${this.slowdown}× slower`;
    for (const update of this.indicators) update(f, percent);
    this.render();
  }

  private render() {
    if (this.visible && !this.lost && !this.pending && this.header) this.renderer.render(this.scene, this.camera);
  }

  private frameView() {
    const drum = this.surfaces.length > 1;
    const d = this.radius * Math.max(drum ? 4.2 : 3.25, 3.65 / this.camera.aspect);
    this.camera.position.set(.38, -1, drum ? .46 : .66).setLength(d);
    this.controls.target.set(0, 0, drum ? 0 : .01);
    this.controls.minDistance = this.radius * 1.25;
    this.controls.maxDistance = d * 3;
    this.controls.update();
  }

  private resize() {
    const w = this.stage.clientWidth, h = this.stage.clientHeight;
    if (!w || !h) return;
    this.renderer.setDrawingBufferSize(w, h, dpr());
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  private seek(frame: number) {
    if (!this.header || this.lost) return;
    this.frame = Math.max(0, Math.min(frame, this.header.frames - 1));
    this.fresh = false;
    this.pause();
    this.update();
  }

  private toggle() {
    if (!this.header || this.lost) return;
    if (this.raf) return this.pause();
    const { frames, dt_s } = this.header;
    const first = this.fresh || this.frame === frames - 1 ? 0 : this.frame;
    this.fresh = false;
    this.play.textContent = "Pause";
    const start = performance.now();
    const step = (now: number) => {
      const elapsed = Math.max(0, now - start) / (1000 * this.slowdown);
      const f = Math.min(frames - 1, first + Math.floor(elapsed / dt_s));
      if (this.frame !== f) { this.frame = f; this.update(); }
      if (f === frames - 1) this.pause();
      else this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  private pause() {
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    const mid = !this.fresh && this.header && this.frame > 0 && this.frame < this.header.frames - 1;
    this.play.textContent = mid ? "Resume" : "Play strike";
  }
}
