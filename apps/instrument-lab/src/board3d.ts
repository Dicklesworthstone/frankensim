import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { dpr } from "./util";
import { drawing, grain } from "./steinwayCraft";

export interface ScaleRow { midi: number; unison: number; L: number; mu: number; T: number; EI: number; B: number; f1: number; strike: number; hammer_kg: number; felt_m: number; duplex_m: number; detune_cents: number }
export interface PianoModel {
  scale_et: ScaleRow[];
  scale_stretch: ScaleRow[];
  scale_raw: ScaleRow[];
  board: { nodes: number[]; tris: number[]; thickness_m: number[]; bridge_stations: Record<string, [number, number]> };
  board_obj: { vertices: number[]; groups: Record<string, number[]> };
  board_modes_400: number[];
}

/** The Model D's exported mesh and the stations where strings drive it. */
export class BoardView {
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(34, 4 / 3, 0.05, 30);
  private readonly center = new THREE.Vector3();
  private readonly strikes = new THREE.BufferGeometry();
  private visible = false;
  private raf = 0;
  private renderer?: THREE.WebGLRenderer;

  constructor(private readonly stage: HTMLElement, private readonly model: PianoModel) {}

  mount(): boolean {
    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      this.stage.insertAdjacentHTML("beforeend", '<div class="stage-note">WebGL is unavailable. Follow the performance on the keyboard below.</div>');
      return false;
    }
    const r = this.renderer;
    r.setPixelRatio(dpr());
    r.toneMapping = THREE.AgXToneMapping;
    r.toneMappingExposure = 1.2;
    // Both sides are rigid. Only the camera and the score markers move.
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    r.shadowMap.autoUpdate = false;
    r.shadowMap.needsUpdate = true;
    this.stage.prepend(r.domElement);
    const markers = this.build();
    this.camera.up.set(0, 0, 1);
    const controls = new OrbitControls(this.camera, r.domElement);
    // Favour the wide end of the asymmetric panel in both views.
    controls.target.copy(this.center).add(new THREE.Vector3(0.14, -0.13, 0));
    controls.enablePan = false;
    controls.minDistance = 1.2;
    controls.maxDistance = 6;
    const flip = this.stage.querySelector<HTMLButtonElement>("#hero-flip")!;
    const front = () => this.camera.position.z >= this.center.z;
    const pose = (bridges: boolean) => {
      const distance = 3.05 * Math.max(1, 1.29 / this.camera.aspect);
      this.camera.position.set(1, -0.24, bridges ? 0.85 : -0.85).setLength(distance).add(controls.target);
      controls.update();
    };
    flip.hidden = false;
    flip.onclick = () => pose(!front());
    controls.addEventListener("change", () => {
      markers.visible = front();
      const label = front() ? "Show ribs" : "Show bridges";
      if (flip.textContent !== label) flip.textContent = label;
      this.invalidate();
    });
    new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = this.stage;
      if (!w || !h) return;
      r.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.invalidate();
    }).observe(this.stage);
    this.camera.aspect = this.stage.clientWidth / this.stage.clientHeight;
    pose(true);
    new IntersectionObserver(([entry]) => {
      this.visible = !!entry?.isIntersecting;
      this.invalidate();
    }).observe(this.stage);
    document.addEventListener("visibilitychange", () => this.invalidate());
    r.domElement.addEventListener("webglcontextrestored", () => {
      r.shadowMap.needsUpdate = true;
      this.invalidate();
    });
    return true;
  }

  private build(): THREE.Points {
    const { vertices, groups } = this.model.board_obj;
    const pos = new THREE.Float32BufferAttribute(vertices, 3);
    new THREE.Box3().setFromBufferAttribute(pos).getCenter(this.center);
    // Same spruce grain direction as the concert grand. Share the texture
    // and the position/UV buffers across the four batches.
    const wood = grain(0xedb97b, 1.5, 1.3, 0.47, true);
    const c = Math.cos(2.245537269), s = Math.sin(2.245537269);
    const uv = new THREE.BufferAttribute(new Float32Array(2 * pos.count), 2);
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i);
      uv.setXY(i, x * c + y * s, y * c - x * s);
    }
    const batches: Record<string, number[]> = { panel: [], rib: [], bridge: [], bar: [] };
    for (const [name, indices] of Object.entries(groups)) {
      const kind = name.includes("panel") ? "panel" : name.includes("rib") ? "rib" : name.includes("bridge") ? "bridge" : "bar";
      for (const index of indices) batches[kind]!.push(index);
    }
    for (const [kind, tint] of Object.entries({ panel: 0xffffff, rib: 0xeadaca, bridge: 0xc38d67, bar: 0xb48567 })) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", pos);
      g.setAttribute("uv", uv);
      g.setIndex(batches[kind]!);
      g.computeVertexNormals();
      const m = wood.clone();
      m.color.setHex(tint);
      m.side = THREE.DoubleSide;
      m.flatShading = true;
      const mesh = new THREE.Mesh(g, m);
      mesh.castShadow = mesh.receiveShadow = true;
      this.scene.add(mesh);
    }
    this.scene.add(new THREE.HemisphereLight(0xfff4df, 0xd3e1ff, 0.68));
    const fill = new THREE.DirectionalLight(0xc3ddff, 0.95);
    fill.position.set(2, -1, 0.1).add(this.center);
    fill.target.position.copy(this.center);
    this.scene.add(fill, fill.target);
    for (const side of [1, -1]) {
      const key = new THREE.DirectionalLight(0xffe7ca, 5.8);
      key.target.position.copy(this.center);
      key.position.set(-1.93, -1.3, 1.05 * side).add(this.center);
      key.castShadow = true;
      key.shadow.mapSize.set(1024, 1024);
      Object.assign(key.shadow.camera, { left: -1.35, right: 1.35, bottom: -1.35, top: 1.35, near: 0.1, far: 6 });
      key.shadow.camera.updateProjectionMatrix();
      key.shadow.bias = -0.00014;
      key.shadow.normalBias = 0.001;
      key.shadow.radius = 4;
      this.scene.add(key, key.target);
    }

    // Mark the 88 actual bridge stations. No inferred string layout.
    const dots: number[] = [];
    for (const { midi } of this.model.scale_et) {
      const p = this.model.board.bridge_stations[midi];
      if (p) dots.push(p[0], p[1], 0.052);
    }
    const stations = new THREE.BufferGeometry();
    stations.setAttribute("position", new THREE.Float32BufferAttribute(dots, 3));
    const map = drawing(64, 64, (p) => {
      p.fillStyle = "#20140f";
      p.beginPath(); p.arc(32, 32, 31, 0, 2 * Math.PI); p.fill();
      p.fillStyle = "#fff";
      p.beginPath(); p.arc(32, 32, 24, 0, 2 * Math.PI); p.fill();
    });
    const pin = { map, sizeAttenuation: false, toneMapped: false, alphaTest: 0.45 };
    this.scene.add(new THREE.Points(stations, new THREE.PointsMaterial({ ...pin, depthWrite: false, color: 0xf7eddc, size: 3 })));
    for (const name of ["position", "color"]) this.strikes.setAttribute(name, new THREE.BufferAttribute(new Float32Array(dots.length), 3));
    this.strikes.setDrawRange(0, 0);
    // The score is an overlay on the bridge face. Give a full disc to a
    // held key even when its footprint spans the edge of the bridge.
    const strikes = new THREE.Points(this.strikes, new THREE.PointsMaterial({ ...pin, vertexColors: true, size: 10, depthTest: false }));
    strikes.frustumCulled = false;
    strikes.renderOrder = 1;
    this.scene.add(strikes);
    return strikes;
  }

  setActivity(down: ReadonlySet<number>, sustained: ReadonlySet<number>): void {
    const pos = this.strikes.getAttribute("position"), color = this.strikes.getAttribute("color");
    if (!pos) return;
    let n = 0;
    for (const keys of [down, sustained]) {
      const tint = new THREE.Color(keys === down ? 0xffcb42 : 0x54f8df);
      for (const midi of keys) {
        const p = this.model.board.bridge_stations[midi];
        if (!p) continue;
        pos.setXYZ(n, p[0], p[1], 0.052);
        color.setXYZ(n++, tint.r, tint.g, tint.b);
      }
    }
    this.strikes.setDrawRange(0, n);
    pos.needsUpdate = color.needsUpdate = true;
    this.invalidate();
  }

  private invalidate(): void {
    if (this.raf || !this.visible || document.hidden) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0;
      if (this.visible && !document.hidden && !this.renderer?.getContext().isContextLost()) {
        this.renderer?.render(this.scene, this.camera);
      }
    });
  }
}
