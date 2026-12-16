import * as T from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { type WhistleGeometry } from "./engine";
import { buildWhistleModel, type WhistleSceneModel } from "./instrument";

export function drawOn(canvas: HTMLCanvasElement) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const d = Math.min(devicePixelRatio || 1, 2);
  const ctx = canvas.getContext("2d")!;
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) {
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
  }
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export class WhistleStage {
  private renderer?: T.WebGLRenderer;
  private scene = new T.Scene();
  private camera = new T.PerspectiveCamera(27, 1, 1, 4000);
  private pivot = new T.Group();
  private model: WhistleSceneModel;
  private view: "body" | "section" | "labium" = "body";
  private zoom = 1;
  private yaw = -0.32;
  private pitch = 0.28;
  private targetX = 0;
  private targetY = 0;
  private w = 0;
  private h = 0;
  private dirty = true;

  constructor(
    private canvas: HTMLCanvasElement,
    private overlay: HTMLCanvasElement,
    private geom: WhistleGeometry,
  ) {
    this.model = buildWhistleModel(geom);
    const context = canvas.getContext("webgl2", { alpha: true, antialias: true });
    if (!context) {
      return;
    }
    const r = (this.renderer = new T.WebGLRenderer({
      canvas,
      context,
      antialias: true,
      alpha: true,
    }));
    r.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
    r.setClearColor(0, 0);
    r.toneMapping = T.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.08;

    const envGen = new T.PMREMGenerator(r);
    const room = new RoomEnvironment();
    this.scene.environment = envGen.fromScene(room, 0.03).texture;
    this.scene.environmentIntensity = 0.72;
    room.dispose();
    envGen.dispose();

    const key = new T.DirectionalLight(0xfff1d6, 2.4);
    key.position.set(-140, 260, 220);
    const rim = new T.DirectionalLight(0x9ff7ea, 2.1);
    rim.position.set(160, 120, -240);
    const fill = new T.DirectionalLight(0xffd7a3, 1.0);
    fill.position.set(80, -180, 140);
    this.scene.add(key, rim, fill, new T.HemisphereLight(0xfef7e6, 0x2c4240, 0.85), this.pivot);
    this.pivot.add(this.model.group);
    this.home();

    let down: { x: number; y: number; id: number } | undefined;
    canvas.onpointerdown = (e) => {
      if (down) return;
      canvas.setPointerCapture(e.pointerId);
      down = { x: e.clientX, y: e.clientY, id: e.pointerId };
    };
    canvas.onpointermove = (e) => {
      if (down?.id !== e.pointerId) return;
      this.turn(e.clientX - down.x, e.clientY - down.y);
      down.x = e.clientX;
      down.y = e.clientY;
    };
    canvas.onlostpointercapture = () => {
      down = undefined;
    };
    canvas.onwheel = (e) => {
      e.preventDefault();
      this.magnify(Math.exp(-clamp(e.deltaY, -140, 140) * 0.0022));
    };
    canvas.onkeydown = (e) => {
      if (!e.key.startsWith("Arrow")) return;
      e.preventDefault();
      this.turn(
        e.key === "ArrowLeft" ? -18 : e.key === "ArrowRight" ? 18 : 0,
        e.key === "ArrowUp" ? -16 : e.key === "ArrowDown" ? 16 : 0,
      );
    };
  }

  replace(g: WhistleGeometry): void {
    this.geom = g;
    this.pivot.remove(this.model.group);
    this.model.dispose();
    this.model = buildWhistleModel(g);
    this.model.setCutaway(this.view !== "body");
    this.pivot.add(this.model.group);
    this.dirty = true;
  }

  setView(view: "body" | "section" | "labium"): void {
    this.view = view;
    this.model.setCutaway(view !== "body");
    this.home();
  }

  home(): void {
    this.zoom = 1;
    if (this.view === "body") {
      this.yaw = -0.26;
      this.pitch = 0.34;
      this.targetX = 0;
      this.targetY = 0;
    } else if (this.view === "section") {
      this.yaw = 0.0;
      this.pitch = 0.05;
      this.targetX = -45;
      this.targetY = 1;
    } else {
      // Tight sagittal close-up on the tapered windway, 5.3 mm window, 25° labium, and live jet!
      this.yaw = 0.0;
      this.pitch = 0.02;
      this.targetX = this.model.originOffsetMm + 2;
      this.targetY = 3.2;
    }
    this.dirty = true;
  }

  private turn(dx: number, dy: number): void {
    this.yaw = clamp(this.yaw + dx * 0.006, -1.45, 1.45);
    this.pitch = clamp(this.pitch + dy * 0.006, -1.2, 1.3);
    this.dirty = true;
  }

  magnify(factor: number): void {
    this.zoom = clamp(this.zoom * factor, 0.55, 4.5);
    this.dirty = true;
  }

  render(s: Float32Array): void {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    if (w < 1 || h < 1 || !this.renderer) return;
    const resize = this.w !== w || this.h !== h;
    if (resize) {
      this.w = w;
      this.h = h;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    }

    this.model.update(s, this.geom);

    const baseDist = this.view === "labium" ? 96 : this.view === "section" ? 410 : 590;
    const dist = baseDist / this.zoom;
    const cx = this.targetX + dist * Math.sin(this.yaw) * Math.cos(this.pitch);
    const cy = this.targetY + dist * Math.sin(this.pitch);
    const cz = dist * Math.cos(this.yaw) * Math.cos(this.pitch);
    this.camera.position.set(cx, cy, cz);
    this.camera.lookAt(this.targetX, this.targetY, 0);
    this.camera.updateMatrixWorld();

    this.renderer.render(this.scene, this.camera);
    this.drawLabels();
    this.dirty = false;
  }

  private drawLabels(): void {
    const { ctx, w, h } = drawOn(this.overlay);
    const ox = this.model.originOffsetMm;
    const callouts: { pos: T.Vector3; text: string; dy: number }[] =
      this.view === "labium"
        ? [
            { pos: new T.Vector3(ox - 15, 7.8, 0), text: "Tapered windway (2.00→1.48 mm)", dy: -22 },
            { pos: new T.Vector3(ox, 9.5, 0), text: "Window (5.3×8.0 mm)", dy: -26 },
            { pos: new T.Vector3(ox + 6.5, 6.2, 0), text: "25° Labium wedge (11 mm)", dy: -22 },
            { pos: new T.Vector3(ox - 6.5, -5.0, 0), text: "8 mm upstream pocket", dy: 24 },
          ]
        : [
            { pos: new T.Vector3(ox - 6, 10, 0), text: "Fipple & 25° labium", dy: -16 },
            { pos: new T.Vector3(ox + 150, 8, 0), text: "6 drilled holes · 0.30 mm brass wall", dy: -18 },
            { pos: new T.Vector3(ox + this.geom.length * 1000, -7, 0), text: "Unflanged open foot", dy: 20 },
          ];

    ctx.font = '500 11px "Inter Variable", system-ui, sans-serif';
    ctx.textAlign = "center";
    const v = new T.Vector3();
    for (const c of callouts) {
      v.copy(c.pos).project(this.camera);
      if (v.z > 1) continue;
      const sx = (v.x * 0.5 + 0.5) * w;
      const sy = (-v.y * 0.5 + 0.5) * h;
      if (sx < 40 || sx > w - 40 || sy < 18 || sy > h - 18) continue;
      const ly = clamp(sy + c.dy, 16, h - 12);
      ctx.strokeStyle = "rgba(182, 224, 214, 0.38)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx, ly + (c.dy < 0 ? 4 : -10));
      ctx.stroke();

      ctx.fillStyle = "rgba(11, 17, 20, 0.72)";
      const tw = ctx.measureText(c.text).width + 12;
      ctx.fillRect(sx - tw / 2, ly - 10, tw, 16);
      ctx.fillStyle = "#d9ebe5";
      ctx.fillText(c.text, sx, ly + 2);
    }
  }
}
