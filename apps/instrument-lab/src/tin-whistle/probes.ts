import {
  BORE_NODES,
  BORE_START,
  HALF_WIDTH_IDX,
  HOLES,
  JET_POINTS,
  JET_START,
  LIFT_START,
  type CsgSlice,
  type SpectrumReadout,
  type WhistleGeometry,
} from "./engine";
import { drawOn } from "./stage";

export const get = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T;

const AMBER = "#efb96c";
const MINT = "#74ebd5";
const CYAN = "#63d2ff";

const fmt = (v: number, d = 1) => v.toFixed(d).replace(/^-0(?:\.0+)?$/, (x) => x.slice(1));

interface ForceRow {
  bar: HTMLElement;
  value: HTMLOutputElement;
  scaleMn: number;
}

export class WhistleProbes {
  private rows: ForceRow[];
  private boreCanvas = get<HTMLCanvasElement>("bore-scope");
  private labiumCanvas = get<HTMLCanvasElement>("labium-scope");
  private spectrumCanvas = get<HTMLCanvasElement>("spectrum-scope");
  private csgBitmap?: HTMLCanvasElement;

  constructor(csg: CsgSlice) {
    const defs: [string, number][] = [
      ["Breath windway", 12.0],
      ["Jet-cut dipole", 3.5],
      ["Bore pressure", 45.0],
      ["Howe vortex edge", 1.8],
      ["Turbulence chiff", 1.5],
      ["Window radiation", 6.0],
      ["Net plug inertia", 16.0],
    ];
    const host = get("forces");
    host.replaceChildren();
    this.rows = defs.map(([name, scaleMn]) => {
      const row = document.createElement("div");
      row.className = "force";
      row.innerHTML = `<span>${name}</span><span class="bar"><i></i></span><output>0.0</output>`;
      host.append(row);
      return {
        bar: row.querySelector("i")!,
        value: row.querySelector("output")!,
        scaleMn,
      };
    });
    this.setCsgSlice(csg);
  }

  /** Rasterize the Rust WASM 3D CSG F-rep sagittal slice into an offscreen bitmap once per config. */
  setCsgSlice(slice: CsgSlice): void {
    const off = document.createElement("canvas");
    off.width = slice.nx;
    off.height = slice.ny;
    const ctx = off.getContext("2d")!;
    const img = ctx.createImageData(slice.nx, slice.ny);
    const d = img.data;
    for (let iy = 0; iy < slice.ny; iy++) {
      // Flip y so +y (top of whistle / labium) points upward on screen.
      const srcY = slice.ny - 1 - iy;
      for (let ix = 0; ix < slice.nx; ix++) {
        const code = slice.data[srcY * slice.nx + ix]!;
        const p = (iy * slice.nx + ix) * 4;
        if (code === 1) {
          // Solid molded plastic fipple
          d[p] = 28;
          d[p + 1] = 84;
          d[p + 2] = 73;
          d[p + 3] = 240;
        } else if (code === 2) {
          // Solid 0.30 mm brass wall
          d[p] = 216;
          d[p + 1] = 169;
          d[p + 2] = 74;
          d[p + 3] = 250;
        } else if (code === 3) {
          // Internal acoustic air cavity (windway, pocket, window, bore)
          d[p] = 14;
          d[p + 1] = 28;
          d[p + 2] = 34;
          d[p + 3] = 220;
        } else {
          // Exterior room air
          d[p] = 7;
          d[p + 1] = 11;
          d[p + 2] = 14;
          d[p + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    this.csgBitmap = off;
  }

  paint(s: Float32Array, geom: WhistleGeometry, csg: CsgSlice, spec: SpectrumReadout): void {
    this.paintBore(s, geom);
    this.paintLabium(s, geom, csg);
    this.paintSpectrum(spec);

    // Live aeroacoustic metrics (compare Q directly to Davies 2006 measured 6.2 L/min on D5!)
    const uCore = s[3] ?? 0;
    const reH = s[4] ?? 0;
    const qLpm = (s[5] ?? 0) * 60_000;
    get("jet-speed").textContent = `${fmt(uCore, 1)} m/s`;
    get("jet-re").textContent = `Re ${Math.round(reH)}`;
    get("jet-flow").textContent = `${fmt(qLpm, 2)} L/min`;

    // 7 live physical forces in milliNewtons [mN] from Newton's 2nd law on the mouth air plug.
    const forcesN = [
      s[8] ?? 0,  // Breath windway drive
      s[10] ?? 0, // Jet-cut dipole
      s[9] ?? 0,  // Bore back-pressure
      s[11] ?? 0, // Howe vortex edge
      s[12] ?? 0, // Turbulence chiff
      s[13] ?? 0, // Window radiation reaction
      s[14] ?? 0, // Net plug acceleration force
    ];
    this.rows.forEach(({ bar, value, scaleMn }, i) => {
      const vMn = forcesN[i]! * 1000;
      const frac = Math.min(50, (Math.abs(vMn) / scaleMn) * 50);
      bar.style.left = (vMn >= 0 ? 50 : 50 - frac) + "%";
      bar.style.width = frac + "%";
      const col = i === 0 ? CYAN : vMn >= 0 ? MINT : AMBER;
      bar.style.backgroundColor = col;
      value.textContent = fmt(vMn, 2);
      value.style.color = col;
    });
  }

  private paintBore(s: Float32Array, geom: WhistleGeometry): void {
    const { ctx, w, h } = drawOn(this.boreCanvas);
    let maxAbs = 0;
    for (let i = 0; i < BORE_NODES; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(s[BORE_START + i] ?? 0));
    }
    const range = Math.max(400, Math.ceil(maxAbs / 200) * 200);
    get("bore-scale").textContent = `±${(range / 1000).toFixed(2)} kPa`;
    const yOf = (p: number) => h * (0.5 - (0.44 * p) / range);

    // Subtle acoustic grid
    ctx.strokeStyle = "rgba(182, 224, 214, 0.10)";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      ctx.moveTo(0, (h * i) / 4);
      ctx.lineTo(w, (h * i) / 4);
    }
    for (let i = 0; i <= 12; i++) {
      ctx.moveTo((w * i) / 12, 0);
      ctx.lineTo((w * i) / 12, h);
    }
    ctx.stroke();

    // Open tone-hole node markers along the 267.3 mm bore
    for (let j = 0; j < HOLES; j++) {
      const lift = s[LIFT_START + j] ?? 0;
      const xPx = (geom.holes[j]!.x / geom.length) * w;
      ctx.fillStyle = lift > 0.05 ? `rgba(116, 235, 213, ${0.15 + 0.4 * lift})` : "rgba(255,255,255,0.08)";
      ctx.fillRect(xPx - 1.2, 0, 2.4, h);
    }

    const wave = new Path2D();
    for (let i = 0; i < BORE_NODES; i++) {
      const x = (w * i) / (BORE_NODES - 1);
      const y = yOf(s[BORE_START + i] ?? 0);
      if (i === 0) wave.moveTo(x, y);
      else wave.lineTo(x, y);
    }
    const fill = new Path2D(wave);
    fill.lineTo(w, h / 2);
    fill.lineTo(0, h / 2);
    fill.closePath();

    for (const sign of [1, -1]) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, h / 2, w, (-sign * h) / 2);
      ctx.clip();
      const col = sign > 0 ? AMBER : MINT;
      ctx.fillStyle = col + "38";
      ctx.fill(fill);
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.stroke(wave);
      ctx.restore();
    }
    ctx.fillStyle = "rgba(217, 235, 229, 0.32)";
    ctx.fillRect(0, h / 2, w, 1);
  }

  /**
   * Paint the EXACT Rust CSG F-rep sagittal slice of the Clare D mouthpiece
   * overlaid with the live 25-node Bickley jet centerline, spreading shear layer,
   * Howe vortex eddy at the 25° bevel, and live physical force vectors!
   */
  private paintLabium(s: Float32Array, geom: WhistleGeometry, csg: CsgSlice): void {
    const { ctx, w, h } = drawOn(this.labiumCanvas);
    if (this.csgBitmap) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.csgBitmap, 0, 0, w, h);
    }

    const toX = (xm: number) => ((xm - csg.x0) / (csg.x1 - csg.x0)) * w;
    const toY = (ym: number) => (1 - (ym - csg.y0) / (csg.y1 - csg.y0)) * h;

    const uCore = s[3] ?? 0;
    const jetStrength = Math.min(1, uCore / 18);
    const yJet0 = geom.yLabium - geom.labiumOffset;
    const xExit = -0.5 * geom.windowLength;
    const xLab = 0.5 * geom.windowLength;
    const b0 = 0.45 * geom.flueDepthExit;

    // 1. Luminous windway velocity core inside the 2.00->1.48 mm tapered channel.
    if (jetStrength > 0.02) {
      const grad = ctx.createLinearGradient(toX(xExit - geom.flueLength), 0, toX(xExit), 0);
      grad.addColorStop(0, `rgba(99, 210, 255, ${0.15 * jetStrength})`);
      grad.addColorStop(1, `rgba(116, 235, 213, ${0.55 * jetStrength})`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(toX(xExit - geom.flueLength), toY(yJet0 + 0.5 * geom.flueDepthEntry));
      ctx.lineTo(toX(xExit), toY(yJet0 + 0.5 * geom.flueDepthExit));
      ctx.lineTo(toX(xExit), toY(yJet0 - 0.5 * geom.flueDepthExit));
      ctx.lineTo(toX(xExit - geom.flueLength), toY(yJet0 - 0.5 * geom.flueDepthEntry));
      ctx.closePath();
      ctx.fill();
    }

    // 2. Live 25-node spreading Bickley jet envelope & oscillating centerline!
    const topPts: [number, number][] = [];
    const botPts: [number, number][] = [];
    const midPts: [number, number][] = [];
    for (let k = 0; k < JET_POINTS; k++) {
      const frac = k / (JET_POINTS - 1);
      const xm = xExit + frac * geom.windowLength;
      const eta = (s[JET_START + k] ?? 0) * 1.45;
      const bk = b0 + 0.0875 * (frac * geom.windowLength);
      const ym = yJet0 + eta;
      midPts.push([toX(xm), toY(ym)]);
      topPts.push([toX(xm), toY(ym + bk)]);
      botPts.push([toX(xm), toY(ym - bk)]);
    }

    ctx.beginPath();
    topPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    for (let i = botPts.length - 1; i >= 0; i--) ctx.lineTo(botPts[i]![0], botPts[i]![1]);
    ctx.closePath();
    ctx.fillStyle = `rgba(116, 235, 213, ${0.18 + 0.36 * jetStrength})`;
    ctx.fill();

    ctx.beginPath();
    midPts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.strokeStyle = "#d9fff8";
    ctx.lineWidth = 2.0;
    ctx.stroke();

    // 3. Highlight the sharp 25° labium tip and live Howe shed vortex curl!
    const lx = toX(xLab);
    const ly = toY(geom.yLabium);
    const fVortex = s[11] ?? 0;
    const vRad = Math.min(18, Math.abs(fVortex) * 18_000);
    if (vRad > 1.5) {
      ctx.save();
      ctx.strokeStyle = fVortex >= 0 ? AMBER : CYAN;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(lx + 4, ly + (fVortex >= 0 ? -5 : 6), vRad * 0.65, 0, Math.PI * 1.65);
      ctx.stroke();
      ctx.restore();
    }

    // Crisp dot marking exact 25° labium edge.
    ctx.fillStyle = "#ffe29a";
    ctx.beginPath();
    ctx.arc(lx, ly, 2.6, 0, Math.PI * 2);
    ctx.fill();

    // 4. Live signed 2D force vector arrows (Jet-Cut Dipole & Bore Pressure)
    const drawArrow = (x: number, y: number, dx: number, dy: number, color: string) => {
      const len = Math.hypot(dx, dy);
      if (len < 3) return;
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.atan2(dy, dx));
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(len - 5, 0);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(len, 0);
      ctx.lineTo(len - 7, -3.5);
      ctx.lineTo(len - 7, 3.5);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };
    const jetForcePx = Math.max(-28, Math.min(28, (s[10] ?? 0) * 16_000));
    const boreForcePx = Math.max(-28, Math.min(28, (s[9] ?? 0) * 800));
    drawArrow(lx + 10, ly, 0, -jetForcePx, MINT);
    drawArrow(toX(0), toY(0), 0, -boreForcePx, AMBER);

    // Subtle micro-labels
    ctx.font = '500 10px "Inter Variable", system-ui, sans-serif';
    ctx.fillStyle = "rgba(217, 235, 229, 0.78)";
    ctx.fillText("Windway (CSG)", 8, 14);
    ctx.fillText("25° Labium", lx + 6, 14);
    ctx.fillStyle = "rgba(182, 224, 214, 0.60)";
    ctx.fillText("8 mm pocket", toX(-0.011), h - 7);
    ctx.fillText("Brass bore", toX(0.011), h - 7);
    void HALF_WIDTH_IDX;
  }

  private paintSpectrum(spec: SpectrumReadout): void {
    const { ctx, w, h } = drawOn(this.spectrumCanvas);
    const bins = spec.binsDb;
    const minDb = -95;
    const maxDb = -5;
    const yOf = (db: number) => h * (1 - Math.max(0, Math.min(1, (db - minDb) / (maxDb - minDb))));

    // Gridlines at 1, 2, 3, 4, 5 kHz
    ctx.strokeStyle = "rgba(182, 224, 214, 0.10)";
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    for (let khz = 1; khz < 6; khz++) {
      const x = (khz * 1000 / spec.maxHz) * w;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    ctx.stroke();

    // Mark emergent harmonics H1..H5 if a tone is locked
    if (spec.pitchHz > 200) {
      ctx.font = '600 9.5px "Inter Variable", system-ui, sans-serif';
      for (let k = 1; k <= 5; k++) {
        const fk = k * spec.pitchHz;
        if (fk >= spec.maxHz) break;
        const x = (fk / spec.maxHz) * w;
        ctx.strokeStyle = k === 2 ? "rgba(239, 185, 108, 0.42)" : "rgba(116, 235, 213, 0.28)";
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
        ctx.fillStyle = k === 2 ? AMBER : MINT;
        ctx.fillText(`H${k}`, x + 3, 11);
      }
    }

    // Spectrum curve
    ctx.beginPath();
    for (let i = 0; i < bins.length; i++) {
      const x = (i / (bins.length - 1)) * w;
      const y = yOf(bins[i]!);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = MINT;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    ctx.fillStyle = "rgba(116, 235, 213, 0.16)";
    ctx.fill();

    // Live HNR + H2/H3 metrics readout
    get("hnr-readout").textContent = spec.pitchHz > 0 ? `HNR ${fmt(spec.hnrDb, 1)} dB` : "HNR — dB";
    get("h2-readout").textContent = spec.pitchHz > 0 ? `H2 ${fmt(spec.h2Db, 1)} dB` : "H2 —";
    get("h3-readout").textContent = spec.pitchHz > 0 ? `H3 ${fmt(spec.h3Db, 1)} dB` : "H3 —";
  }
}
