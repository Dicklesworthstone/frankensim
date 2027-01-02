import { barAt, clamp, clock, duration, geometry, noteAt, noteName, rate, timeAt, type Frame, type Row } from "./data";
import type { Player } from "./player";
import type { View } from "./stage";
import { quantum } from "./controls";
import { clearance, slot } from "./reed";
import { peakFrequency, pressureLines } from "../pressureSpectrum";

const amber = "#ffc17d", mint = "#8ce0c8", blue = "#84c7ea", muted = "#96acad";
const label = '11px "JetBrains Mono", monospace';
export function ink(canvas: HTMLCanvasElement) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const ratio = clamp(devicePixelRatio, 1.5, 3);
  const u = Math.round(w * ratio), v = Math.round(h * ratio);
  if (canvas.width !== u || canvas.height !== v) { canvas.width = u; canvas.height = v; }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(u / w, 0, 0, v / h, 0, 0);
  ctx.textAlign = "left";
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

export function waveform(canvas: HTMLCanvasElement, s: Frame, loop?: [number, number]) {
  const draw = ink(canvas);
  if (!draw) return;
  const { ctx: c, w, h } = draw;
  const wave = s.take.listen[s.room].envelope;
  const x = s.time / duration * w;
  if (loop) {
    c.fillStyle = "#60d1b332";
    c.fillRect(loop[0] / duration * w, 0, (loop[1] - loop[0]) / duration * w, h);
  }
  const count = Math.min(wave.length, Math.floor(w / 1.45));
  let max = 0;
  for (const v of wave) max = Math.max(max, v);
  for (let i = 0; i < count; i++) {
    let peak = 0;
    for (let j = Math.floor(i * wave.length / count); j < (i + 1) * wave.length / count; j++)
      peak = Math.max(peak, wave[j]!);
    const size = Math.max(1, (h - 6) * Math.sqrt(peak / Math.max(1, max)));
    const a = w * i / count;
    c.fillStyle = a <= x ? amber : "#81999b";
    c.fillRect(a, (h - size) / 2, w / count - 0.39, size);
  }
  c.fillStyle = amber;
  c.fillRect(x - 0.85, 0, 1.7, h);
  c.beginPath(); c.arc(x, 3.8, 3.8, 0, 2 * Math.PI); c.fill();
}

const visibleTime = (w: number) => clamp(w / 92, 1.7, 8);
export function scoreTime(pos: number, w: number, t: number) {
  return clamp(t + (pos / w - 0.3) * visibleTime(w), 0, duration);
}
export function score(canvas: HTMLCanvasElement, s: Frame) {
  const draw = ink(canvas);
  if (!draw) return;
  const { ctx: c, w, h } = draw;
  const start = scoreTime(0, w, s.time);
  const project = (ms: number) => w * (0.3 + (ms / 1000 - s.time) / visibleTime(w));
  for (let i = barAt(start); i < clock.bars.length; i++) {
    const x = project(1000 * timeAt(i));
    if (x > w) break;
    c.fillStyle = "#ffffff1c"; c.fillRect(x, 0, 1, h);
  }
  for (let i = noteAt(start); i < clock.notes.length; i++) {
    const [a, b, key, join, short] = clock.notes[i]!;
    const x = project(a);
    if (x > w) break;
    const y = (67 - key) * (h - 5) / 26;
    c.fillStyle = s.time * 1000 >= a && s.time * 1000 < b ? amber :
      s.time * 1000 >= b ? "#b0845e" : "#789497";
    const d = (project(b) - x) * (short ? 0.55 : 1);
    c.beginPath(); c.roundRect(x, y, Math.max(1.3, d - (join ? 1.3 : 2)), 4, 1.4); c.fill();
  }
  c.fillStyle = "#ffcc8aab"; c.fillRect(w * 0.3, 0, 1, h);
}

function lens(canvas: HTMLCanvasElement, s: Frame) {
  const draw = ink(canvas);
  if (!draw) return;
  const { ctx: c, w, h } = draw;
  const { mean, rest } = slot(s);
  for (const direction of [1, -1]) {
    c.beginPath();
    for (let i = 0; i <= w; i++) {
      const u = (2 * i / w - 1);
      const opening = clearance(mean * 1e3, rest * 1e3, u);
      const y = h / 2 + direction * opening * (h / 3.15);
      if (!i) c.moveTo(i, y); else c.lineTo(i, y);
    }
    c.strokeStyle = s.version === "gold" ? "#ffdf8b" : "#f5b774";
    c.lineWidth = 1.6; c.stroke();
    c.lineTo(w, direction === 1 ? h : 0); c.lineTo(0, direction === 1 ? h : 0);
    c.fillStyle = s.version === "gold" ? "#efbe4942" : "#d7955642";
    c.fill();
  }
}

type Probe = {
  title: string; unit: string; color: string; explanation: string;
  value: (y: Row) => number; scale: number; decimals?: number;
  view: View; preset?: number; bipolar?: boolean; span?: number; snapshots?: boolean;
};
const mouth: Probe = { title: "Mouth pressure", color: amber, unit: "kPa", scale: 7,
  value: y => y[253]! / 1000, decimals: 2, explanation: "Pressure driving the double reed", view: "Player", preset: 4 };
const wind: Probe = { title: "Lung volume", unit: "L", scale: 4.5, color: mint,
  value: y => 1e3 * (y[60]! + y[61]!), decimals: 2, span: 10, explanation: "Air above the residual volume", view: "Player", preset: 3 };
const bocal: Probe = { title: "Inlet pressure", color: blue, unit: "kPa", scale: 5.5,
  value: y => y[249]! / 1000, decimals: 2, explanation: "RMS over 200 samples at the reed", view: "Bore" };
const force: Probe = { title: "Finger load", unit: "N", scale: 4, color: mint, value: y => {
  let f = 0; for (let i = 2; i < 50; i += 5) f += y[i]!; return f;
}, decimals: 2, explanation: "Combined reaction at ten fingertips", view: "Player", preset: 1 };
const tongue: Probe = { title: "Tongue load", unit: "mN", scale: 300, color: blue,
  value: y => y[50]! * 1e3, explanation: "Contact force on the blades", view: "Reed" };
const wall: Probe = { title: "Wall motion", unit: "nm", scale: 90, color: amber, value: y => {
  let peak = 0; for (let i = 230; i < 246; i++) peak = Math.max(peak, Math.abs(y[i]!)); return peak * 1e9;
}, decimals: 2, explanation: "Largest displacement at 16 stations", view: "Bore" };
const flow: Probe = { title: "Bell flow", unit: "mL/s", scale: 680, color: blue, bipolar: true,
  value: y => y[255]! * 1e6, explanation: "Positive when air moves outward", view: "Flow", preset: 3 };
const power: Probe[] = [
  { title: "Into the reed", unit: "mW", scale: 68, color: amber, value: y => 1e3 * y[246]!,
    decimals: 1, bipolar: true, explanation: "Pressure force × blade velocity", view: "Reed" },
  { title: "Into the bore", unit: "mW", scale: 320, color: mint, value: y => 1e3 * y[247]!,
    decimals: 1, bipolar: true, explanation: "Inlet pressure × volume flow", view: "Bore" },
  { title: "Reed losses", unit: "mW", scale: 60, color: blue, value: y => 1e3 * y[248]!,
    decimals: 1, explanation: "Power dissipated by damping", view: "Power" },
];
export const chartSets: Record<View, [string, Probe[]]> = {
  Instrument: ["Performance", [mouth, force, bocal]],
  Player: ["Breath & touch", [wind, force, tongue]],
  Bore: ["Air column", [bocal, wall, power[1]!]],
  Flow: ["Volume flow", [mouth, power[1]!, flow]],
  Reed: ["Double reed", [mouth, tongue, power[0]!]],
  Power: ["Power transfer", power],
  Spectrum: ["Sound source", [bocal, power[1]!, flow]],
  Hall: ["Radiation", [flow, bocal, wind]],
};

function chimney(i: number): [string, Probe[]] {
  const h = geometry.holes[i]!, span = 1.4, pad = !!h[6];
  const rise = pad ? h[7] * 1000 : 100;
  return [geometry.names[i]!, [
    { title: pad ? "Pad lift" : "Finger lift", color: amber, unit: pad ? "mm" : "%", span,
      scale: rise, decimals: pad ? 2 : 0, value: y => rise * y[66 + i]!, view: "Instrument",
      explanation: pad ? "Clearance above the rim" : "Fraction of full finger travel" },
    { title: "Chimney pressure", color: blue, unit: "kPa", snapshots: true,
      scale: 5.2, decimals: 2, value: y => y[90 + i]! / 1000, view: "Bore",
      explanation: "Last 400 ms · positive in compression" },
    { title: "Hole flow", color: mint, unit: "mL/s", snapshots: true,
      scale: 1600, decimals: 1, value: y => y[114 + i]! * 1e6, view: "Flow",
      explanation: "Last 400 ms · positive outward" },
  ]];
}

// A tone above the field sampling limit would alias into a slow wave.
// Bin by value instead. Expand the neighbourhood of zero for the small
// vents and keep a common horizontal scale across takes and locations.
function spread(c: CanvasRenderingContext2D, s: Frame, p: Probe, w: number, h: number) {
  const interval = s.live ? quantum : 200;
  const last = Math.floor((s.time * rate + 1 + 1e-6) / interval);
  const first = Math.max(1, last - 0.4 * rate / interval + 1);
  const pos = (v: number) => clamp(0.5 + 0.5 * Math.asinh(12 * v / p.scale) / Math.asinh(12));
  const bins = new Uint8Array(49), dx = w / bins.length, base = h - 16;
  for (let i = first; i <= last; i++) {
    const y = s.fields.row(s.take, "body", (i * interval - 1) / rate, i === first);
    if (y) bins[Math.round(pos(p.value(y)) * (bins.length - 1))]!++;
  }
  c.fillStyle = "#a9cacc22";
  c.fillRect(0, base, w, 1); c.fillRect(w / 2, 0, 1, base);
  const peak = Math.max(1, ...bins);
  bins.forEach((n, i) => {
    c.fillStyle = i < 24 ? "#53def5aa" : i > 24 ? "#ff9b48cc" : "#a0b5b6";
    c.fillRect(dx * i + 0.6, base, dx - 1.2, -(base - 8) * n / peak);
  });
  if (s.body) {
    const x = dx / 2 + (w - dx) * pos(p.value(s.body));
    c.fillStyle = "#fff2df"; c.fillRect(x - 0.6, 5, 1.2, base - 5);
    c.beginPath(); c.arc(x, 4, 2.9, 0, 2 * Math.PI); c.fill();
  }
  c.font = label; c.fillStyle = muted;
  c.fillText("−" + p.scale, 0, h - 1);
  c.textAlign = "center"; c.fillText("0", w / 2, h - 1);
  c.textAlign = "right"; c.fillText("+" + p.scale + " " + p.unit, w, h - 1);
}

function graph(c: CanvasRenderingContext2D, s: Frame, probe: Probe, w: number, h: number) {
  if (probe.snapshots) return spread(c, s, probe, w, h);
  const span = probe.span ?? 2.8;
  const sta = s.live ? s.time - span : clamp(s.time - 0.64 * span, 0, duration - span);
  // A seek can land near either end of a page. Request each block
  // needed by the visible history, including the longer lung trace.
  for (let t = sta; t < sta + span; t += s.take.page) s.fields.row(s.take, "body", t, true);
  s.fields.row(s.take, "body", sta + span, true);
  const count = Math.ceil(Math.min(240 * span, w * 1.4));
  const x = (s.time - sta) * w / span;
  const y = (a: number) => probe.bipolar ? h * 0.5 - a * (h - 7) / (2 * probe.scale) :
    (h - 3) - a * (h - 6) / probe.scale;
  c.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    c.fillStyle = i === 2 && probe.bipolar ? "#aaccd051" : "#a9cacc19";
    c.fillRect(0, 2 + i * (h - 5) / 4, w, 0.75);
  }
  c.beginPath();
  let move = true;
  for (let i = 0; i <= count; i++) {
    const f = s.fields.row(s.take, "body", sta + span * i / count);
    if (!f) { move = true; continue; }
    const xx = i * w / count, yy = y(probe.value(f));
    if (move) c.moveTo(xx, yy); else c.lineTo(xx, yy);
    move = false;
  }
  c.strokeStyle = probe.color; c.lineWidth = 1.25; c.stroke();
  c.fillStyle = "#f6ebd96a"; c.fillRect(x, 0, 0.85, h);
  if (s.body) {
    c.beginPath();
    c.arc(x, clamp(y(probe.value(s.body)), 2, h - 3), 3.1, 0, 2 * Math.PI);
    c.fillStyle = probe.color; c.fill();
  }
}

export function readings(view: View, container: HTMLElement, change: (v: View, k?: number) => void, hole?: number) {
  const [title, plots] = hole === undefined ? chartSets[view] : chimney(hole);
  document.getElementById("scope-title")!.textContent = title;
  const nodes = plots.map(p => {
    const button = document.createElement("button");
    button.innerHTML = '<div class="reading"><strong></strong><output></output></div><div class="plot"><canvas></canvas></div><small></small>';
    button.querySelector("strong")!.textContent = p.title;
    button.querySelector("small")!.textContent = p.explanation;
    const output = button.querySelector("output")!;
    output.style.color = p.color;
    button.title = "View " + p.view.toLowerCase();
    button.onclick = () => change(p.view, p.preset);
    return { button, output, canvas: button.querySelector("canvas")!, p };
  });
  container.replaceChildren(...nodes.map(n => n.button));
  const badge = document.querySelector<HTMLElement>("#macro strong")!;
  const icon = document.querySelector<HTMLCanvasElement>("#macro canvas")!;
  const flowCard = document.querySelector<HTMLElement>("#flow strong")!;
  return (s: Frame) => {
    lens(icon, s);
    badge.textContent = s.body ? (slot(s).open * 1e6).toFixed(0) + " µm" : "—";
    flowCard.textContent = s.body ? (s.body[255]! * 1e6).toFixed(1) + " mL/s" : "—";
    if (!container.clientWidth) return;
    for (const { output, canvas, p } of nodes) {
      output.textContent = s.body ? p.value(s.body).toFixed(p.decimals ?? 0) + " " + p.unit : "—";
      const draw = ink(canvas);
      if (draw) graph(draw.ctx, s, p, draw.w, draw.h);
    }
  };
}

const size = 4096, bins = 513;
const transform = pressureLines(size, bins);
function track(sound: Pick<Player, "ear">, t: number, causal: boolean) {
  const pcm = new Float32Array(size);
  const first = Math.round(t * rate) - (causal ? size - 1 : size / 2);
  for (let i = 0; i < size; i++) {
    const v = sound.ear(first + i, 1);
    if (!Number.isFinite(v)) return;
    pcm[i] = v;
  }
  return transform(pcm);
}

// Reuse columns during playback. Each column knows its absolute time,
// ear and take, so moving the playhead backwards cannot leave stale peaks.
export function diagrams(canvas: HTMLCanvasElement, sound: Player) {
  const memo = new Map<number, Float32Array>();
  let stream: Frame["live"];
  let room = "";
  const palette = Array.from({ length: 128 }, (_, j) => {
    const colors = [[15,24,31],[23,63,76],[43,148,151],[151,218,179],[244,178,87],[255,242,208]];
    const u = j * (colors.length - 1) / 127, lo = Math.min(Math.floor(u), colors.length - 2);
    return "rgb(" + colors[lo]!.map((x, k) => Math.round(x + (colors[lo+1]![k]! - x) * (u - lo))).join(",") + ")";
  });
  function db(value: number) { return clamp((20 * Math.log10(Math.max(1e-6, value)) + 96) / 96); }
  return (view: View, s: Frame) => {
    const d = ink(canvas);
    if (!d) return;
    const { ctx: c, w, h } = d;
    const pad = w > 540 ? 34 : 17;
    c.fillStyle = "#19262b"; c.fillRect(0, 0, w, h);
    c.fillStyle = "#fff1d9"; c.font = (w > 500 ? "26" : "20") + "px Fraunces, serif";
    c.fillText(view === "Power" ? "Mechanical power" : "What reaches the ear", pad, 44);
    c.font = label;
    if (view === "Power") {
      c.fillStyle = muted;
      c.fillText("200-sample means · 2.8 s window", pad, 69);
      const stride = (h - 97) / 3;
      power.forEach((p, i) => {
        c.save(); c.translate(pad, 101 + i * stride);
        c.fillStyle = p.color; c.font = "600 14px Inter"; c.fillText(p.title, 0, 0);
        c.font = label; c.textAlign = "right";
        c.fillText(s.body ? p.value(s.body).toFixed(1) + " mW" : "—", w - 2 * pad, 0);
        c.translate(0, 13);
        graph(c, s, p, w - 2 * pad, stride - 51);
        c.restore();
      });
      return;
    }
    const key = s.version + s.room;
    if (key !== room || stream !== s.live) { memo.clear(); room = key; stream = s.live; }
    const ear = s.live ?? sound;
    const spectrum = track(ear, s.time, !!s.live);
    c.fillStyle = muted;
    c.fillText((s.live && !s.live.stereo ? "Direct" : "Right ear") + " · 85 ms Hann · dB re 1 Pa", pad, 69);
    if (!spectrum) {
      c.fillText("Reading pressure…", pad, 99);
      return;
    }
    const peak = peakFrequency(spectrum, rate / size, 5, bins - 2, 0.0001);
    const left = pad + 37, right = w - pad, width = right - left, top = 108;
    const axisH = h * 0.31, base = top + axisH;
    c.fillStyle = amber;
    if (peak) c.fillText("Strongest line   " + peak.toFixed(1) + " Hz", pad, 94);
    for (let i = 0; i <= 4; i++) {
      const y = top + axisH * i / 4;
      c.fillStyle = muted; c.fillText(String(-24 * i), pad, y + 4);
      c.fillStyle = "#ffffff1b"; c.fillRect(left, y, width, 1);
    }
    c.beginPath();
    spectrum.forEach((v, i) => c.lineTo(left + width * i / (bins - 1), base - db(v) * axisH));
    c.strokeStyle = amber; c.lineWidth = 1.4; c.stroke();
    c.fillStyle = muted; c.textAlign = "center";
    for (let i = 0; i <= 6; i += w < 485 ? 2 : 1) c.fillText(i + "k", left + i * width / 6, base + 18);
    const bottom = h - 33, start = base + 37, rows = 131, columns = 147;
    const end = Math.floor(s.time * 48);
    for (let x = 0; x < columns; x++) {
      const k = end + x - columns + 1;
      if (k < 0) continue;
      let lines = memo.get(k);
      if (!lines) {
        lines = track(ear, k / 48, !!s.live);
        if (!lines) continue;
        memo.set(k, lines);
        if (memo.size > columns * 3) memo.delete(memo.keys().next().value!);
      }
      const dx = width / columns, dy = (bottom - start) / rows;
      for (let j = 0; j < rows; j++) {
        const i = Math.round(j * (bins - 3) / (rows - 1));
        const peak = Math.max(lines[i]!, lines[i + 1]!, lines[i + 2]!);
        c.fillStyle = palette[Math.round(db(peak) * 127)]!;
        c.fillRect(left + x * dx, bottom - (j + 1) * dy, dx + 0.7, dy + 0.6);
      }
    }
    c.fillStyle = muted; c.textAlign = "left";
    for (let i = 0; i <= 6; i += 2) c.fillText(i + "k", pad, bottom - (bottom - start) * i / 6);
    c.fillText("−3 s", left, h - 11);
    c.textAlign = "right"; c.fillText("Now", right, h - 11);
  };
}
