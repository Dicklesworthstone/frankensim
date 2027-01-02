import { clamp, duration, rate, type Frame } from "./data";
import { ink } from "./plots";
import { clearance } from "./reed";

const honey = "#ffbd73", green = "#77dec1", blue = "#79c7fb", rose = "#ee917c";
const inkWhite = "#fff3de", muted = "#9eb9ba", mono = '"JetBrains Mono", monospace';
export type Range = { start: number; steps: number; hz: number; left: number; width: number };
export type Selection = { range: Range; min?: number; max?: number };

export function sampleAt(x: number, window: Range) {
  const t = clamp((x - window.left) / window.width);
  return (window.start + Math.round(t * window.steps)) / window.hz;
}

// All paths use one integer clock. Use the six integration substeps in
// the opening second. Elsewhere use the recorded audio-frame boundary.
// Retain the original time window under the finger during a drag.
export function traceCycle(canvas: HTMLCanvasElement, s: Frame, ms: number, held?: Range): Selection | undefined {
  const draw = ink(canvas);
  if (!draw) return;
  const { ctx: c, w, h } = draw;
  const fine = !s.live && (held ? held.hz > rate : s.time < 1);
  const loadsAvailable = fine || !!s.live;
  const hz = fine ? 6 * rate : rate, track = loadsAvailable ? "onset" : "tip";
  const pad = w < 520 ? 13 : 24, left = pad + 29;
  const side = w > 715 ? clamp(w * 0.26, 208, 340) : 0;
  const width = w - left - pad - side;
  const count = s.live ? Infinity : (fine ? 1 : duration) * hz;
  const index = clamp(Math.floor(s.time * hz + 1e-6), 0, count - 1);
  const steps = held?.steps ?? Math.round(hz * ms / 1000);
  // A drag just after 1 s uses the audio-rate clock. Keep that window
  // on its side of the boundary so release doesn't change its clock.
  const start = s.live ? index - steps
    : held?.start ?? clamp(index - Math.floor(steps / 2), fine ? 0 : hz, count - steps - 1);
  const range = { start, steps, hz, left, width };
  const now = index - start, px = (i: number) => left + width * i / steps;
  const footer = h - 92, top = w < 610 ? 102 : 87;
  const band = (footer - top) / 3;
  const shade = c.createLinearGradient(0, 0, w, h);
  shade.addColorStop(0, "#1b2c31"); shade.addColorStop(1, "#0f191e");
  c.fillStyle = shade;
  c.fillRect(0, 0, w, h);
  function text(label: string, x: number, y: number, color: string, align: CanvasTextAlign = "left", font = "11px " + mono) {
    c.fillStyle = color; c.font = font; c.textAlign = align; c.fillText(label, x, y);
  }
  const stamp = (index / hz * 1000).toFixed(fine ? 4 : 3) + " ms";
  const clock = fine ? "288 kHz" : "48 kHz";
  if (w >= 610) {
    text("The reed cycle", pad, 39, inkWhite, "left", "25px Fraunces");
    text(stamp + "   ·   " + clock, pad, 60, muted);
  } else text(stamp + "  ·  " + clock, pad, 68, muted);
  s.fields.row(s.take, track, start / hz, true);
  s.fields.row(s.take, track, (start + steps) / hz, true);
  const fields = Array.from({ length: 4 }, () => new Float32Array(steps + 1));
  const [height, flow, pressure, raw] = fields as [Float32Array, Float32Array, Float32Array, Float32Array];
  let min = 0, max = 0;
  for (let j = 0; j <= steps; j++) {
    const row = s.fields.row(s.take, track, (start + j) / hz);
    if (!row) {
      text("Reading the reed…", pad, h / 2, muted);
      return { range };
    }
    raw[j] = row[1]! * 1e6;
    height[j] = row[2]! * 1e6;
    flow[j] = row[loadsAvailable ? 11 : 5]! * 1e6;
    pressure[j] = row[0]! / 1000;
    if (raw[j]! < raw[min]!) min = j;
    if (raw[j]! > raw[max]!) max = j;
  }
  function dot(x: number, y: number, color: string) {
    c.fillStyle = color; c.strokeStyle = "#112128"; c.lineWidth = 1.5;
    c.beginPath(); c.arc(x, y, 4, 0, Math.PI * 2); c.fill(); c.stroke();
  }
  const right = left + width;
  const divs = w < 510 ? 4 : 6;
  for (let j = 0; j <= divs; j++) {
    const x = px(steps * j / divs);
    c.fillStyle = "#b5dad923"; c.fillRect(x, top + 2, 0.8, footer - top);
    const dt = (steps * j / divs - now) / hz * 1000;
    text((dt > 0 ? "+" : "") + Number(dt.toFixed(2)) + (j === divs ? " ms" : ""), x, footer + 17, muted,
      j === divs ? "right" : j === 0 ? "left" : "center", "10px " + mono);
  }
  c.fillStyle = "#fff1c598"; c.fillRect(px(now) - 0.5, top + 2, 1, footer - top);
  function signal(i: number, values: Float32Array, title: string, unit: string, color: string, low: number, high: number) {
    const bounds = (limit: number, peak: number) => peak / limit > 1
      ? limit * 2 ** Math.ceil(Math.log2(peak / limit)) : limit;
    high = bounds(high, Math.max(...values, i === 0 ? raw[max]! : 0));
    low = bounds(low, Math.min(...values, i === 0 ? raw[min]! : 0));
    const head = top + i * band, base = head + band - (i === 2 ? 0 : 28);
    const y = (x: number) => base - (base - head - 4) * (x - low) / (high - low);
    text(title, left, head - 5, color, "left", "580 12px Inter");
    text(values[now]!.toFixed(i === 2 ? 2 : 1) + " " + unit, right, head - 5, color, "right");
    const tick = i === 0 && w < 510 ? [high, 0] : [high, low];
    for (const n of tick) {
      text(String(n), left - 7, y(n) + 3, muted, "right", "10px " + mono);
      c.fillStyle = "#cadeed20"; c.fillRect(left, y(n), width, 0.7);
    }
    c.fillStyle = "#cadeed45"; c.fillRect(left, y(0), width, 0.9);
    function curve(samples: Float32Array, tint: string) {
      c.beginPath();
      for (let j = 0; j <= steps; j++) c.lineTo(px(j), y(samples[j]!));
      c.lineWidth = 1.4; c.strokeStyle = tint; c.stroke();
    }
    if (i === 0) curve(raw, rose);
    curve(values, color);
    dot(px(now), y(values[now]!), color);
  }
  signal(0, height, "Open height", "µm", honey, -200, 800);
  signal(1, flow, "Jet flow", "mL/s", green, -100, 400);
  signal(2, pressure, "Inlet pressure", "kPa", blue, -12, 12);
  const current = s.fields.row(s.take, track, index / hz)!;
  const share = clamp(current[3]!);
  const detail = share === 0 ? "Closed" : (100 * share).toFixed(1) + "% open";
  if (side) {
    const x = right + 34, edge = w - pad, span = edge - x, mid = x + span / 2;
    text("Across the tip", x, top - 5, inkWhite, "left", "580 12px Inter");
    text(detail, edge, top - 5, honey, "right");
    const radius = Math.min(band * 0.32, 42);
    const ref = top + 4 + radius;
    for (const sign of [-1, 1]) {
      c.beginPath();
      for (let j = 0; j <= span; j++) {
        const u = 2 * j / span - 1;
        const gap = clearance(current[1]! * 1e3, current[4]! * 1e3, u);
        c.lineTo(x + j, ref + sign * gap * radius * 0.76);
      }
      c.strokeStyle = honey; c.lineWidth = 1.35; c.stroke();
      c.lineTo(edge, ref + sign * radius); c.lineTo(x, ref + sign * radius);
      c.fillStyle = "#ffc38323"; c.fill();
    }
    const gap = raw[now]!;
    text("Signed gap", x, ref + radius + 18, rose);
    text(gap.toFixed(1) + " µm", edge, ref + radius + 18, rose, "right");
    const begin = ref + radius + 53;
    if (loadsAvailable) {
      text("Blade forces", x, begin, inkWhite, "left", "580 12px Inter");
      text("mN", edge, begin, muted, "right");
      const loads = ["Pressure", "Spring", "Damping", "Contact", "Tongue"];
      const half = span / 2, stride = (footer + 10 - begin) / loads.length;
      let peak = 350;
      for (let j = 0; j < loads.length; j++) peak = Math.max(peak, Math.abs(current[j + 6]! * 1000));
      loads.forEach((label, j) => {
        const v = current[j + 6]! * 1000, y = begin + stride * (j + 1) - 12;
        text(label, x, y, muted); text(v.toFixed(2), edge, y, inkWhite, "right");
        c.fillStyle = "#ffffff18"; c.fillRect(x, y + 6, span, 4);
        c.fillStyle = v < 0 ? rose : green; c.fillRect(mid, y + 6, half * v / peak, 4);
        c.fillStyle = muted; c.fillRect(mid, y + 4, 1, 8);
      });
    } else {
      text("Flow against pressure", x, begin, inkWhite, "left", "580 12px Inter");
      const y0 = begin + 20, vertical = footer - y0;
      let p = 1, q = 1;
      for (let i = 0; i <= steps; i++) {
        p = Math.max(p, Math.abs(pressure[i]!));
        q = Math.max(q, Math.abs(flow[i]!));
      }
      const ax = (i: number) => mid + 0.48 * span * pressure[i]! / p;
      const ay = (i: number) => y0 + vertical * (0.5 - 0.47 * flow[i]! / q);
      c.fillStyle = "#cee0df44"; c.fillRect(mid, y0, 1, vertical); c.fillRect(x, y0 + vertical / 2, span, 1);
      c.beginPath();
      for (let j = 0; j <= steps; j++) c.lineTo(ax(j), ay(j));
      c.strokeStyle = "#7fdac3aa"; c.lineWidth = 1.25; c.stroke(); dot(ax(now), ay(now), honey);
      text("±" + p.toFixed(1) + " kPa", x, footer + 17, blue);
      text("±" + q.toFixed(0) + " mL/s", edge, footer + 17, green, "right");
    }
  } else text(detail, w - pad, 68, honey, "right");
  return { range, min: (start + min) / hz, max: (start + max) / hz };
}
