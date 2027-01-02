import { clamp } from "./positions.ts";
import { MOVEMENTS, indexAt } from "./score.ts";
import type { Event, Trace } from "./take.ts";

export const amber = "#ffca86", jade = "#82e0cb", ice = "#a6d1ff", rose = "#ff9f8e";
export const ivory = "#faf4e9", dim = "#adbec2", grid = "#a7bfcb28";
export const node = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id)! as T;
export const button = (id: string) => node<HTMLButtonElement>(id);
export const choice = (id: string) => node<HTMLSelectElement>(id);
export const pad = (id: string) => node<HTMLCanvasElement>(id);
export const pressed = (el: HTMLElement, on: boolean) => {
  if (el.getAttribute("aria-pressed") !== String(on)) el.setAttribute("aria-pressed", String(on));
};
export function label(el: HTMLElement, text: string) {
  if (el.textContent !== text) el.textContent = text;
}
export function text(id: string, value: string) { label(node(id), value); }
export const spelling = (name: string) => name.replace("b", "♭").replace("#", "♯");
export function number(x: number, digits = 1) {
  return (Math.abs(x) < .5 * 10 ** -digits ? 0 : x).toFixed(digits).replace("-", "−");
}
export function key(title: string, action: () => void, parent: HTMLElement) {
  const el = document.createElement("button");
  el.textContent = title; el.onclick = action;
  parent.append(el);
  return el;
}

export type G = CanvasRenderingContext2D;
export function paper(el: HTMLCanvasElement, dpi = 2) {
  const w = el.clientWidth, h = el.clientHeight;
  const d = Math.min(3, Math.max(devicePixelRatio, dpi));
  if (el.width !== Math.round(w * d)) el.width = Math.round(w * d);
  if (el.height !== Math.round(h * d)) el.height = Math.round(h * d);
  const g = el.getContext("2d")!;
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, w, h);
  g.lineCap = g.lineJoin = "round";
  return { g, w, h };
}

export function line(g: G, x: number, y: number, a: number, b: number, color: string, width = 1) {
  g.strokeStyle = color; g.lineWidth = width;
  g.beginPath(); g.moveTo(x, y); g.lineTo(a, b); g.stroke();
}
export function dot(g: G, x: number, y: number, radius: number, color: string) {
  g.fillStyle = color; g.beginPath(); g.arc(x, y, radius, 0, 2 * Math.PI); g.fill();
}
export function axis(g: G, x: number, y: number, value: string, color = dim, align: CanvasTextAlign = "left", size = 10) {
  g.font = size + "px JB, monospace"; g.fillStyle = color; g.textAlign = align;
  g.fillText(value, x, y);
}
export function pointer(e: MouseEvent, el: HTMLElement) {
  const box = el.getBoundingClientRect();
  return clamp((e.clientX - box.left) / box.width);
}

export function waveform(el: HTMLCanvasElement, envelope: Uint16Array, time: number, duration: number,
                         loop: {start: number; end: number} | undefined) {
  const { g, w, h } = paper(el);
  const cut = time / duration * w;
  const n = envelope.length, step = n / (2 * w);
  if (loop) {
    g.fillStyle = "#86e3bf30"; g.fillRect(w * loop.start / duration, 0, w * (loop.end - loop.start) / duration, h);
  }
  // The envelope is the measured peak in consecutive 10 ms windows.
  // Put the short attacks over a core showing the mean across each pixel.
  let scale = 1;
  for (const x of envelope) scale = Math.max(scale, x);
  for (let i = 0; i < 2 * w; i++) {
    let max = 0, total = 0, count = 0;
    for (let k = Math.floor(i * step); k < (i + 1) * step && k < n; k++) {
      max = Math.max(max, envelope[k]!); total += envelope[k]!; count++;
    }
    const x = i * .5, ink = x < cut ? amber : "#a9c3c7";
    const r = .49 * h * max / scale, q = .49 * h * total / (scale * Math.max(1, count));
    line(g, x, h / 2 - r, x, h / 2 + r, ink + "75", .55);
    line(g, x, h / 2 - q, x, h / 2 + q, ink, .75);
  }
  for (const { start } of MOVEMENTS.slice(1)) {
    const x = start / duration * w;
    line(g, x, 5, x, h - 4, "#e9ecd34f");
    dot(g, x, 4, 1.7, dim);
  }
}

function clef(g: G, y: number) {
  g.save(); g.translate(5, y);
  g.fillStyle = dim;
  g.beginPath(); g.moveTo(1, 5); g.bezierCurveTo(2, -7, 19, -6, 19, 5);
  g.bezierCurveTo(19, 16, 7, 21, 0, 23); g.bezierCurveTo(11, 17, 15, 12, 15, 5);
  g.bezierCurveTo(15, -5, 4, -5, 2, 5); g.fill();
  dot(g, 3.8, 5.7, 3.25, dim); dot(g, 23, 0, 1.65, dim); dot(g, 23, 8, 1.65, dim);
  g.restore();
}

// A time-proportional bass staff. Tail length follows the actual value
// in seconds, rather than quantising a rubato passage back onto a grid.
export function staff(el: HTMLCanvasElement, notes: Event[], t: number, now: number) {
  const { g, w, h } = paper(el);
  // Use only the writable width when spacing the fast figures. Leave
  // room above the staff for the three ledger lines under the high A.
  const left = 36, play = left + .24 * (w - left), span = clamp((w - left) / 126, .84, 7);
  const step = (w - left) / span, y0 = h / 2 + 10;
  for (let i = -2; i <= 2; i++) line(g, 3, y0 - i * 7, w, y0 - i * 7, "#849ba763", .9);
  clef(g, y0 - 11);
  g.save(); g.beginPath(); g.rect(left, 0, w - left, h); g.clip();
  const at = (time: number) => play + step * (time - t);
  let previous: { x: number; y: number } | undefined;
  for (let i = Math.max(0, indexAt(notes, t - .26 * span)); i < notes.length; i++) {
    const n = notes[i]!, x = at(n.start);
    if (x > w + 20) break;
    const octave = Number(n.pitch.at(-1)), lineNo = (octave - 3) * 7 + "CDEFGAB".indexOf(n.pitch[0]!) - 1;
    const y = y0 - lineNo * 3.5, lit = now === i, color = lit ? amber : t > n.end ? "#7e949b" : "#bcd1d5";
    const end = at(n.end) - 5;
    if (notes[i - 1]?.bar !== n.bar) line(g, x - 9, y0 - 14, x - 9, y0 + 14, "#8192988c");
    if (Math.abs(lineNo) >= 6) {
      for (let l = 6; l <= Math.abs(lineNo); l += 2) {
        const y1 = y0 - Math.sign(lineNo) * l * 3.5;
        line(g, x - 7, y1, x + 7, y1, "#b6cecf99");
      }
    }
    if (n.touch === "~" && previous) {
      g.lineWidth = 1; g.strokeStyle = color + "a0";
      g.beginPath(); g.moveTo(previous.x + 2, previous.y + 6);
      g.quadraticCurveTo((previous.x + x) / 2, Math.max(previous.y, y) + 15, x - 2, y + 6); g.stroke();
    }
    previous = { x, y };
    if (n.pitch.length > 2) {
      g.fillStyle = color; g.textAlign = "right"; g.font = "14px serif";
      g.fillText(n.pitch[1] === "#" ? "♯" : "♭", x - 4.5, y + 4);
    }
    if (end > x + 5) {
      line(g, x + 3, y, end, y, color + "91", 2);
      if (lit) line(g, x + 3, y, Math.max(x + 3, Math.min(end, play)), y, amber, 2.3);
    }
    const direction = lineNo < 0 ? -1 : 1, stem = x - direction * 3.55;
    g.beginPath(); g.ellipse(x, y, 4.55, 3.12, -.4, 0, 2 * Math.PI); g.fillStyle = color; g.fill();
    line(g, stem, y, stem, y + direction * 19.5, color, 1.15);
    if (n.touch === ".") dot(g, x, y - direction * 7, 1.4, color);
  }
  g.restore();
  line(g, play, 3, play, h - 3, "#ffce83cc", 1.4);
  return (x: number) => t + (x - play) / step;
}

export const peak = (a: ArrayLike<number>) => {
  let top = 0;
  for (let j = 0; j < a.length; j++) top = Math.max(top, Math.abs(a[j]!));
  return top;
};

export function graph(el: HTMLCanvasElement, row: Trace | undefined, color: string, scale: number,
                      positive = false, contact?: Trace, current?: number, target?: Trace) {
  const { g, w, h } = paper(el);
  const zero = positive ? h - 7 : h / 2;
  for (let i = 1; i < 10; i++) line(g, i * w / 10, 4, i * w / 10, h - 3, i === 5 ? "#9eafb786" : grid, .78);
  line(g, 0, zero, w, zero, "#86999f6c");
  if (!row) return;
  if (contact) {
    const dx = w / contact.values.length;
    g.fillStyle = "#f5936f29";
    for (let k = 0; k < contact.values.length; k++) if (contact.values[k]! > 0) g.fillRect(k * dx, 4, dx, h - 7);
  }
  const data = row.values, dx = w / data.length;
  const y = (i: number) => zero - data[i]! / scale * (zero - 7);
  g.save(); g.beginPath(); g.rect(0, 0, w, h); g.clip();
  g.strokeStyle = color; g.lineWidth = 1.5;
  g.beginPath();
  // Preserve narrow contact spikes when the plot contains many more
  // samples than pixels. Emit extrema in the order they occurred.
  const stride = Math.max(1, Math.floor(data.length / w));
  for (let i = 0; i < data.length; i += stride) {
    let lo = i, hi = i;
    for (let k = i + 1; k < Math.min(i + stride, data.length); k++) {
      if (data[k]! < data[lo]!) lo = k;
      if (data[k]! > data[hi]!) hi = k;
    }
    if (hi < lo) [hi, lo] = [lo, hi];
    g.lineTo(dx * lo, y(lo));
    if (hi !== lo) g.lineTo(dx * hi, y(hi));
  }
  g.stroke();
  if (target) {
    // Both traces come from the same snapshot with the same sampling grid.
    g.strokeStyle = jade; g.lineWidth = 1.25; g.setLineDash([2, 4]);
    g.beginPath();
    for (let k = 0; k < target.values.length; k++) {
      g.lineTo(k * dx, zero - target.values[k]! / scale * (zero - 7));
    }
    g.stroke(); g.setLineDash([]);
  }
  const i = row.cursor ?? (data.length >> 1), cursor = clamp(i * dx, 3, w - 3);
  const level = current === undefined ? y(i) : zero - current / scale * (zero - 7);
  dot(g, cursor, level, 3.2, "#0f2127");
  dot(g, cursor, level, 2.5, color);
  g.restore();
}
