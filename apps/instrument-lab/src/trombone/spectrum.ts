// Inspect the actual receiver pressure. A trailing window works at
// the live edge too. Keep the transform on the audio clock while the
// listener moves through the take or stops to examine a single sample.
import { peakFrequency, pressureLines } from "../pressureSpectrum.ts";
import { amber, axis, dim, grid, ice, ivory, jade, line, number, type G } from "./draw.ts";
import { clamp, mix } from "./positions.ts";
import { RATE } from "./solver.ts";
import type { Microphone } from "./scope.ts";

const N = 4096, step = RATE / N, hop = 384, columns = 250, height = 384;
const history = columns * hop, span = history / RATE;
const lines = pressureLines(N, 1 + Math.ceil(14000 / step));
const db = (amp: number) => 20 * Math.log10(Math.max(1e-10, amp) / (Math.SQRT2 * 2e-5));
const palette = (() => {
  const stops = [[9, 21, 31], [23, 51, 79], [48, 125, 153], [113, 213, 192],
    [245, 194, 114], [255, 144, 78], [255, 247, 202]];
  const result = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const u = i * (stops.length - 1) / 255, k = Math.min(stops.length - 2, Math.floor(u));
    for (let j = 0; j < 3; j++) result[4 * i + j] = mix(stops[k]![j]!, stops[k + 1]![j]!, u - k);
    result[4 * i + 3] = 255;
  }
  return result;
})();
const tick = (hz: number) => hz >= 1e3 ? (hz / 1e3) + "k" : String(hz);
const ticks = [80, 125, 250, 500, 1000, 2000, 4000, 8000, 12000];

// The caller supplies a window ENDING at time, unlike the centred
// waveform probe. A missing block stays blank and can be retried.
export function analyser() {
  const chart = document.createElement("canvas");
  chart.width = columns + 1; chart.height = height;
  const ctx = chart.getContext("2d")!, raster = ctx.createImageData(chart.width, height);
  const rows = new Map<number, Uint8Array>();
  let source = "", last = -Infinity, bound = 0, ear = 0;
  const floor = 53;
  let ends: number[][] = [];
  const y = (f: number) => Math.log(f / floor) / Math.log(bound / floor);
  function reset(limit: number, channel: number, id: string) {
    bound = limit; ear = channel; source = id;
    rows.clear(); last = -Infinity;
    ends = Array.from({ length: height }, (_, j) => {
      const f = (i: number) => Math.round(floor * (bound / floor) ** (1 - i / height) / step);
      return [f(j + 1), f(j)];
    });
  }
  function update(t: number, mic: Microphone) {
    const end = Math.floor(t * RATE / hop);
    if (last === end) return true;
    const first = end - columns;
    const missing = first > last || end < last ? first : last + 1;
    const n = (end - missing) * hop + N;
    const a = mic(end * hop / RATE, n / RATE, ear);
    if (!a) return false;
    const limit = Math.round((a.start * RATE + a.values.length - 1) / hop);
    const through = Math.min(end, limit);
    for (const k of rows.keys()) if (k < first || k > through) rows.delete(k);
    for (let k = missing; k <= through; k++) {
      const at = Math.round(k * hop - a.start * RATE) + 1;
      const peaks = lines(a.values, at - N);
      const column = new Uint8Array(height);
      for (let j = 0; j < height; j++) {
        const [lo, hi] = ends[j]!;
        let p = 0;
        for (let i = lo!; i <= hi!; i++) p = Math.max(p, peaks[i]!);
        column[j] = Math.round(255 * clamp((db(p) - 15) / 80));
      }
      rows.set(k, column);
    }
    for (let i = 0; i < chart.width; i++) {
      const col = rows.get(i + first);
      for (let j = 0; j < height; j++) {
        const p = (col?.[j] ?? 0) * 4, a = (j * chart.width + i) * 4;
        raster.data[a] = palette[p]!; raster.data[a + 1] = palette[p + 1]!;
        raster.data[a + 2] = palette[p + 2]!; raster.data[a + 3] = 255;
      }
    }
    ctx.putImageData(raster, 0, 0); last = through;
    return true;
  }
  function render(g: G, w: number, h: number, t: number, mic: Microphone, id: string,
                  limit: number, channel: number, chartOnly: boolean) {
    if (source !== id || bound !== limit || channel !== ear) reset(limit, channel, id);
    const a = mic(t, N / RATE, ear);
    const bins = a && lines(a.values);
    const top = peakFrequency(bins ?? new Float32Array(0), step, 5, Math.floor(limit / step), .00018);
    const left = w < 440 ? 39 : 53, right = w - 21;
    const x = (u: number) => mix(left, right, u);
    const level = (q: number) => clamp((q - 15) / 80);
    const base = chartOnly ? h - 50 : Math.round(.395 * h);
    const py = (q: number) => mix(base, 49, level(q));
    const freq = (hz: number) => x(clamp(y(hz)));
    axis(g, left, 27, "Hz  /  dB", dim, "left", 11);
    axis(g, x(.5), 27, top ? "Peak  " + number(top) + " Hz" : "—", amber, "center", w < 475 ? 11 : 13);
    for (const level of [15, 35, 55, 75, 95]) {
      line(g, left, py(level), right, py(level), grid);
      axis(g, left - 9, py(level) + 4, String(level), dim, "right");
    }
    for (const f of ticks) if (f <= limit) {
      const p = freq(f);
      line(g, p, py(15), p, py(95), grid);
      if (w > 515 || ![80, 12000].includes(f)) axis(g, p, base + 16, tick(f), dim, "center");
    }
    function stroke(b: Float32Array | undefined, color: string, width: number) {
      if (!b) return;
      g.beginPath(); g.moveTo(left, base);
      for (let j = Math.ceil(floor / step); j * step <= limit; j++) {
        g.lineTo(freq(j * step), py(db(b[j]!)));
      }
      g.strokeStyle = color; g.lineWidth = width; g.stroke();
      g.lineTo(right, base); g.closePath(); g.fillStyle = color + "18"; g.fill();
    }
    const other = mic(t, N / RATE, 1 - ear);
    stroke(other && lines(other.values), ice, 1.25); stroke(bins, amber, 1.7);
    if (chartOnly) return;
    const ready = update(t, mic);
    const upper = base + 36, bottom = h - 39;
    if (bottom <= upper) return;
    const py2 = (f: number) => mix(bottom, upper, y(f));
    if (ready) g.drawImage(chart, left, upper, right - left, bottom - upper);
    for (const f of ticks) if (f <= limit) {
      const p = py2(f);
      line(g, left, p, right, p, "#d8e9fb16");
      if (bottom - upper > 195 || ![80, 12000].includes(f)) axis(g, left - 8, p + 3, tick(f), dim, "right");
    }
    for (const u of [0, .25, .5, .75, 1]) {
      line(g, x(u), upper, x(u), bottom, u === 1 ? jade : "#e0fff51a");
      axis(g, x(u), bottom + 21, u === 1 ? "now" : number((u - 1) * span) + " s", u === 1 ? ivory : dim, "center");
    }
    if (!ready) return;
    return (x: number, y: number) => x < left || x > right || y < upper || y > bottom ? undefined :
      Math.max(0, last * hop / RATE - span * (right - x) / (right - left));
  }
  return { render };
}
