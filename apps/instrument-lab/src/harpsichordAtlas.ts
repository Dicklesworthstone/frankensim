/** Projection and measurement tools. All indices address the selected
 * solve. The audio buffer is read-only, including in the spectrum view. */
import type { Take, Probes } from "./harpsichord";
import { contactAt } from "./harpsichordHands";
import { hann, realSpectrum } from "./pressureSpectrum.ts";
import type { CrossSection, View, Layer } from "./harpsichordStage";

export const diagram = (v: View) =>
  ["jack", "release", "sound", "wire", "spectrum", "touch", "pair", "cycle", "modes"].includes(v);
export const boardY = 0.255,
  cavityY = -0.21;

const gold = "#ffc475",
  mint = "#63e4cf",
  blue = "#90c7ff",
  ink = "#0b141a",
  fog = "#abc2c6",
  white = "#fff4dc",
  grid = "#abcaca26";
const el = (id: string) => document.getElementById(id)!;
const mono = ' "SFMono-Regular",Consolas,monospace';
export const note = (k: number) =>
  ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][k % 12] + String(Math.floor(k / 12) - 1);
const freq = (k: number) => 440 * 2 ** ((k - 69) / 12);
const clip = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const fmt = (x: number, d = 1) => (x > 0 ? "+" : "") + x.toFixed(d);
const square = (n: number) => n * Math.abs(n);
const pixelRatio = () => clip(devicePixelRatio, 1, 4);
export function canvas2d(c: HTMLCanvasElement) {
  if (touchPlot?.chart === c) touchPlot = undefined;
  const w = c.clientWidth,
    h = c.clientHeight,
    d = pixelRatio();
  if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) {
    c.width = Math.round(w * d);
    c.height = Math.round(h * d);
  }
  const ctx = c.getContext("2d")!;
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
type Pen = CanvasRenderingContext2D;
function label(
  c: Pen,
  x: number,
  y: number,
  s: string,
  col = fog,
  size = 11,
  align: CanvasTextAlign = "left",
) {
  c.font = size + "px" + mono;
  c.textAlign = align;
  c.fillStyle = col;
  c.fillText(s, x, y);
}
function line(c: Pen, x: number, y: number, u: number, v: number, col = grid, width = 1) {
  c.strokeStyle = col;
  c.lineWidth = width;
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(u, v);
  c.stroke();
}
function dot(c: Pen, x: number, y: number, r: number, col: string) {
  c.fillStyle = col;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fill();
}
function text(id: string, s: string) {
  const item = el(id);
  if (item.textContent !== s) item.textContent = s;
}

// The two lines share a sample clock. A damper reaching a wire starts
// a dissipative contact. The microphone can ring on through a gap.
export function drawJoin(t: Take, i: number, next: number, s: number) {
  const canvas = el("joinRoll") as HTMLCanvasElement;
  const { ctx: c, w, h } = canvas2d(canvas);
  const slip = (j: number) => Math.min(t.escapes[2*j]![0], t.escapes[2*j+1]![0]);
  const a = t.articulation![i]!, damp = Math.max(a[4], a[5]);
  const end = next < 0 ? damp : Math.max(damp, slip(next));
  const margin = Math.max(.04*t.rate, .1*(end - a[0]));
  const lo = a[0] - .25*margin, hi = end + margin;
  const left = 58, x = (sample: number) => left + (sample-lo)/(hi-lo)*(w-left);
  const e = t.events[i]!;
  text("joinPair", note(e.key) + (next < 0 ? "" : " → " + note(t.events[next]!.key)));
  const delta = next < 0 ? 0 : damp - slip(next);
  const result = next < 0 ? "Last group" : delta === 0 ? "Together" :
    (Math.abs(delta)*1000/t.rate).toFixed(1) + (delta > 0 ? " ms overlap" : " ms gap");
  text("joinResult", result);
  const lag = (damp-a[1])*1000/t.rate;
  text("joinDamp", "Damper +" + Math.round(lag) + " ms");
  const title = (e.hand ? "Left" : "Right") + " hand · " + el("joinPair").textContent + " · " + result +
    " · " + lag.toFixed(1) + " ms from fingertip lift to damper";
  if (canvas.title !== title) {
    canvas.title = title;
    canvas.setAttribute("aria-label", title);
  }
  if (next >= 0) {
    c.fillStyle = delta > 0 ? "#64dfc224" : "#ffb26720";
    c.fillRect(x(slip(next)), 0, x(damp)-x(slip(next)), h);
    line(c, x(slip(next)), 0, x(slip(next)), h, "#63e4cf80");
    line(c, x(damp), 0, x(damp), h, "#ffc47580");
  }
  const stroke = (j: number, y: number, color: string) => {
    const n = t.events[j]!, [touch, lift, back, front, b, f] = t.articulation![j]!;
    label(c, 5, y+4, (n.hand ? "L" : "R") + (n.finger!+1) + " " + note(n.key), color);
    line(c, x(touch), y-5, x(lift), y-5, color, 1.5);
    dot(c, x(touch), y-5, 2, color);
    dot(c, x(lift), y-5, 2, color);
    for (const [rank, from, to] of [[0, back, b], [1, front, f]] as const) {
      const y0 = y+2+rank*4, start = x(t.escapes[2*j+rank]![0]);
      line(c, x(from), y0, start, y0, color+"60", 3);
      line(c, start, y0, x(to), y0, color, 3);
    }
  };
  stroke(i, 13, gold);
  if (next >= 0) stroke(next, 40, mint);
  const cursor = x(s*t.rate);
  if (cursor >= left && cursor < w) line(c, cursor, 0, cursor, h, white, 1.5);
  return (at: number) => (lo + clip((at-left)/(w-left), 0, 1)*(hi-lo)) / t.rate;
}

export type Readout = {
  fingers?: boolean;
  take: Take;
  p: Probes;
  audio: AudioBuffer;
  /** Whether the samples around this moment have arrived. */
  heard: boolean;
  frame: number;
  index: number;
  s: number;
  view: View;
  layer: Layer;
  node: number;
  rank: number;
  micro: number;
  returning: boolean;
  paths: boolean;
};
function energy(t: Take, p: Probes, f: number, j: number) {
  const n = t.wires.length;
  return f < 0 ? 0 : 1000 * ((p.field[f * (2 * n) + n + j] ?? 0) / 255) ** 2;
}
function port(t: Take, p: Probes, f: number, j: number, k: number) {
  if (f < 0 || f >= p.field.length / (2 * t.wires.length)) return 0;
  const a = p.port[((f % 1440) * t.wires.length + j) * 3 + k] ?? 0;
  return k === 2 ? (a / 16000) ** 2 : 1e6 * square(a / 80000);
}
function cellOffset(d: Readout, f: number) {
  const { take: t, p } = d;
  if (f < 0 || f >= p.field.length / (2 * t.wires.length)) return undefined;
  return (f % 1440) * (d.view === "air" ? t.volumes : t.nodes.length);
}
function decodeCell(d: Readout, offset: number | undefined, j: number) {
  if (offset === undefined) return 0;
  const { take: t, p, layer } = d;
  if (d.view === "air")
    return (p.air[2 * (offset + t.airMap[j]!) + Number(layer === "rms")] ?? 0) / 500;
  if (layer === "signed") return 100 * square((p.motion[offset + j] ?? 0) / 127);
  return 25 * ((p.board[offset + j] ?? 0) / 255) ** 2;
}
function cell(d: Readout, f: number, j: number) {
  return decodeCell(d, cellOffset(d, f), j);
}
const fieldRange = (d: Readout) =>
  d.view === "air" ? (d.layer === "signed" ? 12 : 8) : d.layer === "signed" ? 20 : 14;
export function mapCells(d: Readout, codes: Int16Array, split?: CrossSection) {
  const relief = split && enabled("relief");
  const other: Readout = { ...d, view: d.view === "field" ? "air" : "field" };
  const limit = fieldRange(other);
  let peak = 0,
    max = -1;
  const span = fieldRange(d),
    offset = cellOffset(d, d.frame),
    otherOffset = split ? cellOffset(other, d.frame) : undefined,
    top = d.view === "field",
    rms = d.layer === "rms";
  // Negative codes select the diverging map, with zero centred at -128.
  const encode = (x: number) =>
    rms ? Math.round(Math.min(1, x) * 255) : -128 - Math.round(127 * clip(x, -1, 1));
  for (let j = 0; j < codes.length; j++) {
    const v = decodeCell(d, offset, j);
    if (Math.abs(v) > max) {
      max = Math.abs(v);
      peak = j;
    }
    codes[j] = encode(v / span);
    if (split) {
      const opposite = decodeCell(other, otherOffset, j);
      split.height[j] = relief ? (top ? v : opposite) * 0.004 : 0;
      split.board[j] = top ? codes[j]! : encode(opposite / limit);
      split.air[j] = top ? encode(opposite / limit) : codes[j]!;
    }
  }
  if (d.node < 0) d.node = peak;
  const a = d.view === "air";
  const unit = a ? " Pa" : " mm/s";
  text(
    "observed",
    (a ? "Volume " + (d.take.airMap[d.node]! + 1) : "Cell " + (d.node + 1)) + (rms ? " · RMS" : " · instant"),
  );
  text("quantity", decodeCell(d, offset, d.node).toFixed(2) + unit);
  text("scale", (rms ? "0 … " : "±") + span + unit);
  el("scale").classList.toggle("signed", !rms);
}
type Sample = (i: number) => number;
function paintTrace(
  slot: number,
  size: number,
  mark: number,
  limit: number,
  main: Sample,
  colour: string,
  bipolar: boolean,
  other?: Sample,
  partner = mint,
) {
  const { ctx: c, w, h } = canvas2d(el("plot" + slot) as HTMLCanvasElement);
  if (!w || !h) return;
  const x = (i: number) => (i * w) / (size - 1),
    y = (u: number) =>
      (bipolar ? h * 0.5 : h - 4) - (bipolar ? h * 0.45 : h - 8) * clip(u / limit, bipolar ? -1 : 0, 1);
  for (let j = 1; j < 8; j++) line(c, (w * j) / 8, 0, (w * j) / 8, h);
  for (let j = 1; j < 4; j++) line(c, 0, (h * j) / 4, w, (h * j) / 4);
  line(c, 0, y(0), w, y(0), "#b2d6dd4d");
  function path(read: Sample, col: string, solid: boolean) {
    c.beginPath();
    for (let i = 0; i < size; i++) c.lineTo(x(i), y(read(i)));
    c.strokeStyle = col;
    c.lineWidth = solid ? 1.45 : 1.1;
    c.stroke();
    if (solid) {
      c.lineTo(w, y(0));
      c.lineTo(0, y(0));
      c.closePath();
      c.fillStyle = col + "14";
      c.fill();
    }
    dot(c, x(mark), y(read(mark)), 2.4, col);
  }
  if (other) path(other, partner, false);
  path(main, colour, true);
  line(c, x(mark), 1, x(mark), h - 2, "#ffffffa0");
}
export function scopes(d: Readout) {
  // Finish all caption writes before canvas2d reads the live flex/grid sizes.
  const plots: (() => void)[] = [];
  function trace(
    slot: number,
    title: string,
    value: string,
    caption: string,
    size: number,
    mark: number,
    limit: number,
    main: Sample,
    colour: string,
    bipolar: boolean,
    other?: Sample,
    partner?: string,
  ) {
    text("head" + slot, title);
    text("val" + slot, value);
    text("hint" + slot, caption);
    plots.push(() => paintTrace(slot, size, mark, limit, main, colour, bipolar, other, partner));
  }
  const { take: t, p, frame: f, index, view, audio } = d,
    e = t.events[index]!;
  const tracked = view === "bridge" && d.node >= 0 ? d.node : e.key;
  const j = (tracked - t.card.first_key) * 2,
    ix = index * 2;
  const a = t.escapes[ix]!,
    b = t.escapes[ix + 1]!,
    noteName = note(tracked);
  const force = (r: number) => (k: number) => p.force[(ix + r) * t.attackRows + k]! / 20000;
  const sample = (r: number) =>
    Math.max(0, Math.floor((t.escapes[ix + r]![0] - Math.round(e.on * t.rate) - 1) / 6));
  const m = view === "jack" && !d.returning ? d.micro : sample(d.rank);
  const near: Sample = (i) => energy(t, p, f + i - 48, j),
    far: Sample = (i) => energy(t, p, f + i - 48, j + 1);
  const board = view === "field",
    air = view === "air";
  text("stamp", (d.s < t.events[0]!.on ? "Preview" : "Bar " + e.bar) + " · " + noteName);
  if (d.fingers) {
    const start = Math.min(Math.max(d.s - .04, e.on), e.off - .016);
    const hand = Array.from({length:81}, (_, i) => contactAt(t, p, index, start + i/1000));
    const mark = clip(Math.round((d.s - start) * 1000), 0, 80);
    const force = (i: number) => hand[i]?.[7] ?? 0;
    const current = contactAt(t, p, index, d.s);
    trace(0, "Finger load", (current?.[7] ?? 0).toFixed(2) + " N",
      "Pad against key · 80 ms", 81, mark, Math.max(3, ...hand.map((_, i) => force(i))),
      force, gold, false);
    trace(1, "Tendon pull",
      (current?.[8] ?? 0).toFixed(1) + " / " + (current?.[9] ?? 0).toFixed(1) + " N",
      "Deep / superficial flexors · 80 ms", 81, mark,
      Math.max(10, ...hand.map(a => Math.max(a?.[8] ?? 0, a?.[9] ?? 0))),
      i => hand[i]?.[8] ?? 0, gold, false, i => hand[i]?.[9] ?? 0);
  } else if (view === "release") {
    const force = (r: number) => (k: number) => edge(d, r, k, 5);
    const tension = (r: number) => (k: number) => 1000 * edge(d, r, k, 7);
    trace(
      0,
      "Quill force",
      force(d.rank)(d.micro).toFixed(3) + " N",
      "Upward · back / front · " + (t.edgeRows / 48).toFixed(2) + " ms",
      t.edgeRows,
      d.micro,
      1,
      force(0),
      gold,
      false,
      force(1),
    );
    trace(
      1,
      "Extra tension",
      tension(d.rank)(d.micro).toFixed(1) + " mN",
      "Stretch of both wires · back / front",
      t.edgeRows,
      d.micro,
      Math.max(1, edgePeak(d, 7) * 1100),
      tension(0),
      gold,
      false,
      tension(1),
    );
  } else if (view === "sound" && d.paths) {
    const inc = (i: number) => atMic(d, i, 0),
      reflected = (i: number) => atMic(d, i, 1);
    trace(
      0,
      "Direct path",
      fmt(1000 * inc(d.micro)) + " mPa",
      "Close microphone · without walls",
      769,
      d.micro,
      0.45,
      inc,
      gold,
      true,
    );
    trace(
      1,
      "From the lid",
      fmt(1000 * reflected(d.micro)) + " mPa",
      "Same point · specular paths only",
      769,
      d.micro,
      0.45,
      reflected,
      mint,
      true,
    );
  } else if (view === "sound") {
    const history = (k: number) => (i: number) => rms(d, f + i - 48, k);
    trace(
      0,
      "Outgoing",
      rms(d, f, 0).toFixed(1) + " mPa",
      "Open side / spine · RMS at 1 m",
      97,
      48,
      100,
      history(0),
      gold,
      false,
      history(4),
    );
    trace(
      1,
      "At the keys",
      rms(d, f, 14).toFixed(1) + " mPa",
      "Seated / close · RMS over 16.7 ms",
      97,
      48,
      115,
      history(14),
      mint,
      false,
      history(9),
      blue,
    );
  } else if (view === "cycle") {
    const { lift, roll, power } = atBridge(d);
    trace(
      0,
      "Bridge force",
      fmt(lift(d.micro) * 1000, 1) + " mN",
      "Lift / roll   ·   16 ms",
      769,
      d.micro,
      1,
      lift,
      gold,
      true,
      roll,
    );
    trace(
      1,
      "Net power",
      fmt(power(d.micro), 3) + " mW",
      "Both components   ·   16 ms",
      769,
      d.micro,
      18,
      power,
      mint,
      true,
    );
  } else if (view === "modes") {
    const speed: Sample = (i) => 1000 * modal(d, d.node, f + i - 48);
    trace(
      0,
      "Modal speed",
      fmt(speed(48), 3),
      "√kg mm/s   ·   signed   /   1.6 s",
      97,
      48,
      5,
      speed,
      gold,
      true,
    );
    const energy: Sample = (i) => 0.5 * speed(i) ** 2;
    trace(
      1,
      "Kinetic energy",
      energy(48).toFixed(4) + " µJ",
      "One pattern   /   1.6 s",
      97,
      48,
      6,
      energy,
      mint,
      false,
    );
  } else if (board || air) {
    const read: Sample = (k) => cell(d, f + k - 48, d.node),
      unit = air ? " Pa" : " mm/s";
    const [x, y] = t.nodes[d.node]!;
    trace(
      0,
      air ? "Case pressure" : "Board speed",
      read(48).toFixed(2) + unit,
      "x " +
        (x * t.card.mesh * 1000).toFixed(0) +
        " · y " +
        (y * t.card.mesh * 1000).toFixed(0) +
        " mm   /   1.6 s",
      97,
      48,
      fieldRange(d),
      read,
      gold,
      d.layer === "signed",
    );
  } else if (view === "bridge") {
    const load = (k: number) => (i: number) => 1000 * port(t, p, f + i - 48, j + k, 2);
    trace(
      0,
      "Normal force",
      load(0)(48).toFixed(1) + " mN",
      noteName + " · RMS back / front   /   1.6 s",
      97,
      48,
      210,
      load(0),
      gold,
      false,
      load(1),
    );
  } else if (view === "wire") {
    const y = (axis: number) => (k: number) =>
      p.wave[((((ix % 192) + d.rank) * 33 + k) * 2 + axis) * 49 + 24]! / 2000;
    trace(
      0,
      "Midpoint",
      fmt(y(0)(d.micro), 3) + " mm",
      "Lift / side   ·   16 ms from slip",
      33,
      d.micro,
      1.3,
      y(0),
      gold,
      true,
      y(1),
    );
  } else if (view === "jack" && d.returning) {
    const lift = (r: number) => (k: number) =>
      p.jack[(((ix % 192) + r) * (t.attackRows + t.returnRows) + t.attackRows + k) * 5]! / 2000;
    trace(
      0,
      "Jack height",
      lift(d.rank)(d.micro).toFixed(2) + " mm",
      "Back / front  ·  " + t.returnRows / 8 + " ms from key up",
      t.returnRows,
      d.micro,
      t.levers ? 8.5 : 7,
      lift(0),
      gold,
      false,
      lift(1),
    );
  } else {
    const delta = (b[0] - a[0]) / 48;
    trace(
      0,
      "Quill force",
      force(d.rank)(m).toFixed(3) + " N",
      (delta === 0
        ? "Together"
        : (delta > 0 ? "Back" : "Front") + " leads " + Math.abs(delta).toFixed(2) + " ms") +
        "   /   " + (t.attackRows - 1) / 8 + " ms",
      t.attackRows,
      m,
      1,
      force(0),
      gold,
      false,
      force(1),
    );
  }
  if (d.fingers || view === "cycle" || view === "modes" || view === "release" || view === "sound") {
    // Both readouts are tied to the selection above.
  } else if (air) {
    const flux: Sample = (i) => (p.breath[2 * (f + i - 48)] ?? 0) * 1e6;
    trace(
      1,
      "Rose flow",
      fmt(flux(48), 0) + " cm³/s",
      "Positive out of case   /   1.6 s",
      97,
      48,
      400,
      flux,
      mint,
      true,
    );
  } else if (view === "bridge" || board) {
    const power = (k: number) => (i: number) =>
      port(t, p, f + i - 48, j, k) + port(t, p, f + i - 48, j + 1, k);
    trace(
      1,
      "Bridge power",
      fmt(power(0)(48) + power(1)(48), 0) + " µW",
      noteName + " pair · lift / roll   /   1.6 s",
      97,
      48,
      1100,
      power(0),
      gold,
      true,
      power(1),
    );
  } else {
    trace(
      1,
      "String energy",
      (near(48) + far(48)).toFixed(1) + " µJ",
      noteName + " · back / front   /   1.6 s",
      97,
      48,
      410,
      far,
      mint,
      false,
      near,
      gold,
    );
  }
  const centre =
    view === "cycle"
      ? t.escapes[ix + d.rank]![0] + d.micro
      : view === "release"
        ? Math.min(a[0], b[0]) + d.micro - 192
        : view === "sound" && d.paths
          ? Math.min(a[0], b[0]) + d.micro
          : Math.round(d.s * t.rate);
  const channel = (ch: number) => {
    const samples = audio.getChannelData(ch);
    // A canvas path skips NaN: no curve for a pressure that is not known yet.
    return (i: number) => d.heard ? 2 * (samples[centre - 576 + i] ?? 0) : NaN;
  };
  const stereo = audio.numberOfChannels === 2;
  trace(
    2,
    "Pressure",
    d.heard ? fmt(1000 * channel(0)(576), 1) + " mPa" : "arriving",
    stereo
      ? "Chamber · left / right   /   24 ms"
      : (document.body.dataset.mic === "seat" ? "Keyboard" : "Close · 46 cm high") + "   /   24 ms",
    1153,
    576,
    0.42,
    channel(0),
    blue,
    true,
    stereo ? channel(1) : undefined,
    "#a486d9",
  );
  text(
    "frameNumber",
    d.fingers ? d.s.toFixed(3) + " s · 1 ms" :
    view === "cycle" || view === "release" || (view === "sound" && d.paths)
      ? "Step " + d.micro + " / " + (view === "release" ? t.edgeRows - 1 : 768)
      : "Frame " + (f + 1).toLocaleString() + " / " + Math.floor((t.rate * t.seconds) / 800).toLocaleString(),
  );
  for (const paint of plots) paint();
}
type Point = { x: number; y: number; z: number };
const enabled = (name: string) => el(name).getAttribute("aria-pressed") === "true";
const scale = [2000, 4000, 4000, 4000, 4000, 20000, 40000, 10000];
// Millimetres, N. Both rows use the SAME time origin, 192 samples
// before the earlier release, even when release order flips.
function edge(d: Readout, row: number, i: number, channel: number) {
  return d.p.edge[(((2 * d.index + row) % 192) * d.take.edgeRows + i) * 8 + channel]! / scale[channel]!;
}
function edgePeak(d: Readout, channel: number) {
  let m = 0;
  for (let i = 0; i < d.take.edgeRows; i++) m = Math.max(m, edge(d, 0, i, channel), edge(d, 1, i, channel));
  return m;
}
function atMic(d: Readout, i: number, component: number) {
  return d.p.flight[((d.index % 96) * 769 + i) * 2 + component]! / 16384;
}
// A cross-section through y = 320 mm. The geometry is a ray example
// from one location. Only the graph below it is the summed field.
function rayPaths(c: Pen, w: number, h: number, d: Readout) {
  const { card } = d.take;
  const compact = w < 535;
  const alpha = card.lid_rad,
    co = Math.cos(alpha),
    si = Math.sin(alpha),
    z = card.hinge_m;
  const x = 0.29,
    a = 0.51,
    b = 0.46;
  const f = x * si + z * co,
    g = a * si - (b - z) * co;
  const ix = x - 2 * f * si,
    iz = 2 * f * co;
  const hit = ix + ((a - ix) * f) / (f + g),
    elev = iz + ((b - iz) * f) / (f + g);
  const r0 = Math.hypot(x - a, b),
    r1 = Math.hypot(ix - a, b - iz);
  const base = h * 0.51,
    unit = Math.min((base - 23) / 0.82, (w * 0.84) / 0.85);
  const X = (u: number) => w * (compact ? 0.41 : 0.32) + (u - 0.32) * unit;
  const Y = (v: number) => base - v * unit;
  const plank = (x: number, y: number, u: number, v: number) => {
    line(c, X(x), Y(y), X(u), Y(v), "#5b3b22", 9);
    line(c, X(x), Y(y), X(u), Y(v), "#dbab66", 5);
    line(c, X(x), Y(y) - 2, X(u), Y(v) - 2, white, 1);
  };
  // Slice the same bent edge as the construction, including the shortened alloy.
  let width = (d.take.wires.length / 2 + 5) * card.pitch_m;
  for (let i = 2; i < d.take.wires.length; i += 2) {
    const left = d.take.wires[i - 2]!,
      right = d.take.wires[i]!;
    if (right.length + card.tail_margin_m >= 0.32) continue;
    width =
      left.x +
      ((right.x - left.x) * (0.32 - card.tail_margin_m - left.length)) / (right.length - left.length);
    break;
  }
  plank(0, 0, width, 0);
  plank(0, 0, 0, z);
  plank(0, z, width * co, z + width * si);
  const ray = (s: number, t: number, u: number, v: number, color: string) => {
    line(c, X(s), Y(t), X(u), Y(v), color, 1.6);
    arrow(c, X(s), Y(t), (u - s) * unit * 0.58, (t - v) * unit * 0.58, color, 1.6);
  };
  ray(x, 0, a, b, gold);
  ray(x, 0, hit, elev, mint);
  ray(hit, elev, a, b, mint);
  dot(c, X(hit), Y(elev), 4, white);
  dot(c, X(x), Y(0), 5, gold);
  dot(c, X(a), Y(b), 10, blue + "39");
  dot(c, X(a), Y(b), 5, blue);
  // Distance covered since the earlier release. Illustrate a pulse
  // leaving this example point, not the arrival of the whole field.
  const travel = (343 * d.micro) / d.take.rate;
  const marker = (x0: number, y0: number, x1: number, y1: number, dist: number, color: string) => {
    const fraction = dist / Math.hypot(x1 - x0, y1 - y0);
    if (fraction < 0 || fraction > 1) return;
    const px = X(x0 + fraction * (x1 - x0)),
      py = Y(y0 + fraction * (y1 - y0));
    dot(c, px, py, 7, color + "50");
    dot(c, px, py, 3, white);
  };
  marker(x, 0, a, b, travel, gold);
  marker(x, 0, hit, elev, travel, mint);
  marker(hit, elev, a, b, travel - Math.hypot(hit - x, elev), mint);
  label(c, X(a) + 11, Y(b) + 4, "Mic", blue, 11);
  const align = compact ? w - 2 : w * 0.94;
  label(c, align, 14, "Close · 46 cm high", white, compact ? 10 : 12, "right");
  label(c, align, 33, "Direct  " + ((r0 * 1000) / 343).toFixed(2) + " ms", gold, compact ? 10 : 12, "right");
  label(c, align, 49, "Via lid " + ((r1 * 1000) / 343).toFixed(2) + " ms", mint, compact ? 10 : 12, "right");
  label(c, 3, 14, compact ? "One ray pair" : "Example ray pair", fog, 11);
  const mid = h * 0.775,
    amplitude = h * 0.166,
    mark = d.micro;
  const inc = (i: number) => atMic(d, i, 0),
    via = (i: number) => atMic(d, i, 1);
  const sum = (i: number) => inc(i) + via(i);
  let peak = 0.0001;
  for (let i = 0; i <= 768; i++) peak = Math.max(peak, Math.abs(inc(i)), Math.abs(via(i)), Math.abs(sum(i)));
  const sign = inc(mark) * via(mark);
  label(
    c,
    2,
    base + 19,
    sign === 0 ? "All cells · sum" : sign < 0 ? "Partial cancellation" : "Reinforcement",
    white,
    11,
  );
  label(c, w - 2, base + 19, fmt(sum(mark) * 1000) + " mPa", white, 11, "right");
  const xAt = (i: number) => 5 + ((w - 10) * i) / 768;
  line(c, 0, mid, w, mid, grid);
  for (let i = 0; i <= 16; i += 2) {
    const p = xAt(i * 48);
    line(c, p, mid - amplitude, p, mid + amplitude, grid);
    label(c, p, h - 2, i === 16 ? "16 ms" : String(i), fog, 10, i === 16 ? "right" : "center");
  }
  // At each sample shade opposing path signs. A rising reflected
  // pressure can reduce the magnitude at the microphone.
  c.fillStyle = blue + "1e";
  for (let i = 0; i < 768; i++)
    if (inc(i) * via(i) < 0) c.fillRect(xAt(i), mid - amplitude, (w - 10) / 768, 2 * amplitude);
  for (const [read, color] of [
    [inc, gold],
    [via, mint],
    [sum, white],
  ] as const) {
    const yAt = (i: number) => mid - (amplitude * read(i)) / peak;
    c.beginPath();
    for (let i = 0; i <= 768; i++) c.lineTo(xAt(i), yAt(i));
    c.strokeStyle = color;
    c.lineWidth = read === sum ? 1.7 : 1.1;
    c.stroke();
    dot(c, xAt(mark), yAt(mark), 2.8, color);
  }
  line(c, xAt(mark), mid - amplitude, xAt(mark), mid + amplitude, white);
}

export function radiation(canvas: HTMLCanvasElement, d: Readout) {
  const { ctx: c, w, h } = canvas2d(canvas);
  if (!w || !h) return;
  if (d.paths) {
    rayPaths(c, w, h, d);
    canvas.dataset.clock = String(
      Math.min(d.take.escapes[2 * d.index]![0], d.take.escapes[2 * d.index + 1]![0]) + d.micro,
    );
    return;
  }
  const compact = w < 510,
    cx = compact ? w / 2 : w * 0.36,
    cy = h * 0.5;
  const r = Math.min(h * 0.385, w * (compact ? 0.34 : 0.244));
  const time = d.frame,
    history = enabled("echoes") ? 24 : 1;
  const frame = clip(time, -1, Math.floor(d.take.seconds * 60) - 1);
  // Fixed pressure scale. A radial band represents a time window, not a
  // wave speed or a scattering model between sampled directions.
  const shade = (pressure: number) => clip(Math.sqrt(pressure / 100), 0, 1);
  const ring = (j: number) => r * (0.31 + (0.69 * j) / history);
  const wedge = Math.PI / 4;
  for (let i = 0; i < 8; i++) {
    const a = -i * wedge,
      angle = wedge * 0.476;
    for (let n = history - 1; n >= 0; n--) {
      const pa = rms(d, frame - n, i),
        intensity = shade(pa);
      const inner = ring(n),
        outer = ring(n + 1);
      c.beginPath();
      c.arc(cx, cy, outer, a - angle, a + angle);
      c.arc(cx, cy, inner, a + angle, a - angle, true);
      c.closePath();
      c.fillStyle = "rgba(79,205,195," + (0.035 + 0.86 * intensity) + ")";
      c.fill();
      if (n === 0 || n % 6 === 0) {
        c.beginPath();
        c.arc(cx, cy, inner, a - angle, a + angle);
        c.strokeStyle = "#acfff54d";
        c.lineWidth = 1;
        c.stroke();
      }
    }
    const live = rms(d, frame, i),
      ux = Math.cos(a),
      uy = Math.sin(a);
    const length = r * (0.31 + 0.69 * shade(live));
    if (live)
      arrow(
        c,
        cx + ux * 0.31 * r,
        cy + uy * 0.31 * r,
        ux * (length - r * 0.31),
        uy * (length - r * 0.31),
        gold,
        2,
      );
    label(c, cx + (r + 17) * ux, cy + (r + 12) * uy + 4, live.toFixed(1), white, compact ? 10 : 12, "center");
  }
  const up = rms(d, frame, 8);
  dot(c, cx, cy, 0.29 * r, ink);
  dot(c, cx, cy, 0.29 * r * shade(up), "#ffc4756e");
  label(c, cx, cy - 4, "↑", gold, 12, "center");
  label(c, cx, cy + 11, up.toFixed(1), white, 11, "center");
  label(c, 2, 12, "mPa RMS", mint, 11);
  label(c, 2, h - 3, "Spine ←", fog, 10);
  label(c, w - 2, h - 3, "→ Open side", fog, 10, "right");
  if (compact) {
    label(c, w - 2, 12, "Tail ↑", fog, 10, "right");
    return;
  }
  const x0 = w * 0.714,
    ww = w - x0 - 6;
  label(c, x0, 18, "TAIL ↑", fog, 11);
  for (const [j, title, k, color] of [
    [0, "Close", 9, gold],
    [1, "Chamber L", 12, blue],
    [2, "At the keys", 14, mint],
  ] as const) {
    const y = h * (0.18 + j * 0.265);
    label(c, x0, y, title, color, 11);
    label(c, w - 5, y + 16, rms(d, frame, k).toFixed(2) + " mPa", white, 11, "right");
    const b = y + 0.205 * h;
    line(c, x0, b, x0 + ww, b, grid);
    c.beginPath();
    for (let n = 0; n < 48; n++)
      c.lineTo(x0 + (ww * n) / 47, b - h * 0.128 * shade(rms(d, frame - 47 + n, k)));
    c.strokeStyle = color;
    c.lineWidth = 1.4;
    c.stroke();
  }
  label(c, x0, h - 3, "0.8 s", fog, 10);
}
function rms(d: Readout, frame: number, k: number) {
  if (frame < 0 || frame >= d.p.field.length / (2 * d.take.wires.length)) return 0;
  return 1000 * (d.p.rays[(frame % 1440) * 15 + k]! / 20000) ** 2;
}
function arrow(c: Pen, x: number, y: number, dx: number, dy: number, color: string, width = 2) {
  const n = Math.hypot(dx, dy);
  if (n < 1) return;
  const u = dx / n,
    v = dy / n,
    a = Math.min(n * 0.68, 5 + width);
  line(c, x, y, x + dx, y + dy, color, width);
  c.fillStyle = color;
  c.beginPath();
  c.moveTo(x + dx + u, y + dy + v);
  c.lineTo(x + dx - a * u + a * 0.54 * v, y + dy - a * v - a * 0.54 * u);
  c.lineTo(x + dx - a * u - a * 0.54 * v, y + dy - a * v + a * 0.54 * u);
  c.closePath();
  c.fill();
}

export function release(canvas: HTMLCanvasElement, d: Readout) {
  const { ctx: c, w, h } = canvas2d(canvas);
  if (!w || !h) return;
  const { take: t, index, micro: k } = d;
  const e = t.events[index]!,
    j = (e.key - t.card.first_key) * 2;
  const origin = Math.min(t.escapes[2 * index]![0], t.escapes[2 * index + 1]![0]);
  const wide = w > 510,
    plotH = clip(0.235 * h, 40, 90),
    bottom = h - plotH - 26,
    mid = bottom * 0.52;
  const px = Math.min((w * 0.5 - 18) / 8.7, (bottom - 38) / 4.9);
  const peak = Math.max(0.001, edgePeak(d, 5));
  const X = (i: number) => 8 + ((w - 16) * i) / (t.edgeRows - 1);
  const Y = (f: number) => h - 19 - (plotH * f) / peak;
  const interval = (wide ? 48 : 96) * (t.edgeRows / 512);
  for (let i = 0; i < t.edgeRows; i += 48) {
    line(c, X(i), bottom + 4, X(i), h - 17, grid);
    if (i % interval === 0)
      label(c, X(i), h - 3, i / 48 - 4 + (i + interval >= t.edgeRows ? " ms" : ""), fog, 10,
        i === 0 ? "left" : i + interval >= t.edgeRows ? "right" : "center");
  }
  line(c, 0, Y(0), w, Y(0), grid);
  for (const r of [0, 1]) {
    const color = r ? mint : gold,
      wire = t.wires[j + r]!,
      base = (r * w) / 2;
    const read = (n: number, i = k) => edge(d, r, i, n);
    const slip = 192 + t.escapes[2 * index + r]![0] - origin;
    const height = read(0) - 1000 * wire.clearance,
      bend = read(3),
      load = read(5),
      side = read(6);
    const length = t.card.leaf_length_m * 1000,
      reach = length - wire.overlap * 1000;
    const ox = base + w * 0.25 - px * 3.05,
      oy = mid + 0.69 * px,
      root = oy - height * px;
    const cx = ox + (reach + read(2)) * px,
      cy = oy - read(1) * px;
    const state = k >= slip ? "Free" : load > 0 ? "Loaded" : "Rising";
    c.save();
    c.beginPath();
    c.rect(base + 3, 1, w / 2 - 6, bottom - 3);
    c.clip();
    c.fillStyle = color + (r === d.rank ? "10" : "05");
    c.fillRect(base, 0, w / 2, bottom);
    for (let u = -1; u <= 8; u++) line(c, ox + u * px, 25, ox + u * px, bottom - 20, grid);
    for (let y = -2; y < 4; y++)
      if (oy - y * px > 25 && oy - y * px < bottom - 20)
        line(c, base + 5, oy - y * px, base + w / 2 - 5, oy - y * px, y === 0 ? "#aec9d360" : grid);
    label(c, base + 10, 16, (r ? "Front" : "Back") + " 8′", color, wide ? 13 : 11);
    label(c, base + w / 2 - 10, 16, state, white, wide ? 13 : 11, "right");
    c.save();
    if (r === 1) {
      // The second jack faces the first. The saved lateral coordinate
      // is local to the leaf, so reflect the geometry and forces together.
      c.translate(2 * base + w / 2, 0);
      c.scale(-1, 1);
    }
    const body = c.createLinearGradient(ox - px, 0, ox, 0);
    body.addColorStop(0, "#37251b");
    body.addColorStop(0.56, "#d8a259");
    body.addColorStop(0.74, "#fce2a1");
    body.addColorStop(1, "#84532c");
    c.fillStyle = body;
    c.fillRect(ox - px, root - px * 0.44, px, bottom - root + px * 0.44);
    line(c, ox - px * 0.5, root - 0.4 * px, ox - px * 0.5, bottom, "#72401c", 1.4);
    dot(c, ox - px * 0.5, root, px * 0.16, ink);
    dot(c, ox - px * 0.5, root, px * 0.11, white);
    // Euler–Bernoulli point-load deflection and its foreshortening
    // integral. A free tongue has no solved flyback. Omit its outline.
    if (k < slip) {
      const a = reach + read(2),
        station = read(4);
      const tipSlope = (1.5 * bend) / a,
        tail = Math.max(0, length - station);
      c.beginPath();
      for (let n = 0; n <= 32; n++) {
        const u = n / 32;
        const shorten = ((9 * bend * bend) / (8 * a)) * ((4 * u ** 3) / 3 - u ** 4 + u ** 5 / 5);
        c.lineTo(ox + px * (u * station - shorten), root + (px * bend * u * u * (3 - u)) / 2);
      }
      c.lineTo(
        cx + (px * tail) / Math.hypot(1, tipSlope),
        root + px * (bend + (tail * tipSlope) / Math.hypot(1, tipSlope)),
      );
      c.strokeStyle = "#603e29";
      c.lineWidth = Math.max(3, wire.thickness * 1000 * px);
      c.stroke();
      c.strokeStyle = color;
      c.lineWidth = Math.max(1.5, c.lineWidth * 0.72);
      c.stroke();
    }
    if (enabled("history")) {
      c.beginPath();
      for (let n = Math.max(0, k - 145); n <= k; n++)
        c.lineTo(ox + (reach + read(2, n)) * px, oy - read(1, n) * px);
      c.strokeStyle = color + "aa";
      c.lineWidth = 1.8;
      c.stroke();
      for (let n = k - 12; n >= Math.max(0, k - 145); n -= 12)
        dot(c, ox + (reach + read(2, n)) * px, oy - read(1, n) * px, 1.7, color + "bd");
    }
    const radius = Math.max(2.8, wire.diameter * 500 * px);
    dot(c, cx, cy, radius * 2.5, color + "18");
    dot(c, cx, cy, radius + 1.4, ink);
    dot(c, cx, cy, radius, color);
    dot(c, cx - radius * 0.26, cy - radius * 0.29, radius * 0.42, white);
    if (enabled("vectors")) {
      const unit = Math.min(px * 1.45, (cy - 25) * 0.84) / peak;
      arrow(c, cx, cy, 0, -unit * load, color);
      arrow(c, cx, cy, unit * side, 0, blue);
    }
    c.restore();
    if (enabled("vectors") && wide && load > 0)
      label(c, base + w * 0.25, 34, load.toFixed(3) + " N ↑", color, 11, "center");
    c.fillStyle = "#101b20";
    c.fillRect(base, bottom - 21, w / 2, 21);
    label(
      c,
      base + w * 0.25,
      bottom - 6,
      k >= slip
        ? "Released +" + (k - slip) + " steps"
        : (wide ? "Tip remaining  " : "") + (1000 * (length - read(4))).toFixed(1) + " µm",
      color,
      wide ? 12 : 10,
      "center",
    );
    c.restore();
    line(c, X(slip), bottom + 4, X(slip), Y(0), color + "82", 1);
    c.beginPath();
    for (let n = 0; n < t.edgeRows; n++) c.lineTo(X(n), Y(read(5, n)));
    c.lineWidth = r === d.rank ? 2 : 1.35;
    c.strokeStyle = color;
    c.stroke();
    dot(c, X(k), Y(load), 3.4, color);
  }
  line(c, X(k), bottom, X(k), Y(0) + 3, white, 1.4);
  canvas.dataset.clock = String(origin + k - 192);
  canvas.dataset.load = String(edge(d, d.rank, k, 5));
}
type Project = (x: number, y: number, z: number) => Point;
// The mesh and volume assignment are fixed for a take. Project these
// centers anew each frame so the camera and section can move independently.
const cavityCenters = new WeakMap<Take, [number, number][]>();
function volumeCenters(t: Take) {
  const cached = cavityCenters.get(t);
  if (cached) return cached;
  const air = new Map<number, [number, number, number]>();
  for (const [j, [u, v]] of t.nodes.entries()) {
    const id = t.airMap[j]!,
      a = air.get(id) ?? [0, 0, 0];
    a[0] += u * t.card.mesh;
    a[1] += -v * t.card.mesh;
    a[2]++;
    air.set(id, a);
  }
  const centers = Array.from(air.values(), ([x, z, n]): [number, number] => [x / n, z / n]);
  cavityCenters.set(t, centers);
  return centers;
}
export function labels(d: Readout, project: Project, on: boolean, shot: string, split?: CrossSection) {
  const { take: t, p, frame: f, index, view } = d,
    e = t.events[index]!;
  const { ctx: c, w, h } = canvas2d(el("pins") as HTMLCanvasElement),
    compact = w < 550;
  const key = (e.key - t.card.first_key) * 2,
    wire = t.wires[key]!;
  if (!w || !h || el("model").style.visibility === "hidden") return;
  if ((view === "field" || view === "air") && enabled("raw")) {
    c.fillStyle = "#e1f5ff85";
    if (split || view === "field") {
      for (const [j, [u, v]] of t.nodes.entries()) {
        const x = u * t.card.mesh,
          z = -v * t.card.mesh;
        const q = project(x, split ? boardY + split.height[j]! : 0, z);
        if (Math.abs(q.z) <= 1) c.fillRect(q.x - 0.75, q.y - 0.75, 1.5, 1.5);
      }
    }
    if (split || view === "air") {
      for (const [x, z] of volumeCenters(t)) {
        const a = project(x, split ? cavityY : 0, z);
        if (Math.abs(a.z) <= 1) dot(c, a.x, a.y, 2, white);
      }
    }
  }
  if (!on && view !== "bridge") return;
  function pin(point: Point, tx: number, ty: number, title: string, subtitle: string, col: string) {
    if (Math.abs(point.z) > 1 || point.x < 0 || point.x > w || point.y < 0 || point.y > h) return;
    const fs = compact ? 9 : 11;
    c.font = fs + "px" + mono;
    const width = 16 + Math.max(c.measureText(title).width, c.measureText(subtitle).width);
    const left = clip(tx < 0.5 ? tx * w : tx * w - width, 7, w - width - 7),
      top = clip(ty * h, 8, h - 52);
    const anchor = tx < 0.5 ? left + width : left;
    line(c, point.x, point.y, anchor, top + 20, col + "c9", 1);
    dot(c, point.x, point.y, 5, ink);
    dot(c, point.x, point.y, 3, col);
    c.fillStyle = "#091116eF";
    c.strokeStyle = col + "75";
    c.lineWidth = 1;
    c.beginPath();
    c.roundRect(left, top, width, 39, 5);
    c.fill();
    c.stroke();
    label(c, left + 8, top + 14, title, col, fs);
    label(c, left + 8, top + 29, subtitle, white, fs);
  }
  if (view === "air" || view === "field") {
    const [x, y] = t.nodes[d.node]!,
      h0 = t.card.mesh;
    if (split) {
      const q = project(x * h0, boardY + split.height[d.node]!, -y * h0),
        r = project(x * h0, cavityY, -y * h0);
      const u = cell({ ...d, view: "field" }, f, d.node),
        pressure = cell({ ...d, view: "air" }, f, d.node);
      c.setLineDash([4, 3]);
      line(c, q.x, q.y, r.x, r.y, white);
      c.setLineDash([]);
      pin(q, 0.83, compact ? 0.22 : 0.12, "Plate", u.toFixed(2) + " mm/s", gold);
      pin(r, 0.03, compact ? 0.59 : 0.653, "Case air", pressure.toFixed(2) + " Pa", mint);
      if (!compact) {
        const rib = t.ribs[1]!;
        pin(project(rib[2], 0.021, -rib[0]), 0.97, 0.625, "Ribs", t.ribs.length + " strips", white);
      }
      return;
    }
    const point = project(x * h0, 0.002, -y * h0);
    c.strokeStyle = white;
    c.lineWidth = 1.5;
    c.beginPath();
    c.arc(point.x, point.y, 7, 0, Math.PI * 2);
    c.stroke();
    if (!compact)
      pin(
        point,
        point.x < w / 2 ? 0.18 : 0.87,
        0.76,
        "Probe " + (d.node + 1),
        (x * h0 * 1000).toFixed(0) + " × " + (y * h0 * 1000).toFixed(0) + " mm",
        gold,
      );
    return;
  }
  if (view === "bridge") {
    const arrows = enabled("arrows");
    if (enabled("powerHistory")) {
      const begin = d.node < 0 ? 0 : (d.node - t.card.first_key) * 2;
      const end = d.node < 0 ? t.wires.length : begin + 2;
      // Each exported power is a signed window mean. Summing over
      // the two ports and multiplying by dt gives net work in µJ.
      // Reuse only overlapping all-key frames. A port page write
      // invalidates the window, even when the ring slot is reused.
      const previous = d.node < 0 ? p.bridgePower : undefined;
      const history = new Float64Array(48);
      let peak = 0,
        work = 0;
      for (let n = 0; n < history.length; n++) {
        const frame = f + n - 47;
        let sum = previous?.sums[frame - previous.first];
        if (sum === undefined) {
          sum = 0;
          for (let j = begin; j < end; j++) sum += port(t, p, frame, j, 0) + port(t, p, frame, j, 1);
        }
        history[n] = sum;
        peak = Math.max(peak, Math.abs(sum));
        work += sum / 60;
      }
      if (d.node < 0) p.bridgePower = { first: f - 47, sums: history };
      const x = 10,
        y = h - 33,
        step = compact ? 2.9 : 4.9;
      c.fillStyle = "#081315ee";
      c.fillRect(x - 4, y - 42, step * 48 + 8, 67);
      label(
        c,
        x,
        y - 29,
        (d.node < 0 ? "All" : note(d.node)) + " · " + fmt(work, 1) + " µJ / 0.8 s",
        white,
        compact ? 9 : 11,
      );
      line(c, x, y, x + 48 * step, y, grid);
      if (peak)
        history.forEach((value, n) => {
          c.fillStyle = value >= 0 ? gold : blue;
          c.fillRect(x + n * step, y, step - 0.55, (-21 * value) / peak);
        });
    }
    let gain = 0,
      loss = 0,
      plus = 0,
      minus = 0;
    for (let i = 0; i < t.wires.length; i++) {
      const a = t.wires[i]!,
        value = port(t, p, f, i, 0) + port(t, p, f, i, 1);
      const r = clip(Math.sqrt(Math.abs(value)) * 0.67, 1.4, 19);
      const pt = project(a.x, t.card.bridge_height_m, -a.length);
      const col = value === 0 ? fog : value > 0 ? gold : blue;
      if (arrows && value && (r > 3 || d.node === a.key)) {
        const nut = project(a.x, t.card.bridge_height_m, 0);
        const angle = Math.atan2(nut.y - pt.y, nut.x - pt.x);
        const u = Math.cos(angle),
          v = Math.sin(angle),
          length = Math.min(48, 9 + 2 * r);
        const start = r + 3 + (value > 0 ? length : 0),
          delta = value > 0 ? -length : length;
        arrow(c, pt.x + u * start, pt.y + v * start, u * delta, v * delta, col, 1.6);
      }
      if (d.node === a.key) {
        c.strokeStyle = white;
        c.lineWidth = 1;
        c.beginPath();
        c.arc(pt.x, pt.y, r + 4, 0, Math.PI * 2);
        c.stroke();
      }
      if (value > gain) {
        plus = i;
        gain = value;
      }
      if (value < loss) {
        minus = i;
        loss = value;
      }
      dot(c, pt.x, pt.y, r + 3, col + "30");
      dot(c, pt.x, pt.y, r, ink);
      dot(c, pt.x, pt.y, r * 0.8, col);
    }
    if (!on) return;
    if (d.node >= 0) {
      const j = (d.node - t.card.first_key) * 2;
      for (const r of [0, 1]) {
        const wire = t.wires[j + r]!,
          amount = port(t, p, f, j + r, 0) + port(t, p, f, j + r, 1);
        pin(
          project(wire.x, t.card.bridge_height_m, -wire.length),
          r ? 0.95 : 0.03,
          r ? 0.31 : 0.66,
          note(wire.key) + (r ? " · Front" : " · Back"),
          fmt(amount) + " µW",
          amount === 0 ? fog : amount > 0 ? gold : blue,
        );
      }
      return;
    }
    for (const [i, a, up] of [
      [plus, gain, true],
      [minus, loss, false],
    ] as const) {
      if (!a) continue;
      const wire = t.wires[i]!;
      pin(
        project(wire.x, t.card.bridge_height_m, -wire.length),
        up ? 0.03 : 0.965,
        up ? 0.74 : 0.29,
        note(wire.key) + (i % 2 ? " · Front" : " · Back"),
        fmt(a) + " µW",
        up ? gold : blue,
      );
    }
    return;
  }
  if (view === "case" && shot !== "full" && shot !== "desk") {
    if (shot === "rose")
      pin(
        project(0.223, 0.003, -(t.card.vent_y ?? 0.553)),
        0.028,
        0.72,
        "Rose",
        fmt((p.breath[2 * f] ?? 0) * 1e6, 0) + " cm³/s",
        mint,
      );
    if (shot === "pluck") {
      for (let j = 0; j < 2; j++) {
        const a = t.wires[52 + j]!;
        pin(
          project(a.x, 0.022, -a.pluck),
          j ? 0.94 : 0.04,
          j ? 0.69 : 0.32,
          j ? "Front 8′" : "Back 8′",
          (a.pluck * 1000).toFixed(1) + " mm to nut",
          j ? mint : gold,
        );
      }
    }
    return;
  }
  const resting = d.s < t.events[0]!.on;
  if (view === "keys") {
    for (let r = 0; r < 2; r++) {
      const a = t.wires[key + r]!;
      pin(
        project(a.x, 0.022, -a.pluck),
        r ? 0.975 : 0.024,
        r ? 0.68 : 0.33,
        (r ? "Front · " : "Back · ") + note(e.key),
        energy(t, p, f, key + r).toFixed(1) + " µJ",
        r ? mint : gold,
      );
    }
  } else {
    const at = project(wire.x, t.card.bridge_height_m, -wire.length);
    pin(
      at,
      0.02,
      0.69,
      resting ? "Bridge" : note(e.key) + " · Bridge",
      resting
        ? "Two 8′ choirs"
        : !t.assets["port-0"]
          ? "Pair · " + fmt(energy(t, p, f, key) + energy(t, p, f, key + 1), 1) + " µJ"
          : fmt(
              port(t, p, f, key, 0) +
                port(t, p, f, key, 1) +
                port(t, p, f, key + 1, 0) +
                port(t, p, f, key + 1, 1),
              0,
            ) + " µW",
      gold,
    );
    if (!compact)
      pin(
        project(0.223, 0.004, -(t.card.vent_y ?? 0.553)),
        0.955,
        0.34,
        "Rose flow",
        fmt((p.breath[2 * f] ?? 0) * 1e6, 0) + " cm³/s",
        mint,
      );
  }
}

export function wave(canvas: HTMLCanvasElement, d: Readout) {
  const { ctx: c, w, h } = canvas2d(canvas),
    { take: t, p, index, micro, rank } = d;
  const wire = t.wires[(t.events[index]!.key - t.card.first_key) * 2 + rank]!;
  const x = (i: number) => 19 + ((w - 38) * i) / 48;
  const y = (a: number) => h * (a ? 0.7 : 0.276),
    range = h * 0.163,
    pluck = x((48 * wire.pluck) / wire.length);
  const read = (k: number, a: number, i: number) =>
    p.wave[(((((index * 2) % 192) + rank) * 33 + k) * 2 + a) * 49 + i]! / 2000;
  for (let i = 0; i <= 48; i += 4) line(c, x(i), h * 0.09, x(i), h * 0.9);
  for (let a = 0; a < 2; a++) {
    const col = a ? mint : gold;
    const Y = (k: number, i: number) => y(a) - read(k, a, i) * range;
    for (let i = -2; i <= 2; i++)
      line(c, x(0), y(a) + (i * range) / 2, x(48), y(a) + (i * range) / 2, i === 0 ? "#a8ced455" : grid);
    for (let k = Math.max(0, micro - 6); k <= micro; k++) {
      c.beginPath();
      for (let j = 0; j < 49; j++) c.lineTo(x(j), Y(k, j));
      c.lineWidth = k === micro ? 2.3 : 1;
      c.strokeStyle = k === micro ? col : col + "38";
      c.stroke();
      if (k === micro) {
        c.lineTo(x(48), y(a));
        c.lineTo(x(0), y(a));
        c.closePath();
        c.fillStyle = col + "1c";
        c.fill();
        for (let j = 0; j < 49; j++) dot(c, x(j), Y(k, j), 1.8, col);
      }
    }
    label(c, x(0), y(a) - range - 3, a ? "ACROSS" : "UP", col, 10);
    label(c, x(48), y(a) - range - 3, "+1 mm", fog, 10, "right");
    dot(c, x(0), Y(micro, 0), 4, white);
    dot(c, x(48), Y(micro, 48), 4, white);
  }
  c.setLineDash([3, 4]);
  line(c, pluck, h * 0.08, pluck, h * 0.895, white);
  c.setLineDash([]);
  label(c, Math.max(74, pluck), h * 0.485, "Quill " + (wire.pluck * 1000).toFixed(1) + " mm", white, 10);
  label(c, x(0), h - 5, "Nut", white);
  label(
    c,
    w / 2,
    h - 5,
    (wire.length * 1000).toFixed(1) + " mm   ·   " + wire.tension.toFixed(1) + " N",
    fog,
    11,
    "center",
  );
  label(c, x(48), h - 5, "Bridge", white, 11, "right");
}

// Numerical FFT of the microphone, Hann weighted and calibrated to Pa
// for a sinusoid centred on a bin. No audio node is connected to it.
const N = 4096;
const microphone = realSpectrum(new Float32Array(hann(N)), { single: true, recurrence: true });
function transform(data: Float32Array, sample: number, bins: number) {
  const { re, im } = microphone(data, sample - N / 2, bins);
  // Cache a separate column. The transform reuses scratch at the next sample.
  const result = new Float32Array(bins);
  // 2 Pa FS, positive side ×2, Hann coherent gain 1/2.
  for (let j = 0; j < bins; j++) result[j] = (Math.hypot(re[j]!, im[j]!) * 8) / N;
  return result;
}
const colours = [
  [9, 17, 27],
  [22, 34, 67],
  [37, 69, 128],
  [21, 150, 163],
  [82, 215, 182],
  [255, 194, 83],
  [255, 253, 213],
];
const px = Array.from({ length: 256 }, (_, i) => {
  const f = (i * 6) / 255,
    a = Math.min(5, Math.floor(f));
  return colours[a]!.map((v, k) => v + (f - a) * (colours[a + 1]![k]! - v));
});
const bottom = 60,
  top = 8400,
  fr = (fraction: number) => top * (bottom / top) ** fraction;
let audioKey: WeakRef<AudioBuffer> | undefined,
  lastColumn = NaN;
const bands = new Map<number, Float32Array>();
const raster = document.createElement("canvas");
raster.width = 301;
raster.height = 256;
const brush = raster.getContext("2d")!;
const img = brush.createImageData(301, 256);
const lut = Float32Array.from({ length: 256 }, (_, i) => (fr(i / 255) * N) / 48000);
export function spectrogram(chart: HTMLCanvasElement, d: Readout, select: number) {
  const { ctx: c, w, h } = canvas2d(chart),
    { audio, s, take: t, index } = d;
  if (audio !== audioKey?.deref()) {
    audioKey = new WeakRef(audio);
    lastColumn = NaN;
    bands.clear();
  }
  const a = audio.getChannelData(0),
    centre = Math.round(s * 125),
    event = t.events[index]!;
  const x = 42,
    b = 35,
    width = w - x - 9,
    height = h - b - 25;
  const Y = (hz: number) => b + (height * Math.log(hz / top)) / Math.log(bottom / top);
  const bin = N / audio.sampleRate;
  // Both the 48 kHz raster and the guide read floor(position) and its right neighbour.
  const bins = Math.min(N / 2, Math.floor(Math.max(lut[0]!, top * bin)) + 2);
  // Scroll the exact existing RGBA pixels on a continuous play or a
  // small seek. Only the incoming FFT columns need log interpolation.
  const step = centre - lastColumn,
    overlap = Math.max(0, 301 - Math.abs(step)) || 0;
  const begin = step > 0 ? overlap : 0,
    end = step < 0 ? 301 - overlap : 301;
  if (step && overlap) {
    const shift = 4 * Math.abs(step);
    for (let row = 0; row < 256; row++) {
      const b = row * 301 * 4;
      img.data.copyWithin(
        b + (step < 0 ? shift : 0),
        b + (step > 0 ? shift : 0),
        b + 1204 - (step < 0 ? shift : 0),
      );
    }
  }
  for (let i = begin; i < end && step !== 0; i++) {
    const j = centre + i - 150;
    let spectrum = bands.get(j);
    if (!spectrum) {
      spectrum = transform(a, j * 384, bins);
      bands.set(j, spectrum);
    }
    for (let k = 0; k < 256; k++) {
      const pos = lut[k]!,
        lo = Math.floor(pos);
      const amp = spectrum[lo]! + (pos - lo) * (spectrum[lo + 1]! - spectrum[lo]!);
      // Fixed log scale, 20 μPa to 200 mPa.
      const colour = px[clip(Math.round((255 * Math.log10(amp / 2e-5)) / 4), 0, 255)]!;
      const at = (k * 301 + i) * 4;
      img.data[at] = colour[0]!;
      img.data[at + 1] = colour[1]!;
      img.data[at + 2] = colour[2]!;
      img.data[at + 3] = 255;
    }
  }
  for (const j of bands.keys()) if (Math.abs(j - centre) > 162) bands.delete(j);
  if (step !== 0) brush.putImageData(img, 0, 0);
  lastColumn = centre;
  c.drawImage(raster, x, b, width, height);
  for (const hz of [64, 125, 250, 500, 1000, 2000, 4000, 8000]) {
    label(c, x - 6, Y(hz) + 3, hz > 999 ? hz / 1000 + "k" : String(hz), fog, 10, "right");
    line(c, x, Y(hz), x + width, Y(hz), grid);
  }
  line(c, x + width * 0.5, b, x + width * 0.5, b + height, white);
  const hz = select || freq(event.key);
  const pos = hz * bin,
    lo = Math.floor(pos);
  let active = bands.get(centre)!;
  // An out-of-chart selection can change while the centre stays cached.
  if (lo + 1 >= active.length && active.length < N / 2) {
    active = transform(a, centre * 384, N / 2);
    bands.set(centre, active);
  }
  let peak = Math.ceil(bottom * bin);
  for (let i = peak + 1; i <= top * bin; i++) if (active[i]! > active[peak]!) peak = i;
  const peakLabel = active[peak]! < 2e-5 ? "Silence" : "Peak " + Math.round(peak / bin) + " Hz";
  label(c, 4, 16, peakLabel, white, 12);
  // Use the same interpolation as the raster at the guide. A nominal
  // 440 Hz A must not be labelled as the neighbouring 445.3 Hz bin.
  const magnitude = active[lo]! + (pos - lo) * (active[lo + 1]! - active[lo]!);
  label(
    c,
    w - 7,
    16,
    (select ? "" : note(event.key) + " · ") +
      Math.round(hz) +
      " Hz   " +
      (magnitude * 1000).toFixed(2) +
      " mPa",
    gold,
    11,
    "right",
  );
  for (let k = 1; k * hz <= top && k <= 8; k++) {
    const y = Y(k * hz);
    if (k === 1) line(c, x, y, x + width, y, gold);
    dot(c, x + width / 2, y, 3.3, ink);
    dot(c, x + width / 2, y, 2, k === 1 ? gold : mint);
    label(c, x + width / 2 + 7, y + 3, "×" + k, white, 10);
  }
  label(c, x, h - 4, "−1.2 s");
  label(c, x + width / 2, h - 4, "Now", white, 11, "center");
  label(c, x + width, h - 4, "+1.2 s", fog, 11, "right");
  text(
    "chartLegend",
    (audio.numberOfChannels === 2 ? "Left" : document.body.dataset.mic === "seat" ? "Keyboard" : "Direct") +
      " · 20 µPa – 200 mPa · 11.7 Hz bins",
  );
}
export function frequencyAt(y: number, height: number) {
  return fr(clip((y - 35) / (height - 60), 0, 1));
}
// The shared chart and closest()'s points describe the same last-painted stroke.
// Only the take's fixed score and escapes enter this view, never the audio clock.
type TouchPlot = {
  chart: HTMLCanvasElement;
  take: Take;
  index: number;
  w: number;
  h: number;
  dpr: number;
  fonts: Promise<FontFaceSet>;
};
let touchPlot: TouchPlot | undefined;
function forgetTouchPlot() {
  touchPlot = undefined;
}
let points: { x: number; y: number; i: number }[] = [];
export function closest(x: number, y: number) {
  let radius = 625,
    best = -1;
  for (const q of points) {
    const r = (x - q.x) ** 2 + (y - q.y) ** 2;
    if (r < radius) {
      radius = r;
      best = q.i;
    }
  }
  return best;
}
export function touches(chart: HTMLCanvasElement, d: Readout) {
  const { take: t, index } = d,
    dpr = pixelRatio();
  if (
    touchPlot?.chart === chart &&
    touchPlot.take === t &&
    touchPlot.index === index &&
    touchPlot.dpr === dpr &&
    touchPlot.w === chart.clientWidth &&
    touchPlot.h === chart.clientHeight &&
    chart.width === Math.round(touchPlot.w * dpr) &&
    chart.height === Math.round(touchPlot.h * dpr) &&
    document.fonts?.status === "loaded" &&
    touchPlot.fonts === document.fonts.ready
  )
    return;
  if (touchPlot?.chart !== chart) {
    forgetTouchPlot();
    chart.addEventListener("contextrestored", forgetTouchPlot);
  }
  const { ctx: c, w, h } = canvas2d(chart),
    key = t.events[index]!.key;
  const start = 39,
    end = w - 12,
    base = h * 0.648;
  const X = (k: number) => start + ((k - 36) * (end - start)) / 56;
  let max = 0;
  for (const a of t.escapes) max = Math.max(max, a[4] * 1e6);
  const range = Math.max(700, Math.ceil(max / 100) * 100);
  const Y = (val: number) => base - (base - 36) * (val / range);
  c.fillStyle = "#ffcc7718";
  c.fillRect(X(key - 0.5), 28, X(key + 1) - X(key), base - 28);
  label(c, 4, 14, "Work to slip · µJ", white, 11);
  label(c, w - 9, 14, "Back 8′", gold, 11, "right");
  label(c, w - 76, 14, "Front 8′", mint, 11, "right");
  for (let k = 36; k <= 91; k += 6) {
    line(c, X(k), 27, X(k), base);
    if (k % 12 === 0) label(c, X(k), base + 15, note(k), fog, 10, "center");
  }
  for (let val = 0; val <= range; val += 200) {
    label(c, start - 7, Y(val) + 4, String(val), fog, 10, "right");
    line(c, start, Y(val), end, Y(val));
  }
  points = [];
  const repeats: number[] = [];
  for (const [i, e] of t.events.entries()) {
    if (e.key === key) repeats.push(i);
    for (let r = 0; r < 2; r++) {
      const x = X(e.key),
        y = Y(t.escapes[2 * i + r]![4] * 1e6);
      points.push({ x, y, i });
      dot(c, x, y, 2.3, (r ? mint : gold) + (e.key === key ? "ae" : "41"));
    }
  }
  for (let r = 0; r < 2; r++) {
    const { x, y } = points[2 * index + r]!;
    c.strokeStyle = white;
    c.lineWidth = 1.3;
    c.beginPath();
    c.arc(x, y, 6, 0, Math.PI * 2);
    c.stroke();
  }
  const top = base + 41;
  label(c, 4, top, note(key) + " · " + repeats.length + " attacks", white);
  label(c, w - 7, top, "Key rise · ms", fog, 10, "right");
  for (const [k, i] of repeats.entries()) {
    const x = start + ((k + 0.5) * (end - start)) / repeats.length;
    const y = h - 6 - (h - 55 - base) * (t.events[i]!.rise / 0.042);
    const col = i === index ? white : "#59767c";
    line(c, x, h - 6, x, y, col, Math.min(9, ((end - start) / repeats.length) * 0.6));
    points.push({ x, y, i });
  }
  const event = t.events[index]!;
  text(
    "chartLegend",
    note(key) +
      " · " +
      (event.rise * 1000).toFixed(1) +
      " ms rise  /  " +
      [0, 1].map((r) => (t.escapes[2 * index + r]![4] * 1e6).toFixed(0)).join(" + ") +
      " µJ",
  );
  // A new font loading cycle replaces ready, even if it finishes between frames.
  if (document.fonts?.status === "loaded")
    touchPlot = { chart, take: t, index, w, h, dpr, fonts: document.fonts.ready };
}

/** Relative release phase is a kinematic guide. The pressure bars are
 * independently measured from the two radiated microphone signals. */
export function unison(chart: HTMLCanvasElement, d: Readout, other: Take, partial: number, mic: string) {
  const { ctx: c, w, h } = canvas2d(chart),
    { take, index } = d;
  const e = take.events[index]!,
    frequency = freq(e.key) * partial;
  const compact = w < 510,
    fs = compact ? 10 : 12,
    cy = h * 0.276,
    radius = Math.min(h * 0.16, w * 0.143),
    split = h * 0.564;
  const pair = take.card.stagger_m ? [other, take] : [take, other];
  const pressure = (t: Take, n: number) => t.assets[mic]!.partials_uPa[index]![n - 1]! * 0.001;
  text("pairName", note(e.key) + " · " + (index + 1));
  text(
    "chartLegend",
    (mic === "room" ? "Left" : mic === "seat" ? "Keyboard" : "Direct") +
      "   ·   150 ms   /   " +
      frequency.toFixed(1) +
      " Hz   ·   " +
      (1000 / frequency).toFixed(2) +
      " ms per cycle",
  );
  for (let j = 0; j < 2; j++) {
    const t = pair[j]!,
      active = t.id === take.id;
    const x = (w * (j + 0.5)) / 2;
    const delta = (t.escapes[2 * index + 1]![0] - t.escapes[2 * index]![0]) / t.rate;
    const phase = delta * frequency * 2 * Math.PI;
    const accent = j ? mint : gold;
    const title = (j ? "Lowered 0.66 mm" : "Level quills") + (active ? "  ◉" : "");
    label(c, x, 15, title, active ? white : fog, fs, "center");
    const halo = c.createRadialGradient(x, cy, 1, x, cy, radius * 1.24);
    halo.addColorStop(0, "#0a141b");
    halo.addColorStop(0.78, "#192f37");
    halo.addColorStop(1, "#13212700");
    c.fillStyle = halo;
    c.fillRect(x - radius * 1.26, cy - radius * 1.26, radius * 2.52, radius * 2.52);
    for (let i = 0; i < 60; i++) {
      const a = (i * Math.PI) / 30,
        dx = Math.sin(a),
        dy = -Math.cos(a);
      const p = i % 5 ? 0.95 : 0.89;
      line(
        c,
        x + radius * p * dx,
        cy + radius * p * dy,
        x + radius * dx,
        cy + radius * dy,
        i % 5 ? "#76929f66" : white,
      );
    }
    c.beginPath();
    c.arc(x, cy, radius * 0.845, -Math.PI / 2, phase - Math.PI / 2, phase < 0);
    c.strokeStyle = accent + "85";
    c.lineWidth = 3;
    c.stroke();
    for (const [a, b, col] of [
      [0, 0.66, gold],
      [phase, 0.78, mint],
    ] as const) {
      const px = x + radius * b * Math.sin(a),
        py = cy - radius * b * Math.cos(a);
      line(c, x, cy, px, py, col, 2);
      dot(c, px, py, 3.3, col);
    }
    dot(c, x, cy, 3.6, white);
    const deg = Math.round(360 * delta * frequency);
    label(c, x, h * 0.49, fmt(delta * 1000, 2) + " ms  ·  " + fmt(deg, 0) + "°", white, fs, "center");
    label(c, x, h * 0.55, pressure(t, partial).toFixed(2) + " mPa", accent, fs, "center");
  }
  line(c, w / 2, 4, w / 2, split - 8);
  const start = 30,
    bottom = h - 20,
    step = (w - start - 6) / 8;
  const ordinate = (v: number) =>
    bottom - (bottom - split - 16) * clip((20 * Math.log10(v / 1000) + 86) / 80, 0, 1);
  for (const v of [0.1, 1, 10, 100]) {
    const py = ordinate(v);
    line(c, start, py, w - 3, py);
    label(c, start - 4, py + 3, String(v), fog, 9, "right");
  }
  for (let k = 1; k <= 8; k++) {
    const x = start + (k - 0.5) * step;
    if (k === partial) {
      c.fillStyle = "#fff0b812";
      c.fillRect(x - step * 0.48, split + 7, step * 0.96, h - split - 8);
    }
    for (let j = 0; j < 2; j++) {
      const y = ordinate(pressure(pair[j]!, k));
      const width = Math.min(17, step * 0.32);
      c.fillStyle = j ? mint : gold;
      c.fillRect(x + (j ? 1 : -width - 1), y, width, bottom - y);
    }
    label(c, x, bottom + 14, "×" + k, k === partial ? white : fog, fs, "center");
  }
  chart.dataset.partial = String(partial);
  chart.dataset.take = take.id;
}

// The 60 Hz summary loses every reversal inside a cycle. The step trace
// keeps the same two work-conjugate contact coordinates as the solve.
function atBridge(d: Readout) {
  const offset = (((2 * d.index) % 192) + d.rank) * 769 * 4;
  const a = (j: number, i: number) => d.p.cycle[offset + 4 * i + j]!;
  const lift = (i: number) => a(0, i) / 16000,
    roll = (i: number) => a(1, i) / 32000;
  const v = (i: number) => a(2, i) / 200000,
    u = (i: number) => a(3, i) / 200000;
  const power = (i: number) => 1000 * (lift(i) * v(i) + roll(i) * u(i));
  return { lift, roll, v, u, power };
}
export function cycle(canvas: HTMLCanvasElement, d: Readout) {
  const { ctx: c, w, h } = canvas2d(canvas);
  const { lift, roll, v, u, power } = atBridge(d);
  const t = d.micro,
    compact = w < 525,
    mid = compact ? 0 : Math.min(0.38 * w, h * 0.86);
  const graphX = mid + 8,
    graphW = w - graphX - 8,
    X = (i: number) => graphX + (graphW * i) / 768;
  const f = compact ? 10 : 11;
  let force = 0,
    speed = 0,
    flow = 0,
    plus = 0,
    minus = 0;
  for (let i = 0; i <= 768; i++) {
    force = Math.max(force, Math.abs(lift(i)), Math.abs(roll(i)));
    speed = Math.max(speed, Math.abs(v(i)), Math.abs(u(i)));
    flow = Math.max(flow, Math.abs(power(i)));
    // A sample at tick i supplies the work for [i, i + 1). The
    // endpoint at 16 ms closes 768 intervals, not 769.
    if (i < t) {
      const work = power(i) / 48;
      plus += Math.max(work, 0);
      minus += Math.min(work, 0);
    }
  }
  const nice = (n: number) => {
    const p = Math.pow(10, Math.floor(Math.log10(Math.max(n, 1e-8))));
    return Math.max(1, Math.ceil(n / p)) * p;
  };
  const F = nice(force),
    V = nice(speed),
    P = nice(flow);
  if (!compact) {
    const side = Math.min(mid - 28, h * 0.615),
      x = mid * 0.495,
      y = h * 0.428;
    const A = (i: number) => x + (side * 0.5 * lift(i)) / F,
      B = (i: number) => y - (side * 0.5 * v(i)) / V;
    label(c, x, 14, "Lift · force × speed", white, 11, "center");
    c.fillStyle = gold + "0d";
    c.fillRect(x, y - side / 2, side / 2, side / 2);
    c.fillRect(x - side / 2, y, side / 2, side / 2);
    c.fillStyle = blue + "12";
    c.fillRect(x - side / 2, y - side / 2, side / 2, side / 2);
    c.fillRect(x, y, side / 2, side / 2);
    for (let k = -2; k <= 2; k++) {
      const a = (k * side) / 4;
      line(c, x + a, y - side / 2, x + a, y + side / 2, k ? grid : fog + "91");
      line(c, x - side / 2, y + a, x + side / 2, y + a, k ? grid : fog + "91");
    }
    label(c, x + side / 2 - 6, y - side / 2 + 14, "in", gold, 10, "right");
    label(c, x - side / 2 + 6, y - side / 2 + 14, "out", blue, 10);
    for (let i = 1; i <= 768; i++) {
      const ago = t - i;
      c.globalAlpha = ago < 0 ? 0.055 : ago < 100 ? 0.95 - 0.0076 * ago : 0.16;
      line(c, A(i - 1), B(i - 1), A(i), B(i), lift(i) * v(i) > 0 ? gold : blue, 1.3);
    }
    c.globalAlpha = 1;
    dot(c, A(t), B(t), 6, white + "43");
    dot(c, A(t), B(t), 3, white);
    label(
      c,
      x,
      y + side / 2 + 14,
      "±" + F.toFixed(2) + " N   ×   ±" + Math.round(V * 1000) + " mm/s",
      fog,
      10,
      "center",
    );
    line(c, mid, 0, mid, h);
  }
  const lane = (h - 65) / 3,
    centre = (j: number) => 21 + (j + 0.5) * lane;
  for (let i = 0; i <= 768; i += 96) {
    line(c, X(i), 20, X(i), 20 + 3 * lane);
    label(
      c,
      X(i),
      h - 29,
      i === 768 ? "16 ms" : String(i / 48),
      fog,
      10,
      i === 0 ? "left" : i === 768 ? "right" : "center",
    );
  }
  for (const [j, title, limit, unit] of [
    [0, "Force", F, " N"],
    [1, "Velocity", V * 1000, " mm/s"],
    [2, "Power", P, " mW"],
  ] as const) {
    label(
      c,
      graphX,
      centre(j) - 0.5 * lane + 8,
      title + "   ±" + Number(limit.toPrecision(3)) + unit,
      fog,
      f,
    );
    line(c, X(0), centre(j), X(768), centre(j), "#dbecf15d");
  }
  const path = (j: number, read: Sample, limit: number, col: string) => {
    const Y = (i: number) => centre(j) - (lane * 0.37 * read(i)) / limit;
    c.beginPath();
    for (let i = 0; i <= 768; i++) c.lineTo(X(i), Y(i));
    c.strokeStyle = col;
    c.lineWidth = 1.25;
    c.stroke();
    dot(c, X(t), Y(t), 3.4, ink);
    dot(c, X(t), Y(t), 2.4, col);
  };
  path(0, lift, F, gold);
  path(0, roll, F, mint);
  path(1, v, V, gold);
  path(1, u, V, mint);
  for (let i = 0; i <= 768; i++) {
    const p = power(i);
    line(
      c,
      X(i),
      centre(2),
      X(i),
      centre(2) - (lane * 0.37 * p) / P,
      p > 0 ? gold + "a5" : blue + "b0",
      Math.max(1, graphW / 730),
    );
  }
  line(c, X(t), 15, X(t), h - 43, white);
  const total = plus + minus;
  label(c, 6, h - 7, "In " + plus.toFixed(2), gold, f);
  label(c, w / 2, h - 7, "Out " + (-minus).toFixed(2), blue, f, "center");
  label(c, w - 6, h - 7, "Net " + fmt(total, 2) + " µJ", white, f, "right");
}

// The dry basis is fixed per card. Moving indicators below are mass
// projections of signed velocities, never an animation at a guessed phase.
const portraits = new WeakMap<Take, HTMLCanvasElement[]>();
function patterns(t: Take, p: Probes) {
  const old = portraits.get(t);
  if (old) return old;
  const count = t.frequencies.length;
  const nx = Math.max(...t.nodes.map((a) => a[1])) + 1,
    ny = Math.max(...t.nodes.map((a) => a[0])) + 1;
  const list = t.frequencies.map((_, j) => {
    const tile = document.createElement("canvas");
    tile.width = nx * 4;
    tile.height = ny * 4;
    const c = tile.getContext("2d")!;
    const q = t.nodes.map((_, i) => p.modes[count * i + j]!);
    let peak = 0;
    for (const value of q) peak = Math.max(peak, Math.abs(value));
    const xy = (x: number, y: number) => [(nx - 1 - y) * 4, (ny - 1 - x) * 4] as const;
    const grid = new Float32Array(nx * ny);
    for (const [i, [x, y]] of t.nodes.entries()) {
      const val = q[i]! / peak,
        a = Math.sqrt(Math.abs(val));
      grid[y * ny + x] = val;
      const [r, g, b] = val > 0 ? [255, 161, 55] : [56, 189, 255];
      c.fillStyle = "rgb(" + [17 + (r - 17) * a, 35 + (g - 35) * a, 44 + (b - 44) * a].join(",") + ")";
      const [u, v] = xy(x, y);
      c.fillRect(u, v, 4, 4);
    }
    // Contour follows the cell edges straddling a sign change.
    c.fillStyle = "#eefff9d5";
    for (const [x, y] of t.nodes) {
      const [u, v] = xy(x, y);
      const a = grid[y * ny + x]!;
      if (a * grid[y * ny + x - 1]! < 0) c.fillRect(u, v + 3.5, 4, 1);
      if (a * grid[(y - 1) * ny + x]! < 0) c.fillRect(u + 3.5, v, 1, 4);
    }
    return tile;
  });
  portraits.set(t, list);
  return list;
}
function modal(d: Readout, j: number, f: number) {
  const { take: t, p } = d;
  if (f < 0) return 0;
  return p.modes[(t.nodes.length + f) * t.frequencies.length + j] ?? 0;
}
export function pickPattern(x: number, y: number, w: number, h: number) {
  const tile = (h - 41) / 4;
  if (y < 26 || y >= h - 15 || x < w * 0.5) return -1;
  return Math.floor((y - 26) / tile) * 6 + Math.min(5, Math.floor((x / w - 0.5) * 12));
}
export function modes(chart: HTMLCanvasElement, d: Readout, which: number) {
  const { ctx: c, w, h } = canvas2d(chart),
    { take: t, p, frame: f } = d;
  const list = patterns(t, p),
    compact = w < 580,
    fs = compact ? 9 : 11;
  const energy = (j: number, i: number) => 0.5e6 * modal(d, j, i) ** 2;
  const values = list.map((_, j) => energy(j, f));
  let chosen = which;
  if (chosen < 0) chosen = values.indexOf(Math.max(...values));
  d.node = chosen;
  const shape = list[chosen]!,
    hz = t.frequencies[chosen]!;
  const wide = w * 0.47 - 7,
    tall = Math.min((wide * shape.height) / shape.width, h * 0.56);
  const width = (tall * shape.width) / shape.height;
  const base = h * 0.705;
  label(c, 3, 16, "No. " + (chosen + 1) + "  ·  " + hz.toFixed(1) + " Hz", white, compact ? 11 : 14);
  label(c, w * 0.5, 16, compact ? "24 dry modes" : "Select a pattern   ·   low → high", fog, fs);
  const left = 4 + (wide - width) * 0.5,
    top = 27 + (base - 44 - tall) / 2;
  c.drawImage(shape, left, top, width, tall);
  const pin = (x: number, y: number) =>
    [
      left + width * (1 - ((y / t.card.mesh + 0.5) * 4) / shape.width),
      top + tall * (1 - ((x / t.card.mesh + 0.5) * 4) / shape.height),
    ] as const;
  c.beginPath();
  for (const wire of t.wires) c.lineTo(...pin(wire.x, wire.length));
  c.lineWidth = compact ? 1 : 1.8;
  c.strokeStyle = "#fff6ddab";
  c.stroke();
  const key = t.events[d.index]!.key;
  const contact = t.wires[(key - t.card.first_key) * 2]!;
  const point = pin(contact.x, contact.length);
  dot(c, ...point, 5, ink);
  dot(c, ...point, 3, white);
  label(c, 4, base, note(key) + " · " + freq(key).toFixed(1) + " Hz", gold, fs);
  const tw = w / 12,
    th = (h - 41) / 4;
  for (let j = 0; j < list.length; j++) {
    const x = w * 0.5 + (j % 6) * tw,
      y = 26 + Math.floor(j / 6) * th;
    const s = Math.min((tw - 6) / shape.width, (th - 20) / shape.height);
    c.fillStyle = j === chosen ? "#4b3a28" : "#0c181e";
    c.fillRect(x + 1, y, tw - 2, th - 2);
    if (j === chosen) {
      c.strokeStyle = gold;
      c.lineWidth = 1;
      c.strokeRect(x + 1, y, tw - 2, th - 2);
    }
    c.drawImage(
      list[j]!,
      x + (tw - shape.width * s) / 2,
      y + (th - 17 - shape.height * s) * 0.5,
      shape.width * s,
      shape.height * s,
    );
    label(
      c,
      x + tw / 2,
      y + th - 8,
      compact ? String(j + 1) : t.frequencies[j]!.toFixed(0),
      j === chosen ? white : fog,
      fs,
      "center",
    );
    c.fillStyle = mint;
    c.fillRect(x + 2, y + th - 6, (tw - 4) * clip(Math.sqrt(values[j]! / 6), 0, 1), 2);
  }
  const y0 = h - 17,
    span = wide / 120;
  label(c, 4, base + 22, values[chosen]!.toFixed(4) + " µJ", mint, fs);
  for (let j = -60; j <= 60; j++) {
    const v = energy(chosen, j + f);
    c.fillStyle = j === 0 ? white : mint + "94";
    c.fillRect(
      4 + (j + 60) * span,
      y0,
      Math.max(1, span - 0.8),
      -clip(Math.sqrt(v / 6), 0, 1) * (y0 - base - 30),
    );
  }
  line(c, 4, y0, 4 + wide, y0);
  line(c, 4 + wide / 2, base + 26, 4 + wide / 2, y0, white);
  label(c, 4, h - 3, "−1 s", fog, fs);
  label(c, 4 + wide, h - 3, "+1 s", fog, fs, "right");
  text(
    "chartLegend",
    compact ? "White seams · nodes" : "White seams · nodes    /    Dot · bridge    /    Mint · 0–6 µJ (√)",
  );
  chart.dataset.mode = String(chosen);
  chart.dataset.take = t.id;
}

// Compare the written bar and its return on the same seconds axis. Match
// attacks by score identity. Chord voicing can change their arrival order.
const readings: [string, string][] = [
  [
    "One octave, two entrances",
    "Listen for the lower A just before the melody. Watch the bass lift between repeated notes, leaving the top voice to carry the line.",
  ],
  [
    "Two ways up to F sharp",
    "First the melody jumps from B to F sharp. On the repeat, listen for two quick steps through D and E before the same F sharp.",
  ],
  [
    "Two kinds of release",
    "The longer bass connections give way to shorter, repeated chords. Listen for the clear spaces before the next beat.",
  ],
  [
    "The leap",
    "The left hand repeats D and A while the right hand climbs to B. Listen for the leap from C sharp up to A.",
  ],
  [
    "After the run",
    "A tiny turn lands on A. The melody leaves a hole for the bass before C sharp starts the next phrase.",
  ],
  [
    "A note across the bar",
    "The melody leans into each bass chord a little late. Follow the last C sharp over the bar line.",
  ],
  [
    "Up to A",
    "Look for the gap before the high A, then the answering E. The rise of the key and the pitch of the string are independent.",
  ],
  [
    "Two arrivals",
    "Listen for the low turn, then for the change of harmony under the repeated E. Compare the length of the bass notes.",
  ],
  [
    "Held E, moving bass",
    "Hear the low G natural in octaves under the held E. Both bass notes climb a whole step to A.",
  ],
  [
    "Syncopation",
    "Long bars of gold cross the pulses of the bass. The right hand holds a note as the left hand changes underneath.",
  ],
  [
    "A trill with an ending",
    "Count four pairs of G sharp and F sharp the first time and five on the repeat. Listen for the slower E and F sharp that finish both trills.",
  ],
  [
    "A rising sequence",
    "The same little turn begins a step higher. Compare the length of each group and the gaps between changes of bass.",
  ],
  [
    "A trill over a held note",
    "Find the long D sharp under the alternating F sharp and G sharp. Listen for two slower steps into the open E octave.",
  ],
  [
    "The first cadence",
    "The bass chord unfurls before the melody arrives. Compare how much space is left before each new beginning.",
  ],
  [
    "A new beginning",
    "The bass sets out alone. Listen for the high B, the dip to A sharp and the trill back up from B.",
  ],
  [
    "An octave apart",
    "Follow the octave leap to B. On the way back down, listen for two C sharps close together, then a longer wait for B.",
  ],
  [
    "One hand, two lines",
    "Listen for the high G that keeps coming back. The same four fingers’ worth of time goes by a little differently at each return.",
  ],
  [
    "A change of colour",
    "The high voice drops to D above an F in the bass. On the repeat, catch the extra G that turns the two Fs into a little trill.",
  ],
  [
    "Across the hands",
    "Listen for the second attack on D across the bar line. On the repeat, a quick F slips between two Es.",
  ],
  [
    "An answering leap",
    "Hear G sharp rise to A twice. The second time, listen for B and C below it and the climb through D sharp to E.",
  ],
  [
    "Across the beat",
    "Gold notes stretch across the pale second marks. Hear where the bass supplies a new pulse under a held treble.",
  ],
  [
    "The high D",
    "E sounds twice before the climb to F sharp. Listen for the space after the leap to high D, then the quicker steps down.",
  ],
  [
    "Room for a turn",
    "Follow the turn down to A and back to B. The fingers speed up, then linger on B before the two slower notes that lead out of the trill.",
  ],
  [
    "The last descent",
    "The second time, listen to the high D and the C sharp that follows. The player leaves more air between the last few steps.",
  ],
  [
    "The final breath",
    "On the repeat, hear the high A again at the top of the rolled chord. The thumb answers an octave lower. Compare the pause after the last B before the bass returns.",
  ],
];
const grouped = new WeakMap<Take, number[][]>();
function byBar(t: Take) {
  let rows = grouped.get(t);
  if (!rows) {
    rows = Array.from({ length: 50 }, () => []);
    for (const [i, e] of t.events.entries()) rows[e.playBar - 1]!.push(i);
    grouped.set(t, rows);
  }
  return rows;
}
export function comparison(
  t: Take,
  starts: number[],
  pass: number,
  now: number,
  select: (i: number, at: number) => void,
) {
  const box = el("phrasing");
  if (starts.length !== 51) return;
  box.hidden = false;
  const first = pass < 28 ? pass % 14 : 28 + ((pass - 28) % 11),
    second = first + (first < 14 ? 14 : 11);
  const bar = first < 14 ? first + 1 : first - 13;
  const [title, story] = readings[bar - 1]!;
  const groups = byBar(t);
  const duration = t.articulation ? "finger contact" : "key hold";
  const down = (i: number) => t.articulation ? t.articulation[i]![0] / t.rate : t.events[i]!.on;
  const up = (i: number) => t.articulation ? t.articulation[i]![1] / t.rate : t.events[i]!.off;
  if (box.dataset.bar !== String(bar) || box.dataset.take !== t.id) {
    // The first bass attack in the reference is at 5.40 s. Use the
    // performed bar, including its repeat, with a little lead-in.
    for (const k of [first, second]) {
      const onset = t.events[groups[k]![0]!]!.on;
      const seconds = Math.floor(5.4 + onset - t.events[0]!.on - 0.25);
      const link = el(k === first ? "rossFirst" : "rossRepeat") as HTMLAnchorElement;
      const clock = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
      link.href = "https://www.youtube.com/watch?v=4sKVbZTb6oI&t=" + seconds + "s";
      link.textContent = (k === first ? "First " : "Repeat ") + clock + " ↗";
    }
    text(
      "attackInfo",
      "Select a note to compare the first pluck and " + duration + ". The ticks mark the two quill releases.",
    );
    box.dataset.bar = String(bar);
    box.dataset.take = t.id;
  }
  text("barTitle", "Two readings   /   Bar " + bar);
  text("listening", title);
  text("readingNote", story);
  const rows = [first, second];
  const span = Math.max(...rows.map((k) => starts[k + 1]! - starts[k]!));
  const events = rows.map((k) => groups[k]!);
  for (const [r, k] of rows.entries()) {
    const canvas = el(r === 0 ? "firstRoll" : "secondRoll") as HTMLCanvasElement;
    const play = el(r === 0 ? "readOne" : "readTwo");
    play.setAttribute("aria-pressed", String(pass === k));
    play.onclick = () => select(-1, starts[k]!);
    const { ctx: c, w, h } = canvas2d(canvas);
    if (!w || !h) continue;
    const start = starts[k]!,
      length = starts[k + 1]! - start;
    const X = (s: number) => 4 + ((w - 8) * s) / span;
    const Y = (i: number) => h - 7 - ((h - 33) * (t.events[i]!.key - 42)) / 46;
    const offset = (i: number) => down(i) - start;
    c.fillStyle = "#071319";
    c.fillRect(0, 20, X(length), h - 22);
    for (let s = 0; s < span; s++) {
      line(c, X(s), 20, X(s), h - 2, grid);
      if (s && w / span > 28) label(c, X(s) + 3, h - 5, String(s), fog, 9);
    }
    label(c, 4, 14, r ? "Repeat" : "First time", r ? mint : gold);
    label(c, w - 5, 14, length.toFixed(2) + " s", white, 11, "right");
    for (const i of events[r]!) {
      const e = t.events[i]!,
        x = X(offset(i)),
        y = Y(i),
        col = e.hand ? mint : gold;
      const right = X(Math.min(length, up(i) - start));
      c.fillStyle = col + "a8";
      c.fillRect(x, y - 1.65, Math.max(1, right - x), 3.3);
      for (let j = 0; j < 2; j++) {
        const slip = X(t.escapes[i * 2 + j]![0] / t.rate - start);
        line(c, slip, y - 3, slip, y + 3, j ? white : col);
      }
    }
    if (k === pass) line(c, X(now - start), 20, X(now - start), h - 1, white, 1.4);
    canvas.onpointerdown = (ev) => {
      let best = events[r]![0]!,
        distance = Infinity;
      for (const i of events[r]!) {
        const dx = Math.max(0, X(offset(i)) - ev.offsetX, ev.offsetX - X(up(i) - start));
        const dist = dx ** 2 + (Y(i) - ev.offsetY) ** 2;
        if (dist < distance) {
          distance = dist;
          best = i;
        }
      }
      const target = t.events[best]!;
      // Free ornaments use performed offsets, so their tick numbers differ
      // across passes. Pair the two exit notes from the end and count the
      // intervening shakes from the start. Extra alternations stand alone.
      const groups = events.map((items) => items.filter((i) => t.events[i]!.gesture === target.gesture));
      const turn = target.gesture === "turn";
      const closing = turn && groups[r]!.slice(-2).includes(best);
      // A rearticulated tie has no written attack tick. The D in bar 19
      // and E in 22 move a few ticks within their sixteenth on the repeat.
      const sixteenth = (tick: number) => Math.floor((tick % 1536) / 96);
      const peers = groups.map((items) => {
        const part = closing ? items.slice(-2) : turn ? items.slice(0, -2) : items;
        return part.filter((i) => {
          const e = t.events[i]!;
          return (
            e.key === target.key &&
            e.hand === target.hand &&
            (target.gesture !== undefined || sixteenth(e.tick) === sixteenth(target.tick))
          );
        });
      });
      const ordinal = peers[r]!.indexOf(best);
      const pair = peers.map((items) => items[ordinal]);
      const detail = pair.map((i, j) => {
        if (i === undefined) return "—";
        const a = t.escapes[i * 2]!,
          b = t.escapes[i * 2 + 1]!;
        return (
          (Math.min(a[0], b[0]) / t.rate - starts[rows[j]!]!).toFixed(3) +
          " s · " +
          Math.round(1000 * (up(i) - down(i))) +
          " ms"
        );
      });
      text("attackInfo", note(target.key) + "  /  First pluck and " + duration + "   " + detail.join("   ↔   "));
      select(best, 0);
    };
  }
}
