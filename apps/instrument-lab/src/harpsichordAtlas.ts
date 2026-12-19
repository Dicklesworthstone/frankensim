/** Projection and measurement tools. All indices address the selected
 * solve. The audio buffer is read-only, including in the spectrum view. */
import type { Take, Probes } from "./harpsichord";
import { boardY, cavityY, type CrossSection, type View, type Layer } from "./harpsichordStage";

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
export function canvas2d(c: HTMLCanvasElement) {
  const w = c.clientWidth,
    h = c.clientHeight,
    d = Math.min(2, devicePixelRatio);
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
export type Readout = {
  take: Take;
  p: Probes;
  audio: AudioBuffer;
  frame: number;
  index: number;
  s: number;
  view: View;
  layer: Layer;
  node: number;
  rank: number;
  micro: number;
  returning: boolean;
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
function cell(d: Readout, f: number, j: number) {
  const { take: t, p, layer } = d;
  if (f < 0 || f >= p.field.length / (2 * t.wires.length)) return 0;
  f %= 1440;
  if (d.view === "air")
    return (p.air[2 * (f * t.volumes + t.airMap[j]!) + Number(layer === "rms")] ?? 0) / 500;
  if (layer === "signed") return 100 * square((p.motion[f * t.nodes.length + j] ?? 0) / 127);
  return 25 * ((p.board[f * t.nodes.length + j] ?? 0) / 255) ** 2;
}
const fieldRange = (d: Readout) =>
  d.view === "air" ? (d.layer === "signed" ? 12 : 8) : d.layer === "signed" ? 20 : 14;
export function mapCells(d: Readout, codes: Int16Array, split?: CrossSection) {
  const other: Readout = { ...d, view: d.view === "field" ? "air" : "field" };
  const limit = fieldRange(other);
  let peak = 0,
    max = -1;
  const span = fieldRange(d);
  for (let j = 0; j < codes.length; j++) {
    const v = cell(d, d.frame, j);
    if (Math.abs(v) > max) {
      max = Math.abs(v);
      peak = j;
    }
    // Negative codes select the diverging map, with zero centred at -128.
    const encode = (x: number) =>
      d.layer === "rms" ? Math.round(Math.min(1, x) * 255) : -128 - Math.round(127 * clip(x, -1, 1));
    codes[j] = encode(v / span);
    if (split) {
      const opposite = cell(other, d.frame, j);
      const top = d.view === "field";
      split.height[j] = (top ? v : opposite) * 0.004;
      split.board[j] = top ? codes[j]! : encode(opposite / limit);
      split.air[j] = top ? encode(opposite / limit) : codes[j]!;
    }
  }
  if (d.node < 0) d.node = peak;
  const a = d.view === "air",
    rms = d.layer === "rms";
  const unit = a ? " Pa" : " mm/s";
  text(
    "observed",
    (a ? "Volume " + (d.take.airMap[d.node]! + 1) : "Cell " + (d.node + 1)) + (rms ? " · RMS" : " · instant"),
  );
  text("quantity", cell(d, d.frame, d.node).toFixed(2) + unit);
  text("scale", (rms ? "0 … " : "±") + span + unit);
  el("scale").classList.toggle("signed", !rms);
}
type Sample = (i: number) => number;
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
  partner = mint,
) {
  text("head" + slot, title);
  text("val" + slot, value);
  text("hint" + slot, caption);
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
  const { take: t, p, frame: f, index, view, audio } = d,
    e = t.events[index]!;
  const tracked = view === "bridge" && d.node >= 0 ? d.node : e.key;
  const j = (tracked - t.card.first_key) * 2,
    ix = index * 2;
  const a = t.escapes[ix]!,
    b = t.escapes[ix + 1]!,
    noteName = note(tracked);
  const force = (r: number) => (k: number) => p.force[(ix + r) * 321 + k]! / 20000;
  const sample = (r: number) =>
    Math.max(0, Math.floor((t.escapes[ix + r]![0] - Math.round(e.on * t.rate) - 1) / 6));
  const m = view === "jack" && !d.returning ? d.micro : sample(d.rank);
  const near: Sample = (i) => energy(t, p, f + i - 48, j),
    far: Sample = (i) => energy(t, p, f + i - 48, j + 1);
  const board = view === "field",
    air = view === "air";
  text("stamp", (d.s < t.events[0]!.on ? "Preview" : "Bar " + e.bar) + " · " + noteName);
  if (view === "cycle") {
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
    const lift = (r: number) => (k: number) => p.jack[(((ix % 192) + r) * 705 + 321 + k) * 5]! / 2000;
    trace(
      0,
      "Jack height",
      lift(d.rank)(d.micro).toFixed(2) + " mm",
      "Back / front  ·  48 ms from key up",
      384,
      d.micro,
      7,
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
        : (delta > 0 ? "Back" : "Front") + " leads " + Math.abs(delta).toFixed(2) + " ms") + "   /   40 ms",
      321,
      m,
      1,
      force(0),
      gold,
      false,
      force(1),
    );
  }
  if (view === "cycle" || view === "modes") {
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
  const centre = view === "cycle" ? t.escapes[ix + d.rank]![0] + d.micro : Math.round(d.s * t.rate);
  const channel = (ch: number) => {
    const samples = audio.getChannelData(ch);
    return (i: number) => 2 * (samples[centre - 576 + i] ?? 0);
  };
  const stereo = audio.numberOfChannels === 2;
  trace(
    2,
    "Pressure",
    fmt(1000 * channel(0)(576), 1) + " mPa",
    stereo
      ? "Chamber · left / right   /   24 ms"
      : (document.body.dataset.mic === "seat" ? "Keyboard" : "Direct · 1.05 m") + "   /   24 ms",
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
    view === "cycle"
      ? "Step " + d.micro + " / 768"
      : "Frame " + (f + 1).toLocaleString() + " / " + Math.floor((t.rate * t.seconds) / 800).toLocaleString(),
  );
}
type Point = { x: number; y: number; z: number };
type Project = (x: number, y: number, z: number) => Point;
export function labels(d: Readout, project: Project, on: boolean, shot: string, split?: CrossSection) {
  const { take: t, p, frame: f, index, view } = d,
    e = t.events[index]!;
  const { ctx: c, w, h } = canvas2d(el("pins") as HTMLCanvasElement),
    compact = w < 550;
  const key = (e.key - t.card.first_key) * 2,
    wire = t.wires[key]!;
  if (!on || !w || !h) return;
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
        project(wire.x, 0.012, -wire.length),
        up ? 0.03 : 0.965,
        up ? 0.74 : 0.29,
        note(wire.key) + (i % 2 ? " · Front" : " · Back"),
        fmt(a) + " µW",
        up ? gold : blue,
      );
    }
    return;
  }
  if (view === "case" && shot !== "full") {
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
const windowing = Float32Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N));
const reverse = Uint16Array.from({ length: N }, (_, i) => {
  let j = 0;
  for (let l = 1; l < N; l *= 2) {
    j = (j << 1) | (i & 1);
    i >>= 1;
  }
  return j;
});
function transform(data: Float32Array, sample: number) {
  const re = new Float32Array(N),
    im = new Float32Array(N);
  for (let i = 0; i < N; i++) re[reverse[i]!] = (data[sample + i - N / 2] ?? 0) * windowing[i]!;
  for (let stride = 1; stride < N; stride *= 2) {
    const a = -Math.PI / stride,
      cs = Math.cos(a),
      sn = Math.sin(a);
    let x = 1,
      y = 0;
    for (let k = 0; k < stride; k++) {
      for (let u = k; u < N; u += stride * 2) {
        const v = u + stride,
          b = re[v]! * x - im[v]! * y,
          q = re[v]! * y + im[v]! * x;
        re[v] = re[u]! - b;
        im[v] = im[u]! - q;
        re[u] = re[u]! + b;
        im[u] = im[u]! + q;
      }
      [x, y] = [x * cs - y * sn, x * sn + y * cs];
    }
  }
  // 2 Pa FS, positive side ×2, Hann coherent gain 1/2.
  for (let j = 0; j < N / 2; j++) re[j] = (Math.hypot(re[j]!, im[j]!) * 8) / N;
  return re.slice(0, N / 2);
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
      spectrum = transform(a, j * 384);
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
  const active = bands.get(centre)!;
  let peak = Math.ceil(bottom * bin);
  for (let i = peak + 1; i <= top * bin; i++) if (active[i]! > active[peak]!) peak = i;
  const peakLabel = active[peak]! < 2e-5 ? "Silence" : "Peak " + Math.round(peak / bin) + " Hz";
  label(c, 4, 16, peakLabel, white, 12);
  // Use the same interpolation as the raster at the guide. A nominal
  // 440 Hz A must not be labelled as the neighbouring 445.3 Hz bin.
  const pos = hz * bin,
    lo = Math.floor(pos);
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
  const { ctx: c, w, h } = canvas2d(chart),
    { take: t, index } = d,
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
    "Borrowed time",
    "Follow the quick E before D, then C sharp before B. These graces take time from the preceding note.",
  ],
  [
    "Two kinds of release",
    "The longer bass connections give way to shorter, repeated chords. Listen for the clear spaces before the next beat.",
  ],
  [
    "The leap",
    "Follow the jump from B to the A above it. The upper finger holds past the next attack as the other fingers come down.",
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
    "Listen for low G sharp in octaves. Follow the E carried across the change in harmony.",
  ],
  [
    "Syncopation",
    "Long bars of gold cross the pulses of the bass. The right hand holds a note as the left hand changes underneath.",
  ],
  [
    "A trill with an ending",
    "The first finger takes its time. The middle of the trill moves quickly. The last two notes need room to reach the next bar.",
  ],
  [
    "A rising sequence",
    "The same little turn begins a step higher. Compare the length of each group and the gaps between changes of bass.",
  ],
  [
    "Two fingers at once",
    "Two notes alternate with two others in the double trill. Watch the attacks separate slightly inside each pair.",
  ],
  [
    "The first cadence",
    "The bass chord unfurls before the melody arrives. Compare how much space is left before each new beginning.",
  ],
  [
    "A new beginning",
    "The bass sets out alone. Listen for the high B, its quick repetition and the trill that follows.",
  ],
  [
    "An octave apart",
    "Trace the leap up to B. The upper voice holds through the next bass attack, then descends in sixteenths.",
  ],
  [
    "One hand, two lines",
    "Listen for the high G that keeps coming back. The same four fingers’ worth of time goes by a little differently at each return.",
  ],
  [
    "A change of colour",
    "The repeated figure moves down. Compare the time left between the pairs of E and F with the longer jump to the low F.",
  ],
  [
    "Across the hands",
    "Look for the long connection to D. Listen for the changing harmony beneath the repeated pairs of notes.",
  ],
  [
    "The answering octave",
    "The G sharp and A figure answers itself an octave lower. Watch how the held notes shift the accent.",
  ],
  [
    "Across the beat",
    "Gold notes stretch across the pale second marks. Hear where the bass supplies a new pulse under a held treble.",
  ],
  [
    "The high D",
    "Listen for the climb, a brief hold on F sharp and then the large leap to D. The downward run gathers speed.",
  ],
  [
    "Room for a turn",
    "The opening figure expands into a trill, then releases into the faster notes that follow. Compare the space between attacks.",
  ],
  [
    "The last descent",
    "The second time, listen to the high D and the C sharp that follows. The player leaves more air between the last few steps.",
  ],
  [
    "The final breath",
    "Compare the wait before the turn, then the last B before the bass A. The second reading stretches both silences.",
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
  if (box.dataset.bar !== String(bar) || box.dataset.take !== t.id) {
    text(
      "attackInfo",
      "Select a note to compare the first release and key hold. The vertical ticks mark the two quill releases.",
    );
    box.dataset.bar = String(bar);
    box.dataset.take = t.id;
  }
  text("barTitle", "Two readings   /   Bar " + bar);
  text("listening", title);
  text("readingNote", story);
  const rows = [first, second];
  const span = Math.max(...rows.map((k) => starts[k + 1]! - starts[k]!));
  const groups = byBar(t);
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
    const offset = (i: number) => t.events[i]!.on - start;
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
      const right = X(Math.min(length, e.off - start));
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
        const e = t.events[i]!,
          dx = Math.max(0, X(offset(i)) - ev.offsetX, ev.offsetX - X(e.off - start));
        const dist = dx ** 2 + (Y(i) - ev.offsetY) ** 2;
        if (dist < distance) {
          distance = dist;
          best = i;
        }
      }
      const target = t.events[best]!;
      const pair = events.map((items) =>
        items.find((i) => {
          const e = t.events[i]!;
          return e.key === target.key && e.hand === target.hand && e.tick % 1536 === target.tick % 1536;
        }),
      );
      const detail = pair.map((i, j) => {
        if (i === undefined) return "—";
        const a = t.escapes[i * 2]!,
          b = t.escapes[i * 2 + 1]!;
        return (
          (Math.min(a[0], b[0]) / t.rate - starts[rows[j]!]!).toFixed(3) +
          " s · " +
          Math.round(1000 * (t.events[i]!.off - t.events[i]!.on)) +
          " ms"
        );
      });
      text("attackInfo", note(target.key) + "  /  First slip and key hold   " + detail.join("   ↔   "));
      select(best, 0);
    };
  }
}
