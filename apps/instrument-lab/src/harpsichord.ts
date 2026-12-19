import "./harpsichord.css";
import { createStage, type Layout, type View } from "./harpsichordStage";

type Asset = { file: string; sha: string; take: string; decoded?: string };
type Stroke = { key: number; hand: number; on: number; off: number; bar: number; playBar: number };
type Take = Layout & {
  id: string;
  assets: Record<string, Asset>;
  rate: number;
  seconds: number;
  events: Stroke[];
  escapes: [number, number, number, number, number, number][];
};
type Probes = { field: Uint8Array; jack: Int16Array };
const el = <E extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as E;
const play = el<HTMLButtonElement>("play"),
  seek = el<HTMLInputElement>("seek"),
  micro = el<HTMLInputElement>("micro"),
  mic = el<HTMLSelectElement>("mic"),
  wood = el<HTMLSelectElement>("wood"),
  message = el("message"),
  detail = el<HTMLCanvasElement>("detail"),
  score = el<HTMLCanvasElement>("score"),
  rank = el<HTMLSelectElement>("rank");
const timecode = (t: number) => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const note = (k: number) =>
  ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"][k % 12] + String(Math.floor(k / 12) - 1);
const clamp = (x: number, max: number) => Math.min(max, Math.max(0, x));
async function bytes(path: string) {
  const embedded = document.getElementById("k208-" + path);
  if (embedded) {
    const text = atob(embedded.textContent!);
    const u = new Uint8Array(text.length);
    for (let i = 0; i < u.length; i++) u[i] = text.charCodeAt(i);
    return u.buffer;
  }
  const res = await fetch(new URL("./data/k208/" + path, document.baseURI));
  if (!res.ok) throw Error(path + " unavailable");
  return res.arrayBuffer();
}
async function read(t: Take, key: string) {
  const asset = t.assets[key]!;
  if (asset.take !== t.id || !asset.file.startsWith(t.id.slice(0, 12) + "-"))
    throw Error("Different performance");
  const data = await bytes(asset.file);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  const hash = Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
  // Vite serves .gz as Content-Encoding: gzip. Fetch has already decoded
  // those bytes. Offline and plain static servers supply the compressed file.
  if (asset.file.endsWith(".gz") && hash === asset.decoded) return data;
  if (hash !== asset.sha) throw Error("Mismatched " + key + " data");
  if (!asset.file.endsWith(".gz")) return data;
  return new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
async function loadProbes(t: Take): Promise<Probes> {
  const [a, b, c] = await Promise.all([read(t, "field0"), read(t, "field1"), read(t, "jack")]);
  const field = new Uint8Array(a.byteLength + b.byteLength);
  field.set(new Uint8Array(a));
  field.set(new Uint8Array(b), a.byteLength);
  if (
    field.length !==
      Math.floor(Math.round(t.seconds * t.rate) / 800) * (t.nodes.length + 2 * t.wires.length) ||
    c.byteLength !== t.escapes.length * 561 * 10
  )
    throw Error("Incomplete probes");
  return { field, jack: new Int16Array(c) };
}
function canvas2d(c: HTMLCanvasElement) {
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
let take: Take, probes: Probes, stage: Awaited<ReturnType<typeof createStage>> | undefined;
let takes: Take[] = [],
  view: View = "case",
  turn = 0,
  ready = false,
  position = 0,
  origin = 0;
let source: AudioBufferSourceNode | undefined, buffer: AudioBuffer | undefined, context: AudioContext;
let slow = 0,
  returning = false,
  inspectIndex = -1,
  manual = false,
  pinned = false;
let controls: HTMLButtonElement[] = [];
const now = () => (source ? clamp(context.currentTime - origin, take.seconds) : position);
function stop() {
  if (!source) return;
  position = now();
  source.onended = null;
  source.stop();
  source.disconnect();
  source = undefined;
  play.querySelector("path")!.setAttribute("d", "M6 3v18l15-9z");
  play.setAttribute("aria-label", "Play");
}
function start() {
  if (!ready || !buffer) return;
  slow = 0;
  manual = false;
  pinned = false;
  if (position >= take.seconds) position = 0;
  source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  origin = context.currentTime - position;
  source.onended = () => {
    stop();
    position = take.seconds;
  };
  source.start(0, position);
  play.querySelector("path")!.setAttribute("d", "M5 3h5v18H5zm9 0h5v18h-5z");
  play.setAttribute("aria-label", "Pause");
}
function move(t: number) {
  if (!ready) return;
  const playing = !!source;
  stop();
  slow = 0;
  manual = false;
  pinned = false;
  position = clamp(t, take.seconds);
  el("model").style.visibility = "hidden";
  if (playing) start();
}
function toggle() {
  if (!ready) return;
  if (source) stop();
  else {
    void context.resume();
    start();
  }
}
function pick(v: View) {
  view = v;
  slow = 0;
  manual = false;
  pinned = false;
  if (v === "jack" && ready) inspectIndex = eventAt(now());
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-view]:is(button)"))
    b.setAttribute("aria-pressed", String(b.dataset.view === view));
  el("inspect").hidden = view !== "jack";
  el("model").hidden = view === "jack";
  el("stagefoot").hidden = el("renderer").hidden = el("reading").hidden = view === "jack";
  el("legend").textContent =
    v === "field"
      ? "Board speed · RMS · 0 to 25 mm/s"
      : v === "keys"
        ? "String energy · 0 to 2 mJ per key"
        : "Drag to orbit · Scroll to zoom";
  if (view !== "jack") {
    el("model").style.visibility = "hidden";
    stage?.select(view);
  } else if (ready) {
    inspect(inspectIndex);
  }
}
function fail(e: unknown) {
  ready = false;
  play.disabled = true;
  message.textContent = "Playback stopped · " + String(e);
  console.error(e);
}
let changing = false,
  resumeAfterSwitch = false;
async function change() {
  const ticket = ++turn;
  if (!changing) resumeAfterSwitch = !!source;
  changing = true;
  stop();
  slow = 0;
  manual = false;
  ready = false;
  play.disabled = true;
  el("model").style.visibility = detail.style.visibility = "hidden";
  message.textContent = "Checking performance…";
  const target = takes[+wood.value]!;
  try {
    const [next, sound] = await Promise.all([
      target === take ? probes : loadProbes(target),
      read(target, mic.value).then((b) => context.decodeAudioData(b)),
    ]);
    if (ticket !== turn) return;
    if (
      sound.sampleRate !== target.rate ||
      sound.numberOfChannels !== 1 ||
      sound.length !== Math.round(target.seconds * target.rate)
    )
      throw Error("Unexpected microphone format");
    take = target;
    probes = next;
    buffer = sound;
    ready = true;
    play.disabled = false;
    message.textContent = "";
    seek.max = String(take.seconds);
    el("duration").textContent = timecode(take.seconds);
    document.body.dataset.take = take.id;
    document.body.dataset.mic = mic.value;
    el("run").textContent =
      "Solved 19 Dec 2026 UTC · " +
      take.wood +
      " · " +
      take.nodes.length +
      " cells · " +
      take.events.length +
      " keys played · " +
      take.escapes.length +
      " releases · " +
      take.card.rho.toFixed(1) +
      " kg/m³ · " +
      (take.card.el / 1e9).toFixed(2) +
      " GPa along grain · SHA-256 " +
      take.id;
    detail.style.visibility = "visible";
    if (resumeAfterSwitch) start();
  } catch (e) {
    if (ticket === turn) fail(e);
  } finally {
    if (ticket === turn) changing = false;
  }
}

function eventAt(t: number) {
  let lo = 0,
    hi = take.events.length;
  while (lo < hi) {
    const k = (lo + hi) >> 1;
    if (take.events[k]!.on <= t) lo = k + 1;
    else hi = k;
  }
  return Math.max(0, lo - 1);
}
function timeline(t: number, e: Stroke) {
  const { ctx: c, w, h } = canvas2d(score);
  const x = (s: number) => (s * w) / take.seconds;
  const bar = t < take.events[0]!.on ? 1 : e.playBar;
  for (const event of take.events) {
    c.fillStyle = event.hand ? "#54cab9" : "#f4cb82";
    c.globalAlpha = event.on > t ? 0.52 : 1;
    c.fillRect(x(event.on), h * (0.91 - (event.key - 36) / 55), Math.max(0.85, x(event.off - event.on)), 2.3);
  }
  c.globalAlpha = 1;
  for (const b of controls) {
    const at = +b.dataset.start!;
    b.setAttribute("aria-current", String(at <= bar && bar < +b.dataset.end!));
    if (at > 1) {
      c.fillStyle = "#eef3da32";
      c.fillRect(x(+b.dataset.time!), 2, 1, h - 4);
    }
  }
  c.fillStyle = "#fff7d7";
  c.fillRect(clamp(x(t) - 0.75, w - 1.5), 0, 1.5, h);
  c.beginPath();
  c.arc(x(t), 4, 3, 0, 2 * Math.PI);
  c.fill();
  el("time").textContent = timecode(t);
  seek.value = String(t);
  seek.setAttribute("aria-valuetext", timecode(t));
  el("bar").textContent = "Bar " + e.bar;
  el("part").textContent =
    (bar <= 28 ? "I" : "II") + (bar > 39 || (bar > 14 && bar <= 28) ? " · repeat" : " · first");
}

// Cross section in millimetres. Reconstruct the loaded leaf from the
// measured bending displacement and cantilever shape at the contact.
function inspect(index: number) {
  const id = index * take.card.ranks + Number(rank.value),
    event = take.events[index]!;
  const k = (event.key - take.card.first_key) * take.card.ranks + Number(rank.value),
    wire = take.wires[k]!;
  const [release, , , , work, energy] = take.escapes[id]!;
  const elapsed = (release - Math.round(event.on * take.rate)) / 48;
  const front = take.escapes[index * 2 + 1]![0],
    back = take.escapes[index * 2]![0];
  const spread = (front - back) / 48;
  el("spread").textContent =
    (spread >= 0 ? "Back" : "Front") + " first · " + Math.abs(spread).toFixed(2) + " ms apart";
  el("difference").textContent = "Bar " + event.bar + " · " + (event.hand ? "Lower" : "Upper") + " part";
  const max = returning ? 239 : 320;
  if (!manual) micro.value = String(returning ? 120 : Math.max(0, Math.ceil(elapsed * 8) - 1));
  if (slow) {
    micro.value = String(Math.floor((performance.now() - slow) / 5));
    if (+micro.value >= max) slow = 0;
  }
  const i = +micro.value,
    base = (id * 561 + (returning ? 321 : 0)) * 5;
  const read = (j: number, p = i) => probes.jack[base + p * 5 + j]!;
  const travel = read(0) / 2000,
    y = read(1) / 2000,
    x = read(2) / 2000,
    bend = read(3) / 2000,
    load = read(4) / 20000;
  const length = take.card.leaf_length_m * 1000,
    d = length - take.card.overlap_m * 1000;
  const { ctx: c, w, h } = canvas2d(detail);
  const compact = w < 560,
    scale = Math.min(w / 14, h / 15),
    cx = w * 0.29,
    cy = h * 0.46;
  const X = (u: number) => cx + scale * u,
    Y = (u: number) => cy - scale * u;
  const text = (s: string, a: number, b: number, col = "#b9d3d1", size = compact ? 10 : 13) => {
    c.fillStyle = col;
    c.font = size + "px Inter Variable, sans-serif";
    c.fillText(s, a, b);
  };
  const gold = "#f9ce89",
    mint = "#69d8bd";
  c.strokeStyle = "#9cd9cd17";
  c.lineWidth = 1;
  for (let u = -3; u < 10; u++) {
    c.beginPath();
    c.moveTo(X(u), h * 0.12);
    c.lineTo(X(u), h * 0.68);
    c.stroke();
  }
  const anchor = travel - wire.clearance * 1000;
  c.fillStyle = "#80492f";
  c.fillRect(X(-1.25), Y(anchor + 0.54), scale * 1.25, Math.max(0, h * 0.68 - Y(anchor + 0.54)));
  c.fillStyle = "#c3945d";
  c.fillRect(X(-0.3), Y(anchor + 0.54), scale * 0.3, Math.max(0, h * 0.68 - Y(anchor + 0.54)));
  c.strokeStyle = "#f4ca82";
  c.lineWidth = scale * take.card.leaf_thickness_m * 1000;
  c.beginPath();
  const a = d + x;
  // No return pivot trajectory was integrated, so show its root only.
  if (!returning) {
    const run = load > 0 ? length - (0.6 * bend * bend) / a : length;
    for (let j = 0; j <= 50; j++) {
      const u = (run * j) / 50,
        f = Math.min(1, u / a);
      c.lineTo(X(u), Y(anchor - (load > 0 ? (bend * f * f * (3 - f)) / 2 : 0)));
    }
    c.stroke();
  }
  c.lineWidth = 1;
  c.strokeStyle = "#88e7cb88";
  c.beginPath();
  for (let j = Math.max(0, i - 64); j <= i; j++) c.lineTo(X(d + read(2, j) / 2000), Y(read(1, j) / 2000));
  c.stroke();
  c.fillStyle = mint;
  c.beginPath();
  c.arc(X(a), Y(y), Math.max(2, scale * wire.diameter * 500), 0, 2 * Math.PI);
  c.fill();
  text(
    returning
      ? "Bypass · tip omitted"
      : load > 0
        ? "Loaded contact"
        : i / 8 >= elapsed
          ? "Free wire"
          : "Approach",
    8,
    18,
    gold,
  );
  text("Wire  " + (y * 1000).toFixed(0) + " μm", w * 0.65, 18, mint);
  text("Lift  " + travel.toFixed(2) + " mm", 8, h * 0.74);
  text("Force  " + load.toFixed(3) + " N", w * 0.36, h * 0.74, gold);
  text("Slip  " + elapsed.toFixed(2) + " ms", w * 0.71, h * 0.74, mint);
  c.fillStyle = "#071519bb";
  c.fillRect(0, h * 0.78, w, h * 0.16);
  if (!returning) {
    const other = (id ^ 1) * 561 * 5;
    c.beginPath();
    c.setLineDash([3, 4]);
    for (let j = 0; j <= max; j++)
      c.lineTo((w * j) / max, h * (0.93 - (0.15 * probes.jack[other + j * 5 + 4]!) / 20000));
    c.strokeStyle = mint;
    c.stroke();
    c.setLineDash([]);
  }
  c.beginPath();
  for (let j = 0; j <= max; j++) c.lineTo((w * j) / max, h * (0.93 - (0.15 * read(4, j)) / 20000));
  c.strokeStyle = gold;
  c.lineWidth = 2;
  c.stroke();
  c.fillStyle = "#fff";
  c.fillRect((w * i) / max, h * 0.78, 1.3, h * 0.16);
  text(
    "0–1 N   ·   Work " +
      (work * 1e6).toFixed(0) +
      " μJ   ·   Wire at slip " +
      (energy * 1e6).toFixed(0) +
      " μJ",
    4,
    h - 2,
  );
  el("pitch").textContent =
    note(event.key) + (compact ? "" : " · " + (wire.length * 1000).toFixed(0) + " mm");
  el("moment").textContent = (i / 8).toFixed(2) + " ms";
  el("microhint").textContent = manual
    ? "Stroke " + (index + 1) + " · 1/40 speed · Sound paused"
    : "Stroke " +
      (index + 1) +
      " · " +
      (returning ? "Return" : now() < event.on ? "First stroke preview" : "Last contact") +
      " · 1 mm grid";
  detail.dataset.event = String(id);
  detail.dataset.sample = String(i);
  detail.dataset.take = take.id;
}
let last = -1,
  prevWidth = 0,
  prevHeight = 0,
  lastTake = "";
function frame() {
  if (ready) {
    const t = now(),
      i = eventAt(t),
      index = Math.floor((t * take.rate) / 800) - 1;
    if (
      t !== last ||
      score.clientWidth !== prevWidth ||
      score.clientHeight !== prevHeight ||
      lastTake !== take.id
    ) {
      timeline(t, take.events[i]!);
      last = t;
      prevWidth = score.clientWidth;
      prevHeight = score.clientHeight;
      lastTake = take.id;
    }
    if (view === "jack") {
      if (!manual && !pinned) inspectIndex = i;
      inspect(Math.max(0, inspectIndex));
    } else if (stage) {
      stage.update(take, probes.field, index);
      const n = take.wires.length,
        offset = index * (2 * n + take.nodes.length);
      const e = take.events[i]!,
        s = (e.key - take.card.first_key) * take.card.ranks;
      const level = (j: number) => (index < 0 ? 0 : (probes.field[offset + j]! / 255) ** 2);
      let observed = "Two 8′ registers",
        value = "112 strings";
      if (view === "field") {
        let peak = 0;
        for (let j = 0; j < take.nodes.length; j++) peak = Math.max(peak, level(2 * n + j));
        observed = "Peak cell RMS";
        value = (peak === 1 ? "≥ " : "") + (peak * 25).toFixed(2) + " mm/s";
      } else if (t >= take.events[0]!.on) {
        observed = "Last key · " + note(e.key);
        value = Math.round((level(n + s) + level(n + s + 1)) * 1000) + " μJ";
      }
      if (el("observed").textContent !== observed) el("observed").textContent = observed;
      if (el("quantity").textContent !== value) el("quantity").textContent = value;
      const model = el("model");
      if (
        model.dataset.take === take.id &&
        model.dataset.view === view &&
        (model.style.visibility !== "hidden" ||
          Math.abs(Number(model.dataset.frame) - index) < (source ? 30 : 1))
      )
        model.style.visibility = "visible";
    }
  }
  requestAnimationFrame(frame);
}
async function init() {
  takes = JSON.parse(new TextDecoder().decode(await bytes("index.json")));
  const first = takes[0]!;
  context = new AudioContext({ sampleRate: first.rate });
  const rendering = createStage(el<HTMLCanvasElement>("model"), first, el("renderer"))
    .then((s) => {
      stage = s;
      stage.select(view);
    })
    .catch((e) => {
      el("renderer").textContent = "3D unavailable · Inside a pluck remains available";
      console.error(e);
    });
  const passages = [
    "Opening",
    "Rush",
    "Suspension",
    "Trill",
    "Repeat I",
    "Part II",
    "Leaps",
    "Repeat II",
    "Cadence",
  ];
  const bars = [1, 4, 6, 13, 15, 29, 31, 40, 49];
  for (const [j, bar] of bars.entries()) {
    const event = first.events.find((e) => e.playBar === bar);
    if (!event) continue;
    const b = document.createElement("button");
    b.dataset.start = String(bar);
    b.dataset.end = String(bars[j + 1] ?? 51);
    b.textContent = passages[j]!;
    b.dataset.time = String(bar === 1 ? 0 : event.on - 0.08);
    b.onclick = () => move(+b.dataset.time!);
    el("jumps").append(b);
    controls.push(b);
  }
  for (const b of document.querySelectorAll<HTMLButtonElement>("#views button"))
    b.onclick = () => pick(b.dataset.view as View);
  el("reset").onclick = () => pick(view);
  play.onclick = toggle;
  seek.oninput = () => move(+seek.value);
  mic.onchange = wood.onchange = () => {
    void change();
  };
  document.addEventListener("keydown", (e) => {
    if (
      e.target instanceof HTMLButtonElement ||
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLSelectElement ||
      el<HTMLDialogElement>("notes").open
    )
      return;
    if (e.code === "Space") {
      e.preventDefault();
      toggle();
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      move(now() + (e.key === "ArrowLeft" ? -5 : 5));
    }
  });
  const freeze = () => {
    stop();
    manual = true;
    slow = 0;
  };
  for (const [button, direction] of [
    ["previous", -1],
    ["next", 1],
  ] as const)
    el(button).onclick = () => {
      if (!ready) return;
      stop();
      slow = 0;
      manual = false;
      pinned = true;
      inspectIndex = clamp(inspectIndex + direction, take.events.length - 1);
      position = take.escapes[2 * inspectIndex + Number(rank.value)]![0] / take.rate;
    };
  micro.oninput = freeze;
  el("replay").onclick = () => {
    freeze();
    slow = performance.now();
  };
  rank.onchange = () => {
    manual = false;
    slow = 0;
  };
  el("return").onclick = () => {
    returning = !returning;
    manual = false;
    slow = 0;
    micro.max = String(returning ? 239 : 320);
    el("return").setAttribute("aria-pressed", String(returning));
  };
  frame();
  await change();
  await rendering;
}
el("about").onclick = () => el<HTMLDialogElement>("notes").showModal();
init().catch(fail);
