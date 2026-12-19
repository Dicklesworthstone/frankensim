import "./harpsichord.css";
import { createStage, type Layout, type View } from "./harpsichordStage";

import { diagram, type Layer, type CrossSection } from "./harpsichordStage";
import {
  comparison,
  canvas2d,
  note,
  mapCells,
  scopes,
  wave,
  cycle,
  modes,
  pickPattern,
  labels,
  spectrogram,
  frequencyAt,
  touches,
  unison,
  closest,
  type Readout,
} from "./harpsichordAtlas";
type Asset = {
  file: string;
  sha: string;
  take: string;
  decoded?: string;
  delta?: boolean;
  channels?: number;
  partials_uPa: number[][];
  outline: number[];
};
type Stroke = {
  key: number;
  hand: number;
  tick: number;
  on: number;
  off: number;
  bar: number;
  playBar: number;
  rise: number;
};
export type Take = Layout & {
  id: string;
  assets: Record<string, Asset>;
  rate: number;
  seconds: number;
  events: Stroke[];
  escapes: [number, number, number, number, number, number][];
  frequencies: number[];
  volumes: number;
  airMap: number[];
  work: number;
};
export type Probes = {
  modes: Float32Array;
  board: Uint8Array;
  force: Int16Array;
  pages: Set<string>;
  pending: Set<string>;
  cycle: Int16Array;
  field: Uint8Array;
  jack: Int16Array;
  wave: Int16Array;
  motion: Int8Array;
  port: Int16Array;
  air: Int16Array;
  breath: Float32Array;
};
const speed = () => Number((document.getElementById("speed") as HTMLSelectElement).value);
const el = <E extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as E;
const play = el<HTMLButtonElement>("play"),
  seek = el<HTMLInputElement>("seek"),
  micro = el<HTMLInputElement>("micro"),
  mic = el<HTMLSelectElement>("mic"),
  voicing = el<HTMLSelectElement>("voicing"),
  wood = el<HTMLSelectElement>("wood"),
  message = el("message"),
  detail = el<HTMLCanvasElement>("detail"),
  score = el<HTMLCanvasElement>("score"),
  rank = el<HTMLSelectElement>("rank");
const timecode = (t: number) => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
const phrase = el<HTMLCanvasElement>("phrase"),
  bars = el<HTMLSelectElement>("bar"),
  chart = el<HTMLCanvasElement>("chart");
const clamp = (x: number, max: number) => Math.min(max, Math.max(0, x));
// The optional travel edition is a single concert with one receiver.
// The full lab serves ordinary files only as each view requests them.
const concert = document.getElementById("concert") !== null;
async function bytes(path: string) {
  if (concert) {
    const payload = el("music-" + path);
    if (!payload) throw Error("Missing concert data " + path);
    const s = atob(payload.textContent!);
    const u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }
  const res = await fetch(new URL("./data/k208-cantabile/" + path, document.baseURI));
  if (!res.ok) throw Error(path + " unavailable");
  return res.arrayBuffer();
}
async function checksum(data: ArrayBuffer) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}
async function read(t: Take, key: string) {
  const asset = t.assets[key]!;
  if (asset.take !== t.id || !asset.file.startsWith(t.id.slice(0, 12) + "-"))
    throw Error("Different performance");
  const data = await bytes(asset.file);
  const hash = await checksum(data);
  // Vite serves .gz as Content-Encoding: gzip. Fetch has already decoded
  // those bytes. Offline and plain static servers supply the compressed file.
  if (asset.file.endsWith(".gz") && hash === asset.decoded) return data;
  if (hash !== asset.sha) throw Error("Mismatched " + key + " data");
  if (!asset.file.endsWith(".gz")) return data;
  const raw = await new Response(
    new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
  if (!asset.delta) return raw;

  // Undo packJacks. Verify the restored 8 kHz strip against the full studio.
  if (!key.startsWith("jack-") || raw.byteLength % (705 * 5 * 2)) throw Error("Invalid jack page");
  const planes = new Uint8Array(raw);
  const output = new Uint16Array(raw.byteLength / 2);
  let i = 0;
  for (let c = 0; c < 5; c++) {
    let x = 0;
    for (let k = c; k < output.length; k += 5) {
      x = (x + planes[i]! + (planes[i + output.length]! << 8)) & 65535;
      output[k] = x;
      i++;
    }
  }
  if ((await checksum(output.buffer)) !== asset.decoded) throw Error("Mismatched jack motion");
  return output.buffer;
}
async function loadProbes(t: Take): Promise<Probes> {
  const [keyboard, force, flow] = await Promise.all([read(t, "keys"), read(t, "force"), read(t, "breath")]);
  const rows = Math.floor(Math.round(t.seconds * t.rate) / 800);
  if (
    keyboard.byteLength !== rows * 2 * t.wires.length ||
    force.byteLength !== t.escapes.length * 321 * 2 ||
    flow.byteLength !== rows * 8 ||
    t.frequencies.length !== 24 ||
    t.airMap.length !== t.nodes.length ||
    t.escapes.length !== t.events.length * 2
  )
    throw Error("Incomplete performance");
  return {
    field: new Uint8Array(keyboard),
    force: new Int16Array(force),
    breath: new Float32Array(flow),
    board: new Uint8Array(0),
    motion: new Int8Array(0),
    modes: new Float32Array(0),
    cycle: new Int16Array(0),
    jack: new Int16Array(0),
    wave: new Int16Array(0),
    air: new Int16Array(0),
    port: new Int16Array(0),
    pages: new Set(),
    pending: new Set(),
  };
}

// A time page contains eight seconds of fields or 32 two-register plucks.
// Bind asynchronous loads to the requesting solve. The audio clock keeps
// running while a new view waits for its first measurements.
function measurements(frame: number, event: number) {
  const p = probes,
    t = take;
  let available = true;
  const frames = Math.floor(Math.round(t.seconds * t.rate) / 800);
  function need(
    key: "port" | "board" | "motion" | "air" | "wave" | "jack" | "cycle" | "modes",
    width: number,
    stroke = false,
  ) {
    const rows = key === "modes" ? t.nodes.length + frames : stroke ? t.escapes.length : frames;
    const at = stroke ? event * 2 : Math.max(0, frame);
    const block = key === "modes" ? rows : stroke ? 64 : 480;
    const reach = stroke ? 0 : 48;
    const first = Math.floor(Math.max(0, at - reach) / block);
    const lastPage = Math.floor(Math.min(rows - 1, at + reach) / block);
    const ahead = source ? (stroke ? 18 : 75) : 0;
    const end = Math.floor(Math.min(rows - 1, at + reach + ahead) / block);
    for (let i = first; i <= end; i++) {
      const id = key === "modes" ? key : key + "-" + i;
      if (p.pages.has(id)) continue;
      if (i <= lastPage) available = false;
      if (p.pending.has(id)) continue;
      p.pending.add(id);
      const start = i * block;
      void read(t, id)
        .then((data) => {
          if (p !== probes) return;
          const unit = p[key].BYTES_PER_ELEMENT;
          if (data.byteLength !== Math.min(rows - start, block) * width * unit)
            throw Error("Short page " + id);
          if (!p[key].length) {
            const storage = new ArrayBuffer(rows * width * unit);
            if (key === "board") p.board = new Uint8Array(storage);
            else if (key === "motion") p.motion = new Int8Array(storage);
            else if (key === "modes") p.modes = new Float32Array(storage);
            else p[key] = new Int16Array(storage);
          }
          new Uint8Array(p[key].buffer).set(new Uint8Array(data), start * width * unit);
          p.pages.add(id);
          p.pending.delete(id);
          last = -1;
        })
        .catch((err) => {
          if (p === probes) fail(err);
        });
    }
  }
  if (
    !concert &&
    (view === "bridge" ||
      view === "field" ||
      (view === "case" && showLabels && shot === "full" && frame >= 0))
  )
    need("port", 3 * t.wires.length);
  if (view === "air" || view === "field") {
    if (view === "air" || split) need("air", 2 * t.volumes);
    if (view === "field" || split) need(layer === "signed" ? "motion" : "board", t.nodes.length);
  }
  if (view === "jack") need("jack", 705 * 5, true);
  if (view === "wire") need("wave", 33 * 2 * 49, true);
  if (view === "cycle") need("cycle", 769 * 4, true);
  if (view === "modes") need("modes", 24);
  return available;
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
const watch = el<HTMLSelectElement>("watch"),
  mode = el<HTMLSelectElement>("mode");
let modeIndex = 14,
  macro = false,
  showReadings = true;
let partial = 1,
  rate = 1,
  loop = false,
  selected = -1,
  layer: Layer = "rms",
  shot: "full" | "rose" | "pluck" | "lid" = "full",
  band = 0,
  showLabels = true;
let starts = [0],
  loopBar = 0;
let split: CrossSection | undefined;
let codes = new Int16Array(),
  envelope = new Float32Array();
const now = () => {
  if (!source) return position;
  const raw = (context.currentTime - origin) * rate;
  const a = starts[loopBar]!,
    b = starts[loopBar + 1]!;
  return loop && raw >= b ? a + ((raw - a) % (b - a)) : clamp(raw, take.seconds);
};
const barAt = (s: number) => {
  const i = starts.findIndex((b) => b > s);
  return i < 0 ? starts.length - 2 : Math.max(0, i - 1);
};
let recording = false,
  waitingForSound = false;
function stop() {
  waitingForSound = false;
  if (!source) return;
  position = now();
  source.onended = null;
  source.stop();
  source.disconnect();
  source = undefined;
  play.querySelector("path")!.setAttribute("d", "M6 3v18l15-9z");
  play.setAttribute("aria-label", "Play");
  play.querySelector("span")!.textContent = "Play";
}
function start() {
  if (!ready || !buffer) return;
  if (!recording) {
    waitingForSound = true;
    if (!loading) void change(true);
    return;
  }
  slow = 0;
  manual = false;
  pinned = false;
  if (position >= take.seconds) position = 0;
  source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  rate = speed();
  source.playbackRate.value = rate;
  loopBar = barAt(position);
  source.loop = loop;
  if (loop) {
    source.loopStart = starts[loopBar]!;
    source.loopEnd = starts[loopBar + 1]!;
  }
  origin = context.currentTime - position / rate;
  source.onended = () => {
    stop();
    position = take.seconds;
  };
  source.start(0, position);
  play.querySelector("path")!.setAttribute("d", "M5 3h5v18H5zm9 0h5v18h-5z");
  play.setAttribute("aria-label", "Pause");
  play.querySelector("span")!.textContent = "Pause";
}
function move(t: number) {
  if (!ready) return;
  const playing = !!source;
  stop();
  slow = 0;
  manual = false;
  pinned = false;
  position = clamp(t, take.seconds);
  last = -1;
  el("model").style.visibility = "hidden";
  if (playing) start();
}
function toggle() {
  if (!ready) return;
  if (source || waitingForSound) stop();
  else {
    void context.resume();
    start();
  }
}
const descriptions: Record<View, [string, string]> = {
  case: [
    "Drag to orbit · Shift-drag to pan · Pinch to zoom",
    "One key raises two jacks. Each plucks a different string at the same pitch. Watch the pair light up, then follow the power they deliver to the bridge and the air moving through the rose. The painted case and stand are illustrative.",
  ],
  keys: [
    "Gold above middle C · Mint below · Brightness tracks energy",
    "The key starts moving before either jack releases its string. As a jack falls, a felt pad closes on the wire. A bright wire can keep ringing under a different note. Zoom in to follow the staggered rows.",
  ],
  jack: [
    "Stroke microscope · Samples every 0.125 ms",
    "The tip bends until the wire slides over its edge. Compare the solid force curve with the dashed one for its partner. Choose Return to follow the falling jack. The model bypasses the tip on the way down.",
  ],
  wire: [
    "After release · 49 positions · Vertical scale enlarged",
    "The bend travels to both ends and reflects. Each dot comes from the wire’s transverse modes and moving endpoints. Faint curves show earlier shapes. A half millisecond separates snapshots, so fast partials may look slower.",
  ],
  cycle: [
    "One sample · 20.83 µs · Select − or + for a single step",
    "Gold traces lift. Mint traces sideways motion as the bridge rolls. Multiply force by velocity in each direction and add. Gold power flows into the board. Blue flows back. The last row adds the work since release.",
  ],
  modes: [
    "Select a shape · Orange and blue bend in opposite directions",
    "The wood, ribs and bridge have their own bending patterns. The white line follows the bridge. The dot marks the last key. Mint shows how much kinetic energy the moving board carries in each shape. Swap the wood and watch the frequencies shift.",
  ],
  bridge: [
    "Gold into the board · Blue back into a wire · 16.7 ms mean",
    "Each disc sits at a bridge contact. The pair of strings pull in opposite lateral directions. Their combined power includes both vertical motion and rocking. Select a pair to hold both readings, or follow the largest delivery and return.",
  ],
  field: [
    "Select a point to hold its trace · RMS or signed velocity",
    "The spruce or cedar plate bends differently along and across the grain. RMS highlights regions that move most. Signed shows an instant, orange up and blue down. Try stepping one frame at a time.",
  ],
  air: [
    "Select a volume to hold its trace · Pa relative to rest",
    "The moving board changes the pressure in 134 connected volumes. The air pushes back on the wood and moves through the rose. Signed shows compression in orange and rarefaction in blue. The view projects the cavity onto the plate.",
  ],
  spectrum: [
    "Select a frequency to move the guide and its multiples",
    "The microphone hears many pitches together. Follow a bright ridge across a note change. The dots mark integer multiples of a guide frequency. A stiff wire’s upper partials can sit above those marks.",
  ],
  pair: [
    "Choose a harmonic · Back hand in gold · Front hand in mint",
    "The two clocks use the same pitch. Each shows how far the front string leads or trails the back. The bars measure actual pressure in the whole passage at eight harmonics. Gold bars are level, mint bars lowered. Try ×1 and ×2 on the first bass A.",
  ],
  touch: [
    "Select an attack · Upper plot by pitch · Lower strip in score order",
    "A shorter rise means a faster key. The quill still has to bend far enough to clear the string. Compare the two clouds of work at release, then pick attacks in the lower strip to see how much changes on a single key.",
  ],
};
function cutawayCaption() {
  el("openCase").setAttribute("aria-pressed", String(!!split));
  if (!split) return;
  el("explain").textContent =
    "Above, height plots board speed at 4 mm per mm/s. Below, pressure colours the air volumes. The ribs and bridge sit between them for orientation. Select a point on the " +
    (view === "air" ? "lower" : "upper") +
    " map to read both at that location.";
}
function refreshLayer() {
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-layer]"))
    b.setAttribute("aria-pressed", String(layer === b.dataset.layer));
  el("hot").setAttribute("aria-pressed", String(selected < 0));
  stage?.invalidate();
}
function aim(next: typeof shot) {
  shot = next;
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-shot]"))
    b.setAttribute("aria-pressed", String(shot === b.dataset.shot));
  stage?.aim(next);
}
function pick(v: View) {
  view = v;
  delete detail.dataset.event;
  delete detail.dataset.sample;
  slow = 0;
  manual = false;
  selected = -1;
  band = 0;
  el("space").hidden = v !== "jack";
  el("inspect").classList.toggle("macro", v === "jack" && macro);
  detail.hidden = v === "jack" && macro;
  const microView = v === "jack" || v === "wire" || v === "cycle",
    field = v === "field" || v === "air";
  if (microView && ready && !pinned) inspectIndex = eventAt(now());
  for (const b of document.querySelectorAll<HTMLButtonElement>("#views button"))
    b.setAttribute("aria-pressed", String(b.dataset.view === v));
  el("inspect").hidden = !microView;
  el("target").hidden = v !== "bridge";
  watch.value = "-1";
  el("modeTools").hidden = v !== "modes";
  el("tickAhead").hidden = el("tickBack").hidden = v !== "cycle";
  el("pairTools").hidden = v !== "pair";
  el("analysis").hidden = v !== "pair" && v !== "touch" && v !== "spectrum" && v !== "modes";
  el("return").hidden = v !== "jack";
  returning = false;
  el("return").setAttribute("aria-pressed", "false");
  micro.max = v === "cycle" ? "768" : v === "wire" ? "32" : "320";
  el("followBand").hidden = v !== "spectrum";
  for (const id of ["model", "pins", "stagefoot", "renderer", "reading", "annotate"])
    el(id).hidden = diagram(v);
  el("layers").hidden = el("scale").hidden = !field;
  el("lenses").hidden = v !== "case";
  const [guide, story] = descriptions[v];
  el("legend").textContent = guide;
  el("explain").textContent = story;
  if (v === "jack" && macro) {
    el("model").hidden = el("renderer").hidden = false;
    el("model").style.visibility = "hidden";
    stage?.select(v);
    el("legend").textContent = "Drag to orbit · Magnified section · Force arrow at the wire";
    el("explain").textContent =
      "Follow the cut end of the wire. The jack rises, the leaf curls and the wire moves clear of its edge. Step through the force drop. The grid behind the action has a 1 mm pitch. The cloth, pivot and holder are illustrative. On return only the root is shown.";
  }
  if (!field) split = undefined;
  cutawayCaption();
  if (!diagram(v)) {
    el("model").style.visibility = "hidden";
    stage?.select(view);
    stage?.open(!!split);
    aim("full");
    refreshLayer();
  }
  last = -1;
}
function fail(e: unknown) {
  loading = false;
  el("stage").removeAttribute("aria-busy");
  ready = false;
  play.disabled = true;
  stop();
  message.classList.remove("busy");
  message.textContent = "Playback stopped · " + String(e);
  console.error(e);
}
// At rest the first pressure window was checked silent by the exporter.
// Only fetch a lossless recording when playback or a pressure plot needs it.
let loading = false;
async function change(listen = false) {
  loading = true;
  const ticket = ++turn;
  const target = takes[+wood.value + 2 * +voicing.value]!;
  const receiver = mic.value;
  const audio = target.assets[receiver]!;
  const request =
    listen || !!source || waitingForSound || position > 0 || view === "spectrum" || view === "cycle";
  message.classList.toggle("busy", !!take);
  message.textContent = take
    ? listen
      ? "Opening recording…"
      : "Preparing comparison…"
    : "Opening the instrument…";
  try {
    const [next, sound] = await Promise.all([
      target === take ? probes : loadProbes(target),
      request
        ? read(target, receiver).then((b) => context.decodeAudioData(b))
        : context.createBuffer(audio.channels!, 577, target.rate),
    ]);
    if (ticket !== turn) return;
    if (
      sound.sampleRate !== target.rate ||
      sound.numberOfChannels !== audio.channels ||
      sound.length !== (request ? Math.round(target.seconds * target.rate) : 577)
    )
      throw Error("Unexpected microphone format");
    const levels = Float32Array.from(audio.outline, (x) => x / 255);
    const requested = waitingForSound;
    recording = request;
    loading = false;
    const resume = !!source;
    stop();
    if (take !== target) el("model").style.visibility = "hidden";
    take = target;
    mode.replaceChildren(
      ...take.frequencies.map((f, i) => new Option(i + 1 + "  ·  " + f.toFixed(1) + " Hz", String(i))),
    );
    probes = next;
    buffer = sound;
    envelope = levels;
    codes = new Int16Array(take.nodes.length);
    last = -1;
    stage?.invalidate();
    message.classList.remove("busy");
    ready = true;
    play.disabled = false;
    message.textContent = "";
    seek.max = String(take.seconds);
    el("duration").textContent = timecode(take.seconds);
    document.body.dataset.take = take.id;
    document.body.dataset.mic = receiver;
    document.body.dataset.voicing = voicing.value;
    el("pairSwap").textContent = take.card.stagger_m ? "Level quills" : "Lower front";
    el("run").textContent =
      "Solved 19 Dec 2026 UTC · " +
      take.wood +
      (take.card.stagger_m ? " · Lowered front" : " · Level quills") +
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
    if (resume || requested) start();
  } catch (e) {
    if (ticket === turn) fail(e);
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
  const bar = barAt(t) + 1;
  if (showReadings || !el("phrasing").dataset.bar)
    comparison(take, starts, bar - 1, t, (i, at) => {
      if (i >= 0) focus(i);
      else {
        stop();
        move(at);
        void context.resume();
        start();
      }
    });
  for (let i = 0; i < w; i++) {
    const l = Math.floor((i * envelope.length) / w),
      r = Math.max(l + 1, Math.floor(((i + 1) * envelope.length) / w));
    let a = 0;
    for (let j = l; j < r; j++) a = Math.max(a, envelope[j] ?? 0);
    const wide = Math.max(1, Math.min(h, 2.9 * h * a));
    c.fillStyle = i <= x(t) ? "#ffca7e" : "#86a2a7";
    c.fillRect(i, (h - wide) / 2, 1, wide);
  }
  const { ctx: pen, w: pw, h: ph } = canvas2d(phrase);
  const span = phraseSpan(),
    X = (s: number) => pw * (0.34 + (s - t) / span);
  const chord: number[] = [];
  for (const at of starts)
    if (X(at) >= 0 && X(at) < pw) {
      pen.fillStyle = "#ffffff21";
      pen.fillRect(X(at), 0, 1, ph);
    }
  for (const a of take.events) {
    if (a.on > t + span) break;
    if (a.off < t - span) continue;
    const live = a.on <= t && a.off > t;
    if (live) chord.push(a.key);
    pen.globalAlpha = live ? 1 : a.on > t ? 0.55 : 0.3;
    pen.fillStyle = a.hand ? "#62ddc6" : "#ffca83";
    pen.beginPath();
    pen.roundRect(X(a.on), phraseY(a, ph) - 1.8, Math.max(2, X(a.off) - X(a.on) - 1), live ? 4 : 3, 1.5);
    pen.fill();
  }
  pen.globalAlpha = 1;
  pen.fillStyle = "#ffeedb";
  pen.fillRect(X(t), 0, 1, ph);
  el("chord").textContent = chord.length
    ? chord
        .sort((a, b) => a - b)
        .slice(-3)
        .map(note)
        .join(" ")
    : "·";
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
  bars.value = String(bar - 1);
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
  const string = view === "wire",
    sampled = view === "cycle",
    max = sampled ? 768 : string ? 32 : returning ? 383 : 320;
  if (!manual)
    micro.value = String(
      sampled
        ? clamp(Math.floor(now() * take.rate - release), 768)
        : string
          ? clamp(Math.floor((now() * take.rate - release) / 24), 32)
          : returning
            ? 240
            : Math.max(0, Math.ceil(elapsed * 8) - 1),
    );
  if (slow) {
    micro.value = String(Math.floor((performance.now() - slow) / (sampled ? 400 / 48 : string ? 50 : 5)));
    if (+micro.value >= max) slow = 0;
  }
  const i = +micro.value,
    base = (id * 705 + (returning ? 321 : 0)) * 5;
  el("pitch").textContent =
    note(event.key) + (detail.clientWidth < 560 ? "" : " · " + (wire.length * 1000).toFixed(0) + " mm");
  el("moment").textContent = (sampled ? i / 48 : string ? i * 0.5 : i / 8).toFixed(sampled ? 3 : 2) + " ms";
  el("microhint").textContent =
    "Stroke " +
    (index + 1) +
    " · " +
    (manual
      ? (sampled ? "1/400" : string ? "1/100" : "1/40") + " speed · Sound paused"
      : sampled
        ? "After slip · 48 kHz"
        : string
          ? "From release"
          : returning
            ? "Return"
            : now() < event.on
              ? "First stroke preview"
              : "At slip · 1 mm grid");
  detail.dataset.event = String(id);
  detail.dataset.sample = String(i);
  detail.dataset.take = take.id;
  if (string || sampled) return;
  const read = (j: number, p = i) => probes.jack[base + p * 5 + j]!;
  const travel = read(0) / 2000,
    y = read(1) / 2000,
    x = read(2) / 2000,
    bend = read(3) / 2000,
    load = read(4) / 20000;
  const length = take.card.leaf_length_m * 1000,
    d = length - wire.overlap * 1000;
  if (macro && stage) {
    const f = Math.floor((now() * take.rate + 1e-6) / 800) - 1;
    stage.update(take, probes.field, f, codes, undefined, {
      travel,
      lift: y,
      side: x,
      bend,
      load,
      wire,
      returning,
      sample: i,
      id,
    });
    const model = el("model");
    if (
      model.dataset.view === "jack" &&
      model.dataset.take === take.id &&
      model.dataset.action?.startsWith(id + "/" + returning + "/")
    ) {
      model.style.visibility = "visible";
    }
    el("microhint").textContent =
      (returning ? "Return" : load > 0 ? "Contact" : i / 8 >= elapsed ? "Released" : "Approach") +
      " · " +
      load.toFixed(3) +
      " N · " +
      Math.round(y * 1000) +
      " µm lift";
    return;
  }
  const { ctx: c, w, h } = canvas2d(detail);
  const compact = w < 560,
    scale = Math.min(w / 14, h / 14.7),
    cx = w * (compact ? 0.17 : 0.235),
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
  const timber = c.createLinearGradient(X(-1.25), 0, X(0), 0);
  timber.addColorStop(0, "#49251b");
  timber.addColorStop(0.13, "#c1804b");
  timber.addColorStop(0.44, "#864328");
  timber.addColorStop(0.58, "#ac6236");
  timber.addColorStop(0.95, "#dfaf7c");
  c.fillStyle = timber;
  c.fillRect(X(-1.25), Y(anchor + 0.54), scale * 1.25, Math.max(0, h * 0.68 - Y(anchor + 0.54)));
  c.fillStyle = "#3b2115";
  c.fillRect(X(-0.4), Y(anchor + 0.54), scale * 0.062, Math.max(0, h * 0.68 - Y(anchor + 0.54)));
  const metal = c.createLinearGradient(X(0), Y(anchor), X(d + x), Y(anchor));
  metal.addColorStop(0, "#a75b31");
  metal.addColorStop(0.35, "#ecb560");
  metal.addColorStop(1, "#ffe5a3");
  c.strokeStyle = metal;

  c.lineWidth = scale * wire.thickness * 1000;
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
  const radius = Math.max(2, scale * wire.diameter * 500);
  const fil = c.createRadialGradient(
    X(a) - radius * 0.3,
    Y(y) - radius * 0.3,
    radius * 0.02,
    X(a),
    Y(y),
    radius,
  );
  fil.addColorStop(0, "#f0ffeb");
  fil.addColorStop(0.65, mint);
  fil.addColorStop(1, "#1d6766");
  c.fillStyle = fil;
  c.beginPath();
  c.arc(X(a), Y(y), radius, 0, 2 * Math.PI);
  c.fill();
  if (load > 0 && !returning) {
    const tip = Y(y) - radius - load * scale * 3.6;
    c.strokeStyle = mint;
    c.lineWidth = 1.6;
    c.beginPath();
    c.moveTo(X(a), Y(y) - radius);
    c.lineTo(X(a), tip);
    c.stroke();
    c.fillStyle = mint;
    c.beginPath();
    c.moveTo(X(a), tip - 5);
    c.lineTo(X(a) - 4, tip + 2);
    c.lineTo(X(a) + 4, tip + 2);
    c.fill();
  }
  if (!compact) {
    // Phase portrait of the selected wire at contact. Draw the entire
    // measured excursion faintly and highlight the path already travelled.
    const centre = w * 0.795,
      mid = h * 0.455,
      gain = Math.min(w * 0.124, h * 0.225);
    const px = (j: number) => centre + (gain * read(2, j)) / 2000,
      py = (j: number) => mid - (gain * read(1, j)) / 2000;
    c.fillStyle = "#081b2190";
    c.fillRect(centre - gain, h * 0.156, gain * 2, h * 0.53);
    for (let j = -2; j <= 2; j++) {
      c.strokeStyle = j ? "#b6d2cc1f" : "#b6d2cc61";
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(centre + gain * j * 0.4, h * 0.16);
      c.lineTo(centre + gain * j * 0.4, h * 0.68);
      c.moveTo(centre - gain, mid + gain * j * 0.4);
      c.lineTo(centre + gain, mid + gain * j * 0.4);
      c.stroke();
    }
    for (const after of [true, false]) {
      c.strokeStyle = after ? "#63dabc52" : mint;
      c.lineWidth = after ? 1 : 1.55;
      c.beginPath();
      for (let j = 0; j <= (after ? max : i); j++) c.lineTo(px(j), py(j));
      c.stroke();
    }
    c.beginPath();
    c.arc(px(i), py(i), 3.5, 0, Math.PI * 2);
    c.fillStyle = gold;
    c.fill();
    text("↕ Lift", centre - gain + 6, h * 0.21, "#f3debc", 10);
    text("Side →", centre + gain - 49, h * 0.65, "#f3debc", 10);
    text("0.4 mm", centre - gain + 6, h * 0.65, "#aec6c6", 10);
  }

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
  text("Wire  " + (y * 1000).toFixed(0) + " μm", compact ? w * 0.63 : w * 0.7, 18, mint);
  if (!compact) {
    text("Quill · " + (wire.thickness * 1e3).toFixed(2) + " mm", w * 0.25, 18, gold, 11);
    text("Bend  " + (load > 0 ? bend : 0).toFixed(2) + " mm", w * 0.25, h * 0.64, gold, 11);
  }
  text("Lift  " + travel.toFixed(2) + " mm", 8, h * 0.74);
  text("Force  " + load.toFixed(3) + " N", w * 0.36, h * 0.74, gold);
  text("Slip  " + elapsed.toFixed(2) + " ms", w * 0.71, h * 0.74, mint);
  c.fillStyle = "#071519bb";
  c.fillRect(0, h * 0.78, w, h * 0.16);
  if (!returning) {
    const other = (id ^ 1) * 705 * 5;
    c.beginPath();
    c.setLineDash([3, 4]);
    for (let j = 0; j <= max; j++)
      c.lineTo((w * j) / max, h * (0.93 - (0.15 * probes.jack[other + j * 5 + 4]!) / 20000));
    c.strokeStyle = mint;
    c.stroke();
    c.setLineDash([]);
  }
  c.beginPath();
  for (let j = 0; j <= max; j++)
    c.lineTo((w * j) / max, h * (0.93 - 0.15 * (returning ? read(0, j) / 14000 : read(4, j) / 20000)));
  c.strokeStyle = gold;
  c.lineWidth = 2;
  c.stroke();
  c.fillStyle = "#fff";
  c.fillRect((w * i) / max, h * 0.78, 1.3, h * 0.16);
  text(
    (returning ? "Lift 0–7 mm   ·   Work " : "0–1 N   ·   Work ") +
      (work * 1e6).toFixed(0) +
      " μJ   ·   Wire at slip " +
      (energy * 1e6).toFixed(0) +
      " μJ",
    4,
    h - 2,
  );
}
const phraseSpan = () => Math.max(2.7, phrase.clientWidth / 108);
const phraseY = (a: Stroke, h: number) => h * (0.92 - ((a.key - 36) * 0.85) / 55);
let last = -1,
  prevWidth = 0,
  prevHeight = 0,
  overlayKey = "";
function frame() {
  if (ready && buffer) {
    const useSound = position > 0 || view === "spectrum" || view === "cycle";
    if (!recording && useSound) {
      if (!loading) void change(true);
      requestAnimationFrame(frame);
      return;
    }
    const s = now(),
      i = eventAt(s),
      f = Math.floor((s * take.rate + 1e-6) / 800) - 1;
    const dirty = s !== last || score.clientWidth !== prevWidth || score.clientHeight !== prevHeight;
    const model = el("model");
    // A paused picture can still be settling on the GPU. Let refinement
    // drain without continuously repainting every 2D trace at display rate.
    const key = [
      view,
      stage?.revision,
      model.dataset.frame,
      model.dataset.take,
      model.dataset.view,
      model.dataset.action,
      macro,
      selected,
      layer,
      showLabels,
      band,
      partial,
      modeIndex,
      micro.value,
      returning,
      manual,
      rank.value,
      inspectIndex,
    ].join("|");
    if (
      !el("stage").hasAttribute("aria-busy") &&
      !dirty &&
      !slow &&
      !(view === "jack" && macro) &&
      overlayKey === key
    ) {
      if (!diagram(view)) stage?.update(take, probes.field, f, codes, split);
      requestAnimationFrame(frame);
      return;
    }
    overlayKey = key;
    if (dirty) {
      timeline(s, take.events[i]!);
      last = s;
      prevWidth = score.clientWidth;
      prevHeight = score.clientHeight;
    }
    if (!manual && !pinned) inspectIndex = i;
    const index = Math.max(0, inspectIndex);
    const microView = view === "jack" || view === "wire" || view === "cycle";
    if (!measurements(f, index)) {
      el("stage").setAttribute("aria-busy", "true");
      requestAnimationFrame(frame);
      return;
    }
    el("stage").removeAttribute("aria-busy");
    if (microView) inspect(index);
    const d: Readout = {
      take,
      p: probes,
      audio: buffer,
      frame: f,
      index: pinned || microView ? index : i,
      s,
      view,
      layer,
      node: selected,
      rank: +rank.value,
      micro: +micro.value,
      returning,
    };
    if (view === "wire") wave(detail, d);
    if (view === "cycle") cycle(detail, d);
    if (view === "modes") {
      modes(chart, d, modeIndex);
      mode.value = String(d.node);
    }
    if (view === "touch") touches(chart, d);
    if (view === "pair") {
      const sibling = takes[takes.indexOf(take) ^ 2]!;
      unison(chart, d, sibling, partial, document.body.dataset.mic!);
    }
    if (view === "spectrum" && (dirty || band !== Number(chart.dataset.band))) {
      spectrogram(chart, d, band);
      chart.dataset.band = String(band);
    }
    if (!diagram(view) && stage) {
      if (view === "field" || view === "air") mapCells(d, codes, split);
      else {
        const n = take.wires.length,
          o = f * 2 * n,
          key = view === "bridge" && selected >= 0 ? selected : take.events[i]!.key;
        const j = (key - take.card.first_key) * 2;
        const energy = (k: number) => 1000 * ((probes.field[o + n + k] ?? 0) / 255) ** 2;
        const started = s >= take.events[0]!.on;
        el("observed").textContent = started
          ? (view === "bridge" && selected >= 0 ? "Held · " : "Last pair · ") + note(key)
          : "Two 8′ registers";
        el("quantity").textContent = started ? Math.round(energy(j) + energy(j + 1)) + " µJ" : "112 strings";
      }
      stage.update(take, probes.field, f, codes, split);
      if (
        model.dataset.take === take.id &&
        model.dataset.view === view &&
        (model.style.visibility !== "hidden" || Math.abs(Number(model.dataset.frame) - f) < (source ? 30 : 1))
      ) {
        model.style.visibility = "visible";
      }
      // Pin labels to the last picture actually presented. A busy
      // renderer can skip display samples without shifting the audio.
      const shown = Number(model.dataset.frame);
      if (Number.isFinite(shown) && shown !== f) {
        const time = (shown + 1) / 60;
        const old = { ...d, s: time, index: eventAt(time), frame: shown, node: selected };
        if (view === "field" || view === "air") mapCells(old, codes, split);
        labels(old, stage.project, showLabels && model.style.visibility !== "hidden", shot, split);
        if (view === "field" || view === "air") mapCells(d, codes, split);
      } else labels(d, stage.project, showLabels && model.style.visibility !== "hidden", shot, split);
    }
    scopes(d);
  }
  requestAnimationFrame(frame);
}
function focus(i: number) {
  if (!ready || i < 0) return;
  stop();
  move(take.escapes[2 * i + Number(rank.value)]![0] / take.rate);
  inspectIndex = i;
  pinned = true;
}
function connect(t: Take) {
  new IntersectionObserver(
    (entries) => {
      showReadings = !!entries[0]?.isIntersecting;
      if (showReadings) last = -1;
    },
    { rootMargin: "180px" },
  ).observe(el("phrasing"));
  const heard = new Set<number>();
  starts = [];
  for (const e of t.events) {
    if (heard.has(e.playBar)) continue;
    const k = heard.size;
    starts.push(k === 0 ? 0 : Math.max(0, e.on - 0.035));
    heard.add(e.playBar);
    const option = new Option(
      "Bar " + e.bar + (e.playBar > 39 || (e.playBar > 14 && e.playBar <= 28) ? " · ii" : ""),
      String(k),
    );
    bars.add(option);
  }
  starts.push(t.seconds);
  for (let i = 0; i < t.wires.length; i += 2) {
    const k = t.wires[i]!.key;
    watch.add(new Option(note(k), String(k)));
  }
  watch.onchange = () => {
    selected = +watch.value;
  };
  const track = (n: number) => {
    modeIndex = n;
    el("topMode").setAttribute("aria-pressed", String(n < 0));
  };
  mode.onchange = () => track(+mode.value);
  el("topMode").onclick = () => track(modeIndex < 0 ? +mode.value : -1);
  const adjustable = takes.length === 4;
  if (concert) {
    for (const v of ["bridge", "cycle", "wire", "field", "air"]) {
      const tab = document.querySelector<HTMLButtonElement>('button[data-view="' + v + '"]');
      if (tab) tab.hidden = true;
    }
    el("choices").hidden = true;
    const study = (from: string, to: string, copy: string) => {
      const b = document.querySelector<HTMLButtonElement>('[data-lesson="' + from + '"]')!;
      b.dataset.lesson = to;
      b.innerHTML = copy;
    };
    study(
      "wire",
      "jack",
      "<small>01 &nbsp; THE OCTAVE</small><strong>Listen for two plucks ↗</strong>Inspect each jack. Select 3D, then Slow replay. The two quills leave their strings at slightly different times.",
    );
    study(
      "bridge",
      "modes",
      "<small>02 &nbsp; THE SUSPENSION</small><strong>Where does the wood move? ↗</strong>Press play and follow the strongest pattern through the suspension. The plate carries several shapes at once.",
    );
    el("experiment").hidden = true;
    for (const d of document.querySelectorAll<HTMLElement>("#lessons details:nth-of-type(-n+2)"))
      d.hidden = true;
    descriptions.case[1] =
      "One key raises two jacks. Compare both force peaks and the energy left ringing in each wire. Visit Pluck to watch them slip in slow motion.";
    descriptions.modes[1] =
      "The white line follows the bridge. The dot marks the last key. Mint traces the energy in one of 24 dry board patterns.";
    el("run").before(
      Object.assign(document.createElement("p"), {
        textContent:
          "Concert edition · Sitka spruce with level quills. This copy carries the stereo chamber recording as a 160 kb/s MP3. The full studio has lossless playback, three listening positions, both woods, two quill settings and six more views.",
      }),
    );
  }
  for (const id of ["offset", "experiment"]) el(id).hidden = !adjustable;
  document.querySelector<HTMLButtonElement>("button[data-view=pair]")!.hidden = !adjustable;
  el("comparison").textContent = takes
    .slice(0, 2)
    .map(
      (a) =>
        a.wood +
        "  ·  " +
        a.card.rho.toFixed(1) +
        " kg/m³  ·  " +
        (a.card.el / 1e9).toFixed(2) +
        " GPa along grain  ·  " +
        (a.work * 1000).toFixed(2) +
        " mJ net bridge work with level quills",
    )
    .join("   /   ");
  const currentKey = () => (pinned ? inspectIndex : eventAt(now()));
  el("pairPrev").onclick = () => {
    if (ready) focus(Math.max(0, currentKey() - 1));
  };
  el("pairNext").onclick = () => {
    if (ready) focus(Math.min(take.events.length - 1, currentKey() + 1));
  };
  el("pairPlay").onclick = () => {
    if (!ready) return;
    const e = take.events[currentKey()]!;
    stop();
    move(Math.max(0, e.on - 0.035));
    void context.resume();
    start();
  };
  el("pairSwap").onclick = () => {
    if (!ready) return;
    voicing.value = voicing.value === "1" ? "0" : "1";
    void change();
  };
  bars.onchange = () => move(starts[+bars.value]!);
  el("earlier").onclick = () => move(starts[Math.max(0, barAt(now()) - 1)]!);
  el("later").onclick = () => move(starts[Math.min(starts.length - 2, barAt(now()) + 1)]!);
  el("speed").onchange = () => {
    if (source) {
      stop();
      start();
    }
  };
  el("loop").onclick = () => {
    loop = !loop;
    el("loop").setAttribute("aria-pressed", String(loop));
    if (source) {
      stop();
      start();
    }
  };
  for (const [id, k] of [
    ["back", -1],
    ["forward", 1],
  ] as const)
    el(id).onclick = () => {
      if (!ready) return;
      stop();
      move((Math.floor(position * 60 + 1e-6) + k) / 60);
    };
  phrase.onclick = (e) => {
    if (!ready) return;
    const sec = now() + (e.offsetX / phrase.clientWidth - 0.34) * phraseSpan();
    let best = -1,
      dist = Infinity;
    for (const [i, event] of take.events.entries()) {
      const dx = (Math.max(0, event.on - sec, sec - event.off) * phrase.clientWidth) / phraseSpan();
      const dy = phraseY(event, phrase.clientHeight) - e.offsetY;
      if (dx * dx + dy * dy < dist) {
        best = i;
        dist = dx * dx + dy * dy;
      }
    }
    focus(best);
  };
  for (const id of ["closer", "away"]) el(id).onclick = () => stage?.zoom(id === "closer" ? 0.81 : 1 / 0.81);
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-shot]"))
    b.onclick = () => aim(b.dataset.shot as typeof shot);
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-layer]"))
    b.onclick = () => {
      layer = b.dataset.layer as Layer;
      refreshLayer();
    };
  el("openCase").onclick = () => {
    const n = t.nodes.length;
    split = split
      ? undefined
      : { air: new Int16Array(n), board: new Int16Array(n), height: new Float32Array(n) };
    el("explain").textContent = descriptions[view][1];
    cutawayCaption();
    stage?.open(!!split);
  };
  el("hot").onclick = () => {
    selected = -1;
    refreshLayer();
  };
  el("annotate").onclick = () => {
    showLabels = !showLabels;
    el("annotate").setAttribute("aria-pressed", String(showLabels));
  };
  const panel = el("stage");
  let down = [0, 0];
  panel.addEventListener("pointerdown", (e) => {
    down = [e.clientX, e.clientY];
  });
  panel.addEventListener("pointerup", (e) => {
    if (
      !ready ||
      !stage ||
      e.target !== el("model") ||
      Math.hypot(down[0]! - e.clientX, down[1]! - e.clientY) > 4
    )
      return;
    if (view === "bridge") {
      let best = -1,
        dist = 22 ** 2;
      for (const w of t.wires) {
        const p = stage.project(w.x, t.card.bridge_height_m, -w.length);
        const r = (p.x - e.offsetX) ** 2 + (p.y - e.offsetY) ** 2;
        if (r < dist) {
          best = w.key;
          dist = r;
        }
      }
      selected = best;
      watch.value = String(best);
    } else if (view === "field" || view === "air") {
      selected = stage.probe(e.offsetX, e.offsetY);
      refreshLayer();
    }
  });
  chart.onpointerdown = (e) => {
    if (!ready) return;
    if (view === "pair") {
      if (e.offsetY > chart.clientHeight * 0.55)
        partial = clamp(Math.floor(((e.offsetX - 30) * 8) / (chart.clientWidth - 36)), 7) + 1;
      else {
        voicing.value = e.offsetX > chart.clientWidth / 2 ? "1" : "0";
        void change();
      }
    } else if (view === "modes") {
      const id = pickPattern(e.offsetX, e.offsetY, chart.clientWidth, chart.clientHeight);
      if (id >= 0) track(id);
    } else if (view === "touch") focus(closest(e.offsetX, e.offsetY));
    else {
      chart.setPointerCapture(e.pointerId);
      band = frequencyAt(e.offsetY, chart.clientHeight);
    }
  };
  chart.onpointermove = (e) => {
    if (chart.hasPointerCapture(e.pointerId)) band = frequencyAt(e.offsetY, chart.clientHeight);
  };
  el("followBand").onclick = () => {
    band = 0;
  };
  for (const b of document.querySelectorAll<HTMLButtonElement>("[data-lesson]"))
    b.onclick = () => {
      if (!ready) return;
      const v = b.dataset.lesson as View;
      const i = t.events.findIndex(
        (a) => a.playBar === (v === "wire" || v === "jack" || v === "pair" ? 1 : v === "touch" ? 13 : 6),
      );
      if (i < 0) return;
      stop();
      pick(v);
      if (v === "wire" || v === "jack") {
        rank.value = "0";
        focus(i);
        manual = true;
        micro.value = "0";
        slow = performance.now();
      } else if (v === "touch" || v === "pair") {
        partial = 1;
        rank.value = "0";
        focus(i);
      } else move(t.events[i]!.on + 0.16);
      el("desk").scrollIntoView({ block: "start" });
    };
  new ResizeObserver(() => {
    last = -1;
  }).observe(el("stage"));
  pick("case");
}
async function init() {
  const index = await bytes("index.json.gz");
  const decoded =
    new Uint8Array(index)[0] === 31
      ? await new Response(
          new Blob([index]).stream().pipeThrough(new DecompressionStream("gzip")),
        ).arrayBuffer()
      : index;
  takes = JSON.parse(new TextDecoder().decode(decoded));
  const first = takes[0]!;
  context = new AudioContext({ sampleRate: first.rate });
  connect(first);
  const rendering = createStage(el<HTMLCanvasElement>("model"), first, el("renderer"))
    .then((s) => {
      stage = s;
      el<HTMLButtonElement>("space").disabled = false;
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
    b.dataset.time = String(starts[bar - 1]!);
    b.onclick = () => move(+b.dataset.time!);
    el("jumps").append(b);
    controls.push(b);
  }
  for (const b of document.querySelectorAll<HTMLButtonElement>("#views button"))
    b.onclick = () => pick(b.dataset.view as View);
  el("reset").onclick = () => pick(view);
  play.onclick = toggle;
  seek.oninput = () => move(+seek.value);
  voicing.onchange =
    mic.onchange =
    wood.onchange =
      () => {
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
  for (const [item, step] of [
    ["tickAhead", 1],
    ["tickBack", -1],
  ] as const)
    el(item).onclick = () => {
      freeze();
      micro.value = String(+micro.value + step);
    };
  el("space").onclick = () => {
    macro = !macro;
    el("space").textContent = macro ? "2D" : "3D";
    el("space").setAttribute("aria-pressed", String(macro));
    const sample = micro.value;
    const keep = [manual, returning, slow, inspectIndex] as const;
    pick("jack");
    [manual, returning, slow, inspectIndex] = keep;
    el("return").setAttribute("aria-pressed", String(returning));
    micro.max = String(returning ? 383 : 320);
    micro.value = sample;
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
    micro.max = String(returning ? 383 : 320);
    el("return").setAttribute("aria-pressed", String(returning));
  };
  frame();
  await change();
  await rendering;
}
el("method").onclick = el("about").onclick = () => el<HTMLDialogElement>("notes").showModal();
init().catch(fail);
