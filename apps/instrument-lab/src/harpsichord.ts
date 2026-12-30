import "./harpsichord.css";
import { manual as liveManual } from "./harpsichordLive";
import { offlineBank } from "./harpsichordOffline";
import { arrived, arrivingFlac, held, here, soon, voice, whole, type Voice } from "./arrivingSound";
import { playAsMusic } from "./live/liveAudio";
import { contactAt, scoreHands, liveHands, supportAt, type HandMode } from "./harpsichordHands";
import type { createStage, Layout, View, Layer, CrossSection } from "./harpsichordStage";
import {
  diagram,
  comparison,
  canvas2d,
  drawJoin,
  note,
  mapCells,
  scopes,
  wave,
  cycle,
  release,
  radiation,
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
  finger?: number;
  land?: number[];
  palm?: number[];
  arrival?: number;
  depart?: number;
  lift?: number;
  gesture?: string;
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
  arm?: [number, number, number];
  // First load, lift, both dampers clear, both dampers down (sample indices).
  articulation?: [number, number, number, number, number, number][];
  gripRows?: number;
  attackRows: number;
  returnRows: number;
  edgeRows: number;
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
  pivot?: Uint8Array;
  backing?: Int16Array;
  finger: Int16Array;
  modes: Float32Array;
  board: Uint8Array;
  force: Int16Array;
  pages: Map<string, string>;
  wanted: Map<string, string>;
  pending: Set<string>;
  /** How often a broken line has cost each page that is still missing. */
  misses: Map<string, number>;
  cycle: Int16Array;
  rays: Int16Array;
  edge: Int16Array;
  flight: Int16Array;
  field: Uint8Array;
  jack: Int16Array;
  flyback: Int16Array;
  wave: Int16Array;
  motion: Int8Array;
  port: Int16Array;
  bridgePower?: { first: number; sums: Float64Array };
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
  handView = el<HTMLSelectElement>("handView"),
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
// The travel edition carries both materials at one receiver.
// The full lab serves ordinary files only as each view requests them.
const concert = document.getElementById("concert") !== null;
const renders = !concert && import.meta.env.VITE_K208_KERNEL === "1" ? offlineBank(() => {
  stop();
  previewUntil = 0;
}) : undefined;
async function bytes(path: string) {
  if (concert) {
    const payload = el("music-" + path);
    if (!payload) throw Error("Missing concert data " + path);
    const encoded = payload.textContent!;
    const bytes = Uint8Array as typeof Uint8Array & {
      fromBase64?: (s: string) => Uint8Array<ArrayBuffer>;
    };
    if (bytes.fromBase64) return bytes.fromBase64(encoded).buffer;
    const s = atob(encoded);
    const u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }
  return (await open(path)).arrayBuffer().catch(lost);
}
/** The line broke, so it is worth asking again. Any other error is in the data. */
class Lost extends Error {
  constructor() {
    super("The connection was lost");
  }
}
function lost(e: unknown): never {
  throw e instanceof TypeError ? new Lost() : e;
}
async function open(path: string, signal?: AbortSignal) {
  const res = await fetch(new URL("./data/k208-cantabile/" + path, document.baseURI), { signal }).catch(lost);
  if (res.status >= 500) throw new Lost();
  if (!res.ok) throw Error(path + " unavailable");
  return res;
}
/** Waits longer after every failure in a row, but not once the line is back. */
const calm = (misses: number) =>
  new Promise<void>((resolve) => {
    const go = () => {
      clearTimeout(timer);
      removeEventListener("online", go);
      resolve();
    };
    const timer = setTimeout(go, Math.min(64000, 2000 * 2 ** misses));
    addEventListener("online", go);
  });
/** What the page cannot open without is asked for until it is there. */
async function insist<T>(read: () => Promise<T>) {
  for (let misses = 0; ; misses++) {
    try {
      return await read();
    } catch (e) {
      if (!(e instanceof Lost)) throw e;
      message.textContent = "The connection was lost · Trying again…";
      await calm(misses);
    }
  }
}
async function checksum(data: ArrayBuffer) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}
function owned(t: Take, key: string) {
  const asset = t.assets[key]!;
  if (asset.take !== t.id || !asset.file.startsWith(t.id.slice(0, 12) + "-"))
    throw Error("Different performance");
  return asset;
}
const read = async (t: Take, key: string) => unpack(owned(t, key), key, t.attackRows + t.returnRows);
async function unpack(asset: Pick<Asset, "file" | "sha" | "decoded" | "delta">, key: string, stride = 0) {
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
  if (!key.startsWith("jack-") || !stride || raw.byteLength % (stride * 5 * 2)) throw Error("Invalid jack page");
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
  const [keyboard, force, flow, pivot, backing] = await Promise.all([
    read(t, "keys"), read(t, "force"), read(t, "breath"), t.levers && read(t, "pivot"),
    t.arm && read(t, "backing"),
  ]);
  const rows = Math.floor(Math.round(t.seconds * t.rate) / 800);
  if (
    keyboard.byteLength !== rows * 2 * t.wires.length ||
    (pivot && pivot.byteLength !== rows * t.levers!.length) ||
    (backing && backing.byteLength !== Math.ceil(Math.round(t.seconds * t.rate) / 48) * 8) ||
    force.byteLength !== t.escapes.length * t.attackRows * 2 ||
    flow.byteLength !== rows * 8 ||
    t.frequencies.length !== 24 ||
    t.airMap.length !== t.nodes.length ||
    t.escapes.length !== t.events.length * 2
  )
    throw Error("Incomplete performance");
  return {
    field: new Uint8Array(keyboard),
    pivot: pivot && new Uint8Array(pivot),
    backing: backing && new Int16Array(backing),
    finger: new Int16Array(0),
    force: new Int16Array(force),
    breath: new Float32Array(flow),
    board: new Uint8Array(0),
    motion: new Int8Array(0),
    modes: new Float32Array(0),
    cycle: new Int16Array(0),
    edge: new Int16Array(0),
    rays: new Int16Array(0),
    flight: new Int16Array(0),
    jack: new Int16Array(0),
    flyback: new Int16Array(0),
    wave: new Int16Array(0),
    air: new Int16Array(0),
    port: new Int16Array(0),
    pages: new Map(),
    wanted: new Map(),
    pending: new Set(),
    misses: new Map(),
  };
}

// A time page contains eight seconds of fields or 32 two-register plucks.
// Bind asynchronous loads to the requesting solve. The audio clock keeps
// running while a new view waits for its first measurements.
function measurements(frame: number, event: number) {
  const p = probes,
    t = take;
  // A late error from an abandoned view or seek must not stop this one.
  p.wanted.clear();
  let available = true;
  const frames = Math.floor(Math.round(t.seconds * t.rate) / 800);
  function need(
    key:
      "port" | "board" | "motion" | "air" | "wave" | "jack" | "flyback" | "cycle" | "modes" | "edge" | "rays" | "flight" | "finger",
    width: number,
    stroke = false,
  ) {
    const rows = key === "modes" ? t.nodes.length + frames : stroke ? t.escapes.length : frames;
    const at = stroke ? event * 2 : clamp(frame, frames - 1);
    const block = key === "modes" ? rows : stroke ? 64 : 480;
    // A chord or a long held bass can span a page boundary. Keep the
    // preceding gestures alive while the upper voice moves ahead.
    const reach = key === "finger" ? 60 : stroke ? 0 : 48;
    const first = Math.floor(Math.max(0, at - reach) / block);
    const lastPage = Math.floor(Math.min(rows - 1, at + reach) / block);
    const ahead = source && key !== "finger" ? (stroke ? 18 : 75) : 0;
    const end = Math.floor(Math.min(rows - 1, at + reach + ahead) / block);
    for (let i = first; i <= end; i++) {
      const id = key === "modes" ? key : key + "-" + i;
      // Keep only the previous, current and next blocks. Even after
      // inspecting the whole piece, unused minutes own no field data.
      const slot = key + "/" + (i % 3);
      p.wanted.set(slot, id);
      if (p.pages.get(slot) === id) continue;
      if (i <= lastPage) available = false;
      if (p.pending.has(id)) continue;
      p.pending.add(id);
      const start = i * block;
      void read(t, id)
        .then((data) => {
          p.pending.delete(id);
          p.misses.delete(id);
          if (p.wanted.get(slot) !== id) return;
          const unit = p[key].BYTES_PER_ELEMENT;
          if (data.byteLength !== Math.min(rows - start, block) * width * unit)
            throw Error("Short page " + id);
          if (!p[key].length) {
            const storage = new ArrayBuffer(Math.min(rows, 3 * block) * width * unit);
            if (key === "board") p.board = new Uint8Array(storage);
            else if (key === "motion") p.motion = new Int8Array(storage);
            else if (key === "modes") p.modes = new Float32Array(storage);
            else p[key] = new Int16Array(storage);
          }
          new Uint8Array(p[key].buffer).set(new Uint8Array(data), (i % 3) * block * width * unit);
          if (key === "port") p.bridgePower = undefined;
          p.pages.set(slot, id);
          if (p === probes) {
            last = -1;
            wake();
          }
        })
        .catch(async (err) => {
          const needed = () => p === probes && p.wanted.get(slot) === id;
          if (err instanceof Lost) {
            // The music and the last picture stay while the page asks again.
            const misses = p.misses.get(id) ?? 0;
            p.misses.set(id, misses + 1);
            if (needed() && !message.textContent) message.textContent = missing;
            await calm(misses);
            p.pending.delete(id);
            if (needed()) {
              last = -1;
              wake();
            }
            return;
          }
          p.pending.delete(id);
          if (needed()) fail(err);
        });
    }
  }
  if (
    !concert &&
    (view === "bridge" ||
      view === "field" ||
      (view === "case" && showLabels && (shot === "full" || shot === "desk") && frame >= 0))
  )
    need("port", 3 * t.wires.length);
  if (view === "air" || view === "field") {
    if (view === "air" || split) need("air", 2 * t.volumes);
    if (view === "field" || split) need(layer === "signed" ? "motion" : "board", t.nodes.length);
  }
  if (view === "jack") need("jack", (t.attackRows + t.returnRows) * 5, true);
  if (view === "jack" && t.action) need("flyback", t.attackRows + t.returnRows, true);
  if (showingPlayer()) need("finger", t.gripRows! * 6, true);
  if (view === "wire") need("wave", 33 * 2 * 49, true);
  if (view === "cycle") need("cycle", 769 * 4, true);
  if (view === "release") need("edge", t.edgeRows * 8, true);
  if (view === "sound") {
    if (paths) need("flight", 769, true);
    else need("rays", 15);
  }
  if (view === "modes") need("modes", 24);
  if (available && message.textContent === missing) message.textContent = "";
  return available;
}
const missing = "Some measurements did not arrive · Trying again…";
let take: Take, probes: Probes, stage: Awaited<ReturnType<typeof createStage>> | undefined;
let handMode: HandMode = "hands";
const showingPlayer = () => view === "keys" && handMode !== "bare" && !!take?.gripRows;
function followHand() {
  const visible = showingPlayer();
  handView.hidden = !visible;
  const joins = visible && !!take.articulation;
  el("join").hidden = !joins;
  el("explain").hidden = joins;
  if (joins) el("join").inert = true;
  if (view === "keys")
    write("legend", joins ? "Thin · finger load　Thick · strings free　Select a time to inspect" : descriptions.keys[0]);
  stage?.followHand(visible ? +handView.value : -1);
  const unit = visible ? "millisecond" : sampleView() ? "sample" : "probe frame";
  el("back").setAttribute("aria-label", "Step back one " + unit);
  el("forward").setAttribute("aria-label", "Step forward one " + unit);
  last = -1;
  wake();
}
function traceHand(i: number) {
  if (showingPlayer() && pinned) return inspectIndex;
  if (!showingPlayer() || +handView.value < 0) return i;
  const part = 1 - Number(handView.value);
  while (i > 0 && take.events[i]!.hand !== part) i--;
  return take.events[i]!.hand === part ? i : Math.max(0, take.events.findIndex(e => e.hand === part));
}

function joinControls() {
  const playJoin = el<HTMLButtonElement>("joinPlay"),
    previous = el<HTMLButtonElement>("joinPrev"),
    next = el<HTMLButtonElement>("joinNext"),
    digit = el<HTMLButtonElement>("digitNext"),
    roll = el<HTMLCanvasElement>("joinRoll");
  let index = -1, before = -1, after = -1, reuse = -1, measured: Take | undefined;
  let clock: (x: number) => number;
  // A chord rolled by one hand is one onset group. Do not measure
  // the spread of its notes as an overlap with the next group.
  function neighbours(i: number) {
    const line = take.events, a = line[i]!;
    before = after = reuse = -1;
    for (let j = i-1; j >= 0; j--) {
      if (line[j]!.hand === a.hand) { before = j; break; }
    }
    for (let j = i+1; j < line.length; j++) {
      const b = line[j]!;
      if (b.hand !== a.hand) continue;
      if (reuse < 0 && b.finger === a.finger) reuse = j;
      if (b.tick === a.tick && b.playBar === a.playBar) continue;
      if (after < 0) after = j;
      const c = line[after]!;
      if (c.tick === b.tick && c.playBar === b.playBar) {
        if (earlierSlip(j) < earlierSlip(after)) after = j;
      } else if (reuse >= 0) break;
    }
    previous.disabled = before < 0;
    next.disabled = after < 0;
    digit.disabled = reuse < 0;
  }
  function freeze(sec: number) {
    if (!ready || index < 0) return;
    stop();
    move(sec);
    inspectIndex = index;
    pinned = true;
    wake();
  }
  const row = () => take.articulation![index]!;
  previous.onclick = () => focus(before);
  next.onclick = () => focus(after);
  digit.onclick = () => focus(reuse);
  roll.onclick = (e) => { if (clock) freeze(clock(e.offsetX)); };
  el("joinPress").onclick = () => freeze(row()[0] / take.rate);
  el("joinLift").onclick = () => freeze(row()[1] / take.rate);
  el("joinDamp").onclick = () => freeze(Math.max(row()[4], row()[5]) / take.rate);
  playJoin.onclick = () => {
    if (!ready || index < 0) return;
    const halt = previewUntil > 0;
    focus(index);
    if (halt) return;
    position = Math.max(0, take.events[index]!.on - .16);
    const last = Math.max(row()[4], row()[5], after < 0 ? 0 : earlierSlip(after));
    previewUntil = Math.min(take.seconds, last/take.rate + .45);
    void context.resume();
    start();
  };
  return (i: number, s: number) => {
    if (i !== index || take !== measured) neighbours(i);
    index = i;
    measured = take;
    el("join").inert = false;
    clock = drawJoin(take, i, after, s);
    write("joinPlay", previewUntil ? "■ Stop" : after < 0 ? "▶ Hear end" : "▶ Hear join");
    const e = take.events[i]!, data = contactAt(take, probes, i, s);
    const angles = data && s < e.off + e.lift! ?
      data.slice(3,6).map(q => (q*180/Math.PI).toFixed(1) + "°").join("  ") : "—";
    write("bend", "Joint change  " + angles);
    const support = supportAt(probes, e.hand ? 0 : 1, s);
    el("support").hidden = !support;
    if (support) write("support", "Wrist " + (support[0] < 0 ? "↓ " : "↑ ") +
      Math.abs(support[0]).toFixed(2) + " mm · " + support[1].toFixed(2) + " N across the hand");
  };
}
const paintJoin = joinControls();
type Entry = {
  id: string;
  wood: string;
  stagger: number;
  file: string;
  sha: string;
  decoded: string;
  rho: number;
  el: number;
  work: number;
  rms: Record<string, number>;
};
const metalName = "gold-14k-px0314";
const alloy = el<HTMLButtonElement>("alloy");
const isMetal = (t: Layout) => t.wood === metalName;
let wantsGold = new URLSearchParams(location.search).get("gold") === "1",
  boardChoice = "0";
let catalog: Entry[] = [];
const takes = new Map<string, Promise<Take>>();
const models = new Map<string, Promise<Probes>>();
const recordings = new Map<string, Promise<AudioBuffer>>();
const smallDevice =
  matchMedia("(max-width: 720px)").matches ||
  ((navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8) <= 4;
// Reuse a wood/gold pair, including in-flight requests. Drop failed
// fetches and evict the least recently used entry on the next selection.
function cached<T>(cache: Map<string, Promise<T>>, key: string, limit: number, read: () => Promise<T>) {
  let task = cache.get(key);
  if (task) cache.delete(key);
  else {
    task = read();
    task.catch(() => {
      if (cache.get(key) === task) cache.delete(key);
    });
  }
  cache.set(key, task);
  if (cache.size > limit) cache.delete(cache.keys().next().value!);
  return task;
}
function selectedEntry(metal = wantsGold, lowered = voicing.value === "1") {
  const name = metal ? metalName : boardChoice === "1" ? "cedar-western-red" : "spruce-sitka";
  const entry = catalog.find((c) => c.wood === name && !!c.stagger === lowered);
  if (!entry) throw Error("Missing material or voicing");
  return entry;
}
function loadTake(entry: Entry) {
  return cached(takes, entry.id, 6, async () => {
    const t: Take = JSON.parse(new TextDecoder().decode(await unpack(entry, "score")));
    // Studio exports before the finger-operated action used shorter windows.
    t.attackRows ??= 321;
    t.returnRows ??= 384;
    t.edgeRows ??= 512;
    // Before the balance rail was specified, both ranks used the same
    // cam travel (plucked_bank at cf4509ff7d, assembly slot 18). Restore
    // it once for the live solver and the 3D jacks. A partially specified
    // lever action must still fail the live construction check.
    if (t.card.pivot_to_nut_m === undefined && !t.levers && !t.arm &&
        t.wires.every(w => w.lift === undefined)) {
      for (const wire of t.wires) wire.lift = t.card.travel_m;
    }
    if (
      (t.levers ? t.attackRows !== 513 || t.returnRows !== 512 || t.edgeRows !== 1024 ||
        !t.gripRows || t.gripRows % 2 || t.levers.length !== 56 :
        t.attackRows !== 321 || t.returnRows !== 384 || t.edgeRows !== 512) ||
      t.id !== entry.id ||
      t.wood !== entry.wood ||
      t.card.stagger_m !== entry.stagger ||
      t.card.rho !== entry.rho ||
      (take &&
        (t.rate !== take.rate ||
          take.seconds !== t.seconds ||
          JSON.stringify(t.events) !== JSON.stringify(take.events)))
    )
      throw Error("Incompatible performance");
    return t;
  });
}
const mechanics = (t: Take) => cached(models, t.id, 2, () => loadProbes(t));
// The studio's recordings play while they arrive. The travel edition
// carries its own and needs no network. The recording in use and the ones in
// the cache go on arriving. The rest stop, so that they do not hold up these.
const lines = new Map<string, AbortController>();
let inUse = "";
function hangUp() {
  for (const [id, line] of lines)
    if (id !== inUse && !recordings.has(id)) {
      line.abort();
      lines.delete(id);
    }
}
function recordingFor(t: Take, key: string) {
  const id = t.id + key;
  if (recording && id === inUse) {
    if (smallDevice) recordings.clear();
    hangUp();
    return Promise.resolve(buffer!);
  }
  const task = cached(recordings, id, smallDevice ? 1 : 2, async () => {
    if (concert) return context.decodeAudioData(await read(t, key));
    const asset = owned(t, key), line = new AbortController();
    lines.set(id, line);
    const sound = await arrivingFlac(await open(asset.file, line.signal), asset.sha).catch(lost);
    whole(sound)!.catch(() => {
      if (recordings.get(id) === task) recordings.delete(id);
    });
    return sound;
  });
  hangUp();
  return task;
}
/** Stops and says why. Play fetches the recording again and goes on from this
 * place. */
function silenced(e: unknown) {
  stop();
  recording = false;
  dropped = true;
  message.classList.remove("busy");
  message.textContent =
    "Playback stopped · " +
    (e instanceof TypeError ? "The connection was lost" : e instanceof Error ? e.message : String(e)) +
    " · Press Play to try again";
}
/** The recording in use can still break off. */
const watchLine = (sound: AudioBuffer) =>
  whole(sound)?.catch((e) => {
    if (buffer === sound && recording) silenced(e);
  });
let counterpart: Take | undefined;
let pairing: Take | undefined,
  pairMisses = 0;
// The unison clocks need a second score, never a second audio source.
// Opening this chart in mid-phrase must leave the audio clock running.
async function pairScore(t: Take) {
  if (pairing === t) return;
  pairing = t;
  try {
    const partner = catalog.find((c) => c.wood === t.wood && !!c.stagger !== !!t.card.stagger_m);
    if (!partner) throw Error("Missing paired voicing");
    const other = await loadTake(partner);
    pairMisses = 0;
    if (t === take) {
      counterpart = other;
      last = -1;
      wake();
    }
  } catch (e) {
    if (t !== take || view !== "pair") return;
    if (!(e instanceof Lost)) return fail(e);
    message.textContent ||= missing;
    await calm(pairMisses++);
    last = -1;
    wake();
  } finally {
    if (pairing === t) pairing = undefined;
  }
}
function describe() {
  const gold = isMetal(take);
  document.documentElement.dataset.material = gold ? "gold" : "wood";
  alloy.setAttribute("aria-pressed", String(gold));
  const name = boardChoice === "1" ? "Western red cedar" : "Sitka spruce";
  el("alloyAction").textContent = gold
    ? "Return to " + name
    : "What if the entire harpsichord were made of 14K gold?";
  if (gold) {
    const channel = mic.value;
    const change = 20 * Math.log10(selectedEntry(true).rms[channel]! / selectedEntry(false).rms[channel]!);
    el("specimen").textContent = "14K gold · ⅔ scale · " + change.toFixed(1).replace("-", "−") + " dB";
    el("specimen").title =
      "Whole-piece RMS pressure relative to " + name + " at this microphone, with no change in playback gain";
  } else {
    el("specimen").textContent = name + " · Full scale";
    el("specimen").title = "";
  }
  wood.disabled = gold || !catalog.some(c => c.wood === "cedar-western-red");
  wood.value = gold ? "gold" : boardChoice;
  const u = new URL(location.href);
  if (gold) u.searchParams.set("gold", "1");
  else u.searchParams.delete("gold");
  if (u.href !== location.href && location.protocol !== "file:") history.replaceState(null, "", u);
  if (!macro || view !== "jack") el("explain").textContent = storyFor(view);
  cutawayCaption();
}
function storyFor(v: View) {
  if (v === "sound" && paths)
    return "Watch an example pulse take two routes at 343 m/s. Below, all cells contribute. Blue bands mark opposing pressures. Scrub across one and see how the reflected wave changes the sum. The separate pressure scope follows your selected listener.";
  if (!take) return descriptions[v][1];
  if (v === "air")
    return (
      "The moving board changes the pressure in " +
      take.volumes +
      " connected volumes. The air pushes back on the board and moves through the rose. Signed shows compression in orange and rarefaction in blue. The view projects the cavity onto the plate."
    );
  if (isMetal(take)) {
    if (v === "field")
      return "The gold sheet has the same stiffness in every direction. Its ribs and bridge still favour certain paths. Compare a signed snapshot with the regions that move most over time.";
    if (v === "case")
      return "Follow a key from the hollow jack to the gold spring, wire and bridge. The shorter case lets the dense wires reach pitch. Listen for the softer projection at unchanged gain.";
    if (v === "jack")
      return "A thin gold spring replaces the quill. Watch it curl under the wire, then step through the instant the force drops. On return the tongue pivots past the wire.";
  }
  return descriptions[v][1];
}
async function wireStudy() {
  if (!ready || el("alloyStudy").hidden) return;
  const base = selectedEntry(false),
    gold = selectedEntry(true);
  const [wood, metal] = await Promise.all([loadTake(base), loadTake(gold)]);
  if (base !== selectedEntry(false) || gold !== selectedEntry(true)) return;
  const select = el<HTMLSelectElement>("goldKey");
  if (!select.options.length) {
    select.replaceChildren(
      ...wood.wires.filter((_, i) => i % 2 === 0).map((w) => new Option(note(w.key), String(w.key))),
    );
    select.value = "69";
  }
  const receiver = mic.value;
  const db = 20 * Math.log10(gold.rms[receiver]! / base.rms[receiver]!);
  el("usual").textContent = base.wood.startsWith("spruce") ? "Spruce" : "Cedar";
  function show() {
    const key = +select.value,
      k = (key - wood.card.first_key) * 2;
    const a = wood.wires[k]!,
      b = metal.wires[k]!;
    const hz = metal.card.concert_hz * 2 ** ((key - 69) / 12);
    const stress = (L: number) =>
      gold.rho * (2 * L * hz) ** 2 - (gold.el * ((Math.PI * b.diameter) / L) ** 2) / 16;
    const proof = metal.card.proof_pa!;
    const full = stress(a.length),
      short = stress(b.length);
    el("stretch").textContent =
      note(key) +
      " · " +
      hz.toFixed(1) +
      " Hz. Gold at the original length needs " +
      Math.round(full / 1e6) +
      " MPa. The shortened wire needs " +
      Math.round(short / 1e6) +
      " MPa. The white line marks " +
      Math.round(proof / 1e6) +
      " MPa, the alloy’s proof stress.";
    el("unscaled").style.width = Math.min(100, (50 * full) / proof) + "%";
    el("shorter").style.width = (50 * short) / proof + "%";
    const impact = wood.events.findIndex((e) => e.key === key);
    const button = el<HTMLButtonElement>("tryKey");
    button.hidden = impact < 0;
    button.textContent = "Hear the first " + note(key) + " in context ↗";
    button.onclick = () => {
      if (impact < 0) return;
      el<HTMLDialogElement>("notes").close();
      stop();
      rank.value = "0";
      pick("jack");
      move(Math.max(0, take.events[impact]!.on - 0.035));
      void context.resume();
      start();
      el("desk").scrollIntoView({ block: "start" });
    };
    const slip = (t: Take) =>
      ((t.escapes[2 * impact]![0] - Math.round(t.events[impact]!.on * t.rate)) * 1000) / t.rate;
    const row = (name: string, x: number, y: number, digits: number, unit: string) => {
      const tr = document.createElement("tr");
      tr.insertCell().textContent = name;
      for (const n of [x, y]) tr.insertCell().textContent = n.toFixed(digits) + " " + unit;
      return tr;
    };
    el("metrology").replaceChildren(
      row("Speaking length", 1000 * a.length, 1000 * b.length, 1, "mm"),
      row("Tension", a.tension, b.tension, 2, "N"),
      row("Leaf thickness", 1e6 * a.thickness, 1e6 * b.thickness, 1, "µm"),
      ...(impact < 0
        ? []
        : [
            row("First slip after key down", slip(wood), slip(metal), 2, "ms"),
            row(
              "Wire energy at slip",
              1e6 * wood.escapes[2 * impact]![5],
              1e6 * metal.escapes[2 * impact]![5],
              1,
              "µJ",
            ),
          ]),
      row("Lowest board mode", wood.frequencies[0]!, metal.frequencies[0]!, 1, "Hz"),
      row("Net bridge work", 1e3 * wood.work, 1e3 * metal.work, 1, "mJ"),
      row("RMS pressure", 1e3 * base.rms[receiver]!, 1e3 * gold.rms[receiver]!, 2, "mPa"),
    );
    el("calibration").textContent =
      (impact < 0
        ? "This key is silent in K. 208. "
        : "Slip and energy refer to this key’s first attack, in bar " + wood.events[impact]!.bar + ". ") +
      "Work and pressure cover the entire piece. At the " +
      { room: "chamber pair", direct: "direct microphone", seat: "keyboard" }[receiver] +
      " the gold instrument measures " +
      Math.abs(db).toFixed(1) +
      " dB " +
      (db < 0 ? "quieter" : "louder") +
      " at the same gain." +
      (concert ? " Values measured before MP3 encoding." : "");
  }
  select.onchange = show;
  show();
  el("bench").hidden = false;
}
function openNotes(gold = false) {
  const notes = el<HTMLDialogElement>("notes");
  notes.showModal();
  if (gold) el("whyScale").focus();
  else notes.scrollTop = 0;
  void wireStudy()
    .then(() => {
      if (gold) el("whyScale").scrollIntoView({ block: "start" });
    })
    .catch((e) => {
      el("stretch").textContent = String(e);
      el("bench").hidden = false;
    });
}
function sectionBuffers(n: number) {
  return { air: new Int16Array(n), board: new Int16Array(n), height: new Float32Array(n) };
}
let view: View = "case",
  turn = 0,
  ready = false,
  position = 0,
  origin = 0;
let source: Voice | undefined, buffer: AudioBuffer | undefined, context: AudioContext;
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
  shot: "full" | "desk" | "rose" | "pluck" | "lid" | "plaque" = "desk",
  band = 0,
  showLabels = true;
let starts = [0],
  loopBar = 0;
let split: CrossSection | undefined;
let paths = false;
let previewUntil = 0;
const path: View[] = ["release", "wire", "cycle", "bridge", "field", "air", "sound", "spectrum"];
const pathNames = [
  "last touch",
  "string",
  "bridge force",
  "power",
  "board",
  "case air",
  "listener",
  "spectrum",
];
const microscope = (v: View) => ["jack", "release", "sound", "wire", "cycle"].includes(v);
const sampleView = () => view === "release" || view === "cycle" || (view === "sound" && paths);
const active = (id: string) => el(id).getAttribute("aria-pressed") === "true";
const earlierSlip = (i: number) => Math.min(take.escapes[2 * i]![0], take.escapes[2 * i + 1]![0]);
// The listener hears both registers. Its clock never depends on a hidden rank selector.
const strokeOrigin = (i: number, v: View) =>
  v === "sound" ? earlierSlip(i) : take.escapes[2 * i + Number(rank.value)]![0];
const slipMark = (i: number) => 192 + take.escapes[2 * i + Number(rank.value)]![0] - earlierSlip(i);
let codes = new Int16Array(),
  envelope = new Float32Array();
const now = (at = context.currentTime) => {
  if (!source) return position;
  const raw = position + Math.max(0, at - origin) * rate;
  const a = starts[loopBar]!,
    b = starts[loopBar + 1]!;
  return source.loop && raw >= b ? a + ((raw - a) % (b - a)) : clamp(raw, previewUntil || take.seconds);
};
const barAt = (s: number) => {
  const i = starts.findIndex((b) => b > s);
  return i < 0 ? starts.length - 2 : Math.max(0, i - 1);
};
let recording = false,
  /** Its download broke off. Drawing goes on without it until Play asks again. */
  dropped = false,
  waitingForSound = false;
function playState(active: boolean) {
  const label = active ? "Pause" : "Play";
  play.setAttribute("aria-label", label);
  play.querySelector("span")!.textContent = label;
  play.querySelector("path")!.setAttribute("d", active ? "M5 3h5v18H5zm9 0h5v18h-5z" : "M6 3v18l15-9z");
}
// The clock stands still while a jump, a bar loop or a slower speed waits for
// its part of the recording, and when a call or another app takes the sound
// away.
function awaitSound() {
  const waits = !!source && context.state !== "running";
  if (waits && !held(context)) {
    stop();
    previewUntil = 0;
    if (!loading) {
      message.classList.remove("busy");
      message.textContent = "The sound was interrupted. Press Play to go on.";
    }
    wake();
    return;
  }
  if (loading || message.classList.contains("busy") === waits) return;
  message.classList.toggle("busy", waits);
  message.textContent = waits ? "Opening recording…" : "";
}
/** Ends the wait for a part of a new recording. Pause, a loop or another speed
 * changes which part that is. */
let moved = () => {};
function stop() {
  moved();
  if (waitingForSound || source) playState(false);
  waitingForSound = false;
  if (!source) return;
  position = now();
  source.onended = null;
  source.stop();
  source.disconnect();
  source = undefined;
}
// A source that is still sounding plays up to the moment its successor begins.
function start(previous?: Voice) {
  if (!ready || !buffer) return;
  renders?.pause();
  const when = soon(context);
  if (previous) position = now(when);
  // A speed or microphone change can restart the source after the preview
  // ran out of samples but before the browser delivered its ended event.
  if (previewUntil && position >= previewUntil) return playbackEnded();
  if (!recording) {
    waitingForSound = true;
    playState(true);
    if (!loading) void change(true);
    return;
  }
  slow = 0;
  manual = false;
  pinned = previewUntil > 0;
  if (position >= take.seconds) position = 0;
  if (previous) {
    previous.onended = null;
    previous.stop(when);
  }
  // What an earlier stop said is over.
  if (!loading && !message.classList.contains("busy") && message.textContent !== missing) message.textContent = "";
  source = voice(context, buffer);
  source.connect(context.destination);
  rate = speed();
  source.playbackRate.value = rate;
  loopBar = barAt(position);
  source.loop = loop && !previewUntil;
  if (source.loop) {
    source.loopStart = starts[loopBar]!;
    source.loopEnd = starts[loopBar + 1]!;
  }
  origin = when;
  source.onended = playbackEnded;
  if (previewUntil) source.start(when, position, previewUntil - position);
  else source.start(when, position);
  wake();
  playState(true);
  moved();
}
function playbackEnded() {
  stop();
  if (previewUntil) {
    previewUntil = 0;
    focus(inspectIndex);
    if (
      view === "bridge" ||
      view === "air" ||
      view === "field" ||
      view === "spectrum" ||
      (view === "sound" && !paths)
    )
      position += 0.08;
  } else position = take.seconds;
  wake();
}
function move(t: number) {
  if (!ready) return;
  const playing = !!source || waitingForSound;
  stop();
  previewUntil = 0;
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
  if (source || waitingForSound) {
    stop();
    previewUntil = 0;
  } else {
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
    "Gold from middle C · Mint below · Brightness tracks string energy",
    "Watch the pad flatten as the key begins to turn. Both jacks push back through one lever. Choose Tendons to see the bones and the flexors pulling across multiple joints. The fingering is a playable reading of the score. The player’s build and resting posture are estimates.",
  ],
  jack: [
    "Stroke microscope · Samples every 0.125 ms",
    "The tip bends until the wire slides over its edge. Compare the solid force curve with the dashed one for its partner. Choose Return to follow the falling jack. The model bypasses the tip on the way down.",
  ],
  release: [
    "Last touch → First free · Each step is 20.83 µs",
    "Both jacks share one key and one clock. The wire slides along a shortening quill until contact ends. Arrows show the two force components at the wire. Compare their fall with the tension that remains in the ringing string.",
  ],
  sound: [
    "Nine directions · Each ring is one 16.7 ms pressure window",
    "Look along the rim from the player’s seat. Eight spokes sample the outgoing wave above the horizon. The centre points straight up. The lid screens some directions and sends a second wave into others. Open Lid paths to see the waves add at the close microphone.",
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
    "The plate, ribs and bridge have their own bending patterns. The white line follows the bridge. The dot marks the last key. Mint shows how much kinetic energy the moving board carries in each shape. Change the material and watch the frequencies shift.",
  ],
  bridge: [
    "Gold into the board · Blue back into a wire · 16.7 ms mean",
    "Follow the arrows. Gold carries power into the board, blue back to a string. The bars show the last 0.8 seconds of net power, with the signed work above. Select a key to isolate its pair. Both lift and roll contribute.",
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
  el("relief").hidden = !split;
  el("openCase").setAttribute("aria-pressed", String(!!split));
  if (!split) return;
  el("explain").textContent =
    (active("relief")
      ? "Above, height plots board velocity at 4 mm per mm/s. "
      : "Above, colour shows board velocity. ") +
    "Below, pressure colours the air volumes. The ribs and bridge sit between them for orientation. Select a point on the " +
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
function inspection() {
  const camera = !diagram(view) || (view === "jack" && macro) ? stage?.cameraOffset() : undefined;
  return { view, manual, returning, sample: micro.value, selected, band, split, shot, camera };
}
function pick(v: View, saved?: ReturnType<typeof inspection>) {
  probes?.wanted.clear();
  view = v;
  delete detail.dataset.event;
  delete detail.dataset.sample;
  delete detail.dataset.clock;
  delete detail.dataset.load;
  slow = 0;
  manual = saved?.manual ?? false;
  selected = saved?.selected ?? -1;
  band = saved?.band ?? 0;
  el("space").hidden = v !== "jack";
  el("inspect").classList.toggle("macro", v === "jack" && macro);
  detail.hidden = v === "jack" && macro;
  const microView = microscope(v),
    field = v === "field" || v === "air";
  if (microView && ready && !pinned) inspectIndex = inspectionAt(now());
  for (const b of document.querySelectorAll<HTMLButtonElement>("#views button"))
    b.setAttribute("aria-pressed", String(b.dataset.view === v));
  el("inspect").hidden = !microView;
  el("target").hidden = v !== "bridge";
  if (v === "bridge" && pinned && !saved) selected = take.events[inspectIndex]!.key;
  watch.value = String(selected);
  el("modeTools").hidden = v !== "modes";
  el("tickAhead").hidden = el("tickBack").hidden = !sampleView();
  followHand();
  el("snap").hidden = v !== "release";
  el("listener").hidden = v !== "sound";
  rank.hidden = v === "sound";
  el("scrub").hidden = v === "sound" && !paths;
  el("echoes").hidden = paths;
  el("directions").setAttribute("aria-pressed", String(!paths));
  el("reflection").setAttribute("aria-pressed", String(paths));
  for (const id of ["powerHistory", "arrows"]) el(id).hidden = v !== "bridge";
  el("raw").hidden = el("relief").hidden = !field;
  el("pairTools").hidden = v !== "pair";
  el("analysis").hidden = v !== "pair" && v !== "touch" && v !== "spectrum" && v !== "modes";
  el("return").hidden = v !== "jack";
  returning = saved?.returning ?? false;
  el("return").setAttribute("aria-pressed", String(returning));
  if (take) micro.max = String(strokeLimit());
  // Restore the correct range before restoring a saved time.
  if (saved) micro.value = saved.sample;
  el("followBand").hidden = v !== "spectrum";
  for (const id of ["model", "pins", "stagefoot", "renderer", "reading", "annotate"])
    el(id).hidden = diagram(v);
  el("layers").hidden = el("scale").hidden = !field;
  el("lenses").hidden = v !== "case";
  el("gripTools").hidden = v !== "keys" || !take?.levers;
  if (v !== "keys") el("legend").textContent = descriptions[v][0];
  el("explain").textContent = storyFor(v);
  if (v === "sound" && paths) {
    el("legend").textContent = "Close mic · First 16 ms after the earlier slip · 48 kHz";
  }
  if (v === "jack" && macro) {
    el("model").hidden = el("renderer").hidden = false;
    el("model").style.visibility = "hidden";
    stage?.select(v);
    el("legend").textContent = "Drag to orbit · Magnified section · Force arrow at the wire";
    el("explain").textContent =
      "Follow the cut end of the wire. The jack rises, the leaf curls and the wire moves clear of its edge. Step through the force drop. The grid behind the action has a 1 mm pitch. The cloth, pivot and holder are illustrative. On return only the root is shown.";
  }
  if (!field) split = undefined;
  else if (saved) split = saved.split;
  cutawayCaption();
  if (!diagram(v)) {
    el("model").style.visibility = "hidden";
    stage?.select(view);
    stage?.open(!!split);
    aim(saved?.shot ?? "desk");
    refreshLayer();
  }
  last = -1;
}
function fail(e: unknown) {
  slow = 0;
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
const needsSound = () => position > 0 || view === "spectrum" || sampleView();
let loading = false;
async function change(listen = false) {
  loading = true;
  const ticket = ++turn;
  const entry = selectedEntry();
  const receiver = mic.value;
  const request = listen || !!source || waitingForSound || needsSound();
  message.classList.toggle("busy", !!probes);
  message.textContent = probes
    ? listen
      ? "Opening recording…"
      : "Preparing comparison…"
    : "Opening the instrument…";
  try {
    const target = await loadTake(entry);
    if (ticket !== turn) return;
    const audio = target.assets[receiver]!;
    const [next, sound] = await Promise.all([
      mechanics(target),
      request ? recordingFor(target, receiver) : context.createBuffer(audio.channels!, 577, target.rate),
    ]);
    if (ticket !== turn) return;
    if (
      sound.sampleRate !== target.rate ||
      sound.numberOfChannels !== audio.channels ||
      sound.length !== (request ? Math.round(target.seconds * target.rate) : 577)
    )
      throw Error("Unexpected microphone format");
    // Keep the old take playing until the new one has arrived up to this
    // place. A loop needs only its bars, another speed the whole recording.
    while (source) {
      const coming = arrived(sound, source.loop ? source.loopEnd : rate !== 1 ? Infinity : now() + 3);
      if (!coming) break;
      await Promise.race([coming, new Promise<void>((resolve) => { moved = resolve; })]);
      if (ticket !== turn) return;
    }
    if (take !== target) stage?.prepare(target);
    const levels = Float32Array.from(audio.outline, (x) => x / 255);
    const requested = waitingForSound;
    recording = request;
    inUse = target.id + receiver;
    openings = 0;
    dropped = false;
    loading = false;
    const resume = !!source;
    if (!resume) stop();
    if (take !== target) {
      el("model").style.visibility = "hidden";
      el("stage").setAttribute("aria-busy", "true");
      delete chart.dataset.take;
      delete detail.dataset.take;
    }
    if (take !== target) {
      counterpart = undefined;
      if (pinned && view === "release" && !resume) {
        // The last-contact clock is relative to this take. A new
        // voicing can change which of the two quills leaves first.
        slow = 0;
        manual = false;
      }
      probes?.wanted.clear();
      if (view === "field" || view === "air") selected = -1;
      if (split) split = sectionBuffers(target.nodes.length);
      stage?.activate(target);
    }
    take = target;
    renders?.follow(take);
    micro.max = String(strokeLimit());
    describe();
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
      "Solved performance · " +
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
      (isMetal(take) ? " GPa isotropic · SHA-256 " : " GPa along grain · SHA-256 ") +
      take.id;
    detail.style.visibility = "visible";
    if (resume || requested) start(source);
    if (request) watchLine(sound);
    hangUp();
    wake();
  } catch (e) {
    if (ticket !== turn) return;
    if (ready) return keep(e);
    if (!(e instanceof Lost)) return fail(e);
    message.classList.remove("busy");
    message.textContent = "The connection was lost · Trying again…";
    await calm(openings++);
    if (ticket === turn) void change(listen);
  }
}
let openings = 0;
/** A version that did not arrive leaves the one that is here, and the controls
 * go back to it. */
function keep(e: unknown) {
  console.error(e);
  loading = false;
  wantsGold = isMetal(take);
  if (!wantsGold) boardChoice = take.wood === "cedar-western-red" ? "1" : "0";
  voicing.value = take.card.stagger_m ? "1" : "0";
  mic.value = document.body.dataset.mic!;
  describe();
  if (!recording && (waitingForSound || needsSound())) silenced(e);
  else {
    message.classList.remove("busy");
    message.textContent = "The other version did not arrive. Try again.";
  }
  wake();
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
// A bar cue leaves 35 ms before the first key goes down. At rest, trace
// that key. During playback keep following the last actual key down.
function inspectionAt(t: number, i = eventAt(t)) {
  const next = take.events[i + 1];
  if (!source && next && next.playBar !== take.events[i]!.playBar && t >= starts[next.playBar - 1]!)
    return i + 1;
  return i;
}
// A seek can precede the next painted frame. Only a pinned note or a
// manual inspection should keep following the previous stroke.
function currentStroke() {
  return pinned || manual ? inspectIndex : traceHand(inspectionAt(now()));
}
const overview = document.createElement("canvas");
let overviewKey: Float32Array | undefined;
function drawOverview(c: CanvasRenderingContext2D, w: number, h: number, cursor: number) {
  if (!w || !h) return;
  if (overviewKey !== envelope || overview.width !== score.width || overview.height !== score.height * 2) {
    overviewKey = envelope;
    overview.width = score.width;
    overview.height = score.height * 2;
    const brush = overview.getContext("2d")!;
    brush.scale(1, score.height / h);
    for (let i = 0; i < score.width; i++) {
      const l = Math.floor((i * envelope.length) / score.width),
        r = Math.max(l + 1, Math.floor(((i + 1) * envelope.length) / score.width));
      let a = 0;
      for (let j = l; j < r; j++) a = Math.max(a, envelope[j] ?? 0);
      const size = Math.max(1, Math.min(h, 2.9 * h * a));
      brush.fillStyle = "#ffca7e";
      brush.fillRect(i, (h - size) / 2, 1, size);
      brush.fillStyle = "#86a2a7";
      brush.fillRect(i, h + (h - size) / 2, 1, size);
    }
  }
  const x = Math.round((cursor * score.width) / w),
    edge = (x * w) / score.width,
    cols = score.width - x,
    rows = score.height;
  if (x) c.drawImage(overview, 0, 0, x, rows, 0, 0, edge, h);
  if (cols) c.drawImage(overview, x, rows, cols, rows, edge, 0, w - edge, h);
}
function write(id: string, value: string) {
  const target = el(id);
  if (target.textContent !== value) target.textContent = value;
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
  drawOverview(c, w, h, x(t));
  const { ctx: pen, w: pw, h: ph } = canvas2d(phrase);
  const span = phraseSpan(),
    X = (s: number) => pw * (0.34 + (s - t) / span);
  const chord: number[] = [];
  for (const at of starts)
    if (X(at) >= 0 && X(at) < pw) {
      pen.fillStyle = "#ffffff21";
      pen.fillRect(X(at), 0, 1, ph);
    }
  for (let n = eventAt(t - span - longest); n < take.events.length; n++) {
    const a = take.events[n]!;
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
  write(
    "chord",
    chord.length
      ? chord
          .sort((a, b) => a - b)
          .slice(-3)
          .map(note)
          .join(" ")
      : "·",
  );
  for (const b of controls) {
    const at = +b.dataset.start!;
    const current = String(at <= bar && bar < +b.dataset.end!);
    if (b.getAttribute("aria-current") !== current) b.setAttribute("aria-current", current);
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
  const clock = timecode(t);
  if (el("time").textContent !== clock) {
    el("time").textContent = clock;
    seek.setAttribute("aria-valuetext", clock);
  }
  seek.value = String(t);
  if (bars.value !== String(bar - 1)) bars.value = String(bar - 1);
  write("part", (bar <= 28 ? "I" : "II") + (bar > 39 || (bar > 14 && bar <= 28) ? " · repeat" : " · first"));
}

// The score supplies the sample clock even while the recording and
// measurements are loading. Never step from a previous view's slider.
function trackSample(index: number, s: number) {
  if (view === "release") {
    micro.value = String(slipMark(index) - 1);
    return;
  }
  const slip = strokeOrigin(index, view);
  micro.value = String(clamp(Math.floor(s * take.rate + 1e-6) - slip, 768));
}
function stepSample(delta: number) {
  const tracking = !manual;
  freezeSample();
  if (tracking) trackSample(inspectIndex, position);
  micro.value = String(+micro.value + delta);
}

// Cross section in millimetres. Reconstruct the loaded leaf from the
// measured bending displacement and cantilever shape at the contact.
function inspect(index: number, s: number) {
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
    spread === 0
      ? "Together · same 48 kHz step"
      : (spread > 0 ? "Back" : "Front") + " first · " + Math.abs(spread).toFixed(2) + " ms apart";
  el("difference").textContent = "Bar " + event.bar + " · " + (event.hand ? "Lower" : "Upper") + " part";
  const string = view === "wire",
    sampled = sampleView(),
    snap = view === "release",
    tick = Math.floor(s * take.rate + 1e-6),
    max = strokeLimit();
  const row = (id % 192) * (take.attackRows + take.returnRows) + (returning ? take.attackRows : 0);
  // On Return, stop at this particular jack's strongest reverse contact.
  // Slow replay and scrubbing can still inspect the entire fall.
  let brush = 240;
  if (!manual && view === "jack" && returning && take.action) {
    for (let j = 0, peak = 0; j <= max; j++) {
      const load = probes.jack[(row+j)*5+4]!;
      if (load < peak) { brush = j; peak = load; }
    }
  }
  if (!manual && !sampled)
    micro.value = String(
      string ? clamp(Math.floor((tick - release) / 24), 32)
        : returning ? brush : Math.max(0, Math.ceil(elapsed * 8) - 1),
    );
  if (slow) {
    // Start at the first displayed sample, even on a cold audio or probe load.
    if (slow < 0) slow = performance.now();
    micro.value = String(Math.floor((performance.now() - slow) / (sampled ? 400 / 48 : string ? 50 : 5)));
    if (+micro.value >= max) slow = 0;
  }
  const i = +micro.value, base = row * 5;
  el("pitch").textContent =
    note(event.key) + (detail.clientWidth < 560 ? "" : " · " + (wire.length * 1000).toFixed(0) + " mm");
  // Return samples stay on the six-step grid anchored at key down.
  const held = Math.round(event.off * take.rate) - Math.round(event.on * take.rate);
  const phase = returning ? (6 - (held % 6)) % 6 : 0;
  const ms = (i * (sampled ? 1 : string ? 24 : 6) + phase - (snap ? 192 : 0)) / 48;
  el("moment").textContent = ms.toFixed(sampled || returning ? 3 : 2) + " ms";
  el("microhint").textContent =
    "Stroke " +
    (index + 1) +
    " · " +
    (slow
      ? (sampled ? "1/400" : string ? "1/100" : "1/40") + " speed · Sound paused"
      : manual
        ? "Sample held · Sound paused"
        : snap
          ? "Last loaded sample · 48 kHz"
          : sampled
            ? "After slip · 48 kHz"
            : string
              ? "From release"
              : returning
                ? "Return"
                : s < event.on
                  ? "First stroke preview"
                  : "At slip · 1 mm grid");
  detail.dataset.event = String(id);
  detail.dataset.sample = String(i);
  detail.dataset.take = take.id;
  if (view === "sound" && !paths)
    el("microhint").textContent = "1 m equivalent · Elevation 20.5° · Sector history, newest inside";
  if (string || sampled || view === "sound") return;
  const read = (j: number, p = i) => probes.jack[base + p * 5 + j]!;
  const travel = read(0) / 2000,
    y = read(1) / 2000,
    x = read(2) / 2000,
    bend = read(3) / 2000,
    load = read(4) / 20000;
  const length = take.card.leaf_length_m * 1000,
    d = length - wire.overlap * 1000;
  const turn = take.action ? probes.flyback[row + i]! / 1e5 : undefined;
  const angle = turn ?? 0, rise = (take.action?.hinge[0] ?? 0) * 1000;
  const anchor = travel - wire.clearance * 1000;
  const thickness = wire.thickness * 1000;
  const station = (d+x)*Math.cos(angle) +
    (rise + y + wire.diameter*1000 + thickness - anchor)*Math.sin(angle);
  const returnLabel = returning && take.action
    ? (load < 0 ? "Brush" : angle > 0 ? "Swing" : "Return") + " · " + (angle*180/Math.PI).toFixed(1) + "°"
    : "";
  if (macro && stage) {
    const f = Math.floor(tick / 800) - 1;
    stage.update(take, probes.field, f, codes, undefined, {
      travel,
      lift: y,
      side: x,
      bend,
      load,
      wire,
      returning,
      turn,
      station,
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
      (returning ? returnLabel || "Return" : load > 0 ? "Contact" : i / 8 >= elapsed ? "Released" : "Approach") +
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
  c.save();
  // The solved axle is below the underside of the leaf. Rotate the
  // section in the same local frame as the contact law.
  const axis = Y(anchor - thickness - rise);
  c.translate(cx, axis);
  c.rotate(-angle);
  c.translate(-cx, -axis);
  const timber = c.createLinearGradient(X(-1.25), 0, X(0), 0);
  if (isMetal(take)) {
    timber.addColorStop(0, "#744310");
    timber.addColorStop(0.18, "#c28629");
    timber.addColorStop(0.33, "#fff3af");
    timber.addColorStop(0.49, "#e0a644");
    timber.addColorStop(0.81, "#976120");
    timber.addColorStop(1, "#fcd880");
  } else {
    timber.addColorStop(0, "#49251b");
    timber.addColorStop(0.13, "#c1804b");
    timber.addColorStop(0.44, "#864328");
    timber.addColorStop(0.58, "#ac6236");
    timber.addColorStop(0.95, "#dfaf7c");
  }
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
  if (!returning || take.action) {
    const run = load ? length - (0.6 * bend * bend) / station : length;
    for (let j = 0; j <= 50; j++) {
      const u = (run * j) / 50,
        f = Math.min(1, u / station);
      const slope = (f * f * (3 - f)) / 2 + 1.5 * Math.max(0, u / station - 1);
      c.lineTo(X(u), Y(anchor - thickness / 2 - Math.sign(load) * bend * slope));
    }
    c.stroke();
  }
  c.restore();
  c.lineWidth = 1;
  c.strokeStyle = "#88e7cb88";
  c.beginPath();
  for (let j = Math.max(0, i - 64); j <= i; j++) c.lineTo(X(d + read(2, j) / 2000), Y(read(1, j) / 2000));
  c.stroke();
  // Lift is measured at the underside of the wire, as in the 3D view.
  const radius = Math.max(2, scale * wire.diameter * 500),
    centre = Y(y) - radius;
  const fil = c.createRadialGradient(
    X(a) - radius * 0.3,
    centre - radius * 0.3,
    radius * 0.02,
    X(a),
    centre,
    radius,
  );
  fil.addColorStop(0, "#fffdeb");
  fil.addColorStop(0.65, isMetal(take) ? gold : mint);
  fil.addColorStop(1, isMetal(take) ? "#9b6221" : "#1d6766");
  c.fillStyle = fil;
  c.beginPath();
  c.arc(X(a), centre, radius, 0, 2 * Math.PI);
  c.fill();
  if (load) {
    const sign = Math.sign(load), start = centre - sign * radius;
    const tip = start - load * scale * 3.6;
    c.strokeStyle = mint;
    c.lineWidth = 1.6;
    c.beginPath();
    c.moveTo(X(a), start);
    c.lineTo(X(a), tip);
    c.stroke();
    c.fillStyle = mint;
    c.beginPath();
    c.moveTo(X(a), tip - sign * 5);
    c.lineTo(X(a) - 4, tip + sign * 2);
    c.lineTo(X(a) + 4, tip + sign * 2);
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
      ? returnLabel || "Bypass · tip omitted"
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
    text(
      isMetal(take)
        ? "Foil · " + (wire.thickness * 1e6).toFixed(1) + " µm"
        : "Quill · " + (wire.thickness * 1e3).toFixed(2) + " mm",
      w * 0.25,
      18,
      gold,
      11,
    );
    text("Bend  " + (load ? bend : 0).toFixed(2) + " mm", w * 0.25, h * 0.64, gold, 11);
  }
  text("Lift  " + travel.toFixed(2) + " mm", 8, h * 0.74);
  text("Force  " + load.toFixed(3) + " N", w * 0.36, h * 0.74, gold);
  text("Slip  " + elapsed.toFixed(2) + " ms", w * 0.71, h * 0.74, mint);
  c.fillStyle = "#071519bb";
  c.fillRect(0, h * 0.78, w, h * 0.16);
  if (returning && take.action) {
    c.beginPath();
    for (let j = 0; j <= max; j++)
      c.lineTo((w*j)/max, h*(.93-.15*probes.flyback[row+j]!/30000));
    c.strokeStyle = mint;
    c.stroke();
  } else if (!returning) {
    const other = ((id ^ 1) % 192) * (take.attackRows + take.returnRows) * 5;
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
    (returning && take.action ? "Lift · swing 0–0.3 rad" :
    (returning ? "Lift 0–7 mm   ·   Work " : "0–1 N   ·   Work ") +
      (work * 1e6).toFixed(0) +
      " μJ   ·   Wire at slip " +
      (energy * 1e6).toFixed(0) +
      " μJ"),
    4,
    h - 2,
  );
}
const phraseSpan = () => Math.max(2.7, phrase.clientWidth / 108);
const phraseY = (a: Stroke, h: number) => h * (0.92 - ((a.key - 36) * 0.85) / 55);
let last = -1,
  prevWidth = 0,
  prevHeight = 0,
  prevDensity = devicePixelRatio,
  overlayKey = "";
let scheduled = false;
let live: ReturnType<typeof liveManual> | undefined;
let previous: ReturnType<typeof inspection>;
function switchManual() {
  if (concert || !take) return;
  if (live) {
    live.exit();
    live = undefined;
    pick(previous.view, previous);
    if (previous.camera) stage?.restoreCamera(previous.camera);
    // Direct links and interrupted score loads still need the recorded
    // motion. Restore the view first so it requests the right probes.
    if (!ready) void change();
  } else {
    previous = inspection();
    stop();
    renders?.pause();
    previewUntil = 0;
    // Live synthesis uses the last loaded instrument. An abandoned
    // comparison must not replace it, even if a probe failure already
    // cleared the loading flag while the comparison was in flight.
    turn++;
    if (loading) {
      loading = ready = false;
      play.disabled = true;
    }
    message.classList.remove("busy");
    message.textContent = "";
    pick("keys");
    el("stage").removeAttribute("aria-busy");
    live = liveManual(context, take, () => {
      stage?.keysChanged();
      wake();
    });
  }
  document.body.classList.toggle("playing-live", !!live);
  el("liveSwitch").setAttribute("aria-pressed", String(!!live));
  el("liveSwitch").textContent = live ? "Back to score" : "Play live";
  const url = new URL(location.href);
  if (live) url.searchParams.set("live","1");
  else url.searchParams.delete("live");
  history.replaceState(history.state,"",url);
  stage?.invalidate();
  wake();
}
function wake() {
  if (scheduled || document.hidden) return;
  scheduled = true;
  requestAnimationFrame(frame);
}
// Moving a paused player between monitors need not change its CSS size.
function watchDisplay() {
  matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener(
    "change",
    () => {
      watchDisplay();
      wake();
    },
    { once: true },
  );
}
watchDisplay();
for (const event of [
  "click",
  "input",
  "change",
  "keydown",
  "pointerup",
  "pointerdown",
  "wheel",
  "resize",
  "visibilitychange",
])
  window.addEventListener(event, wake, { capture: true, passive: true });
window.addEventListener(
  "pointermove",
  (e) => {
    if (e.buttons) wake();
  },
  { passive: true },
);
function frame() {
  scheduled = false;
  if (document.hidden) return;
  const densityChanged = devicePixelRatio !== prevDensity;
  if (densityChanged) {
    prevDensity = devicePixelRatio;
    stage?.resize();
  }
  if (live) {
    stage?.update(take, live.field, 0, codes, undefined, undefined, live.sounding, "manual",
      liveHands(live.hands, view === "keys" ? handMode : "bare"));
    if (view === "keys" && handMode !== "bare" && live.hands?.returning) wake();
    const canvas = el("model");
    if (canvas.dataset.take === take.id && canvas.dataset.view === view)
      canvas.style.visibility = "visible";
    return;
  }
  if (source || slow > 0) wake();
  if (!take) return;
  // Only the inspection controls anticipate a cued attack. The string
  // energy and Last pair label describe the instrument at this instant.
  const s = now(), i = eventAt(s);
  if (!manual && !pinned) inspectIndex = inspectionAt(s, i);
  if (!manual && sampleView()) trackSample(inspectIndex, s);
  if (ready && buffer) {
    const useSound = needsSound();
    if (!recording && useSound && !dropped) {
      if (!loading) void change(true);
      // Data arrival or render completion schedules the next paused frame.
      return;
    }
    // The pressure trace shows the samples around this instant, the spectrum
    // 1.25 s to either side. Paused, draw both again when these are there.
    const heard = !useSound || here(buffer, s + 0.2),
      spectral = view !== "spectrum" || here(buffer, s + 1.3);
    if (!source && !(heard && spectral))
      arrived(buffer, s + 1.3)?.then(() => {
        last = -1;
        wake();
      }, () => {});
    const f = Math.floor((s * take.rate + 1e-6) / 800) - 1;
    const dirty =
      densityChanged || s !== last || score.clientWidth !== prevWidth || score.clientHeight !== prevHeight;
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
      handMode,
    ].join("|");
    if (
      !el("stage").hasAttribute("aria-busy") &&
      !dirty &&
      !slow &&
      !(view === "jack" && macro) &&
      overlayKey === key
    ) {
      if (!diagram(view)) stage?.update(take, probes.field, f, codes, split, undefined, !!source, "score",
        scoreHands(take, probes, s, showingPlayer() ? handMode : "bare"));
      // Data arrival or render completion schedules the next paused frame.
      return;
    }
    overlayKey = key;
    if (dirty) {
      timeline(s, take.events[i]!);
      last = s;
      prevWidth = score.clientWidth;
      prevHeight = score.clientHeight;
    }
    const index = traceHand(Math.max(0, inspectIndex));
    updateTrail(index);
    const microView = microscope(view);
    if (view === "pair" && !counterpart) {
      el("stage").setAttribute("aria-busy", "true");
      void pairScore(take);
      return;
    }
    if (!measurements(f, showingPlayer() ? i : index) || !spectral) {
      el("stage").setAttribute("aria-busy", "true");
      // Data arrival or render completion schedules the next paused frame.
      return;
    }
    el("stage").removeAttribute("aria-busy");
    if (microView) inspect(index, s);
    if (showingPlayer() && take.articulation) paintJoin(index, s);
    const d: Readout = {
      take,
      p: probes,
      audio: buffer,
      heard,
      frame: f,
      index: showingPlayer() || pinned || microView ? index : i,
      fingers: showingPlayer(),
      s,
      view,
      layer,
      node: selected,
      rank: +rank.value,
      micro: +micro.value,
      returning,
      paths,
    };
    if (view === "release") release(detail, d);
    if (view === "sound") radiation(detail, d);
    if (view === "wire") wave(detail, d);
    if (view === "cycle") cycle(detail, d);
    if (view === "modes") {
      modes(chart, d, modeIndex);
      mode.value = String(d.node);
    }
    if (view === "touch") touches(chart, d);
    if (view === "pair" && counterpart) unison(chart, d, counterpart, partial, document.body.dataset.mic!);
    if (view === "spectrum" && (dirty || band !== Number(chart.dataset.band))) {
      spectrogram(chart, d, band);
      chart.dataset.band = String(band);
    }
    if (!diagram(view) && stage) {
      if (view === "field" || view === "air") mapCells(d, codes, split);
      else if (showingPlayer()) {
        const e = take.events[d.index]!, row = contactAt(take, probes, d.index, s);
        write("observed", (e.hand ? "Left " : "Right ") +
          ["thumb", "index", "middle", "ring", "little"][e.finger!] + " · " + note(e.key));
        write("quantity", (row?.[7] ?? 0).toFixed(2) + " N · " + ((row?.[6] ?? 0)*1000).toFixed(2) + " mm");
      }
      else {
        const n = take.wires.length,
          o = f * 2 * n,
          key = view === "bridge" && selected >= 0 ? selected : take.events[d.index]!.key;
        const j = (key - take.card.first_key) * 2;
        const energy = (k: number) => 1000 * ((probes.field[o + n + k] ?? 0) / 255) ** 2;
        const started = s >= take.events[0]!.on;
        write(
          "observed",
          started
            ? (view === "bridge" && selected >= 0 ? "Held · " : "Last pair · ") + note(key)
            : "Two 8′ registers",
        );
        write("quantity", started ? Math.round(energy(j) + energy(j + 1)) + " µJ" : "112 strings");
      }
      stage.update(take, probes.field, f, codes, split, undefined, !!source, "score",
        scoreHands(take, probes, s, showingPlayer() ? handMode : "bare"));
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
      if (
        model.dataset.take === take.id &&
        Number.isFinite(shown) &&
        shown !== f &&
        Math.abs(f - shown) < 480
      ) {
        const time = (shown + 1) / 60;
        const old = { ...d, s: time, index: pinned && !d.fingers ? index : traceHand(eventAt(time)), frame: shown, node: selected };
        if (view === "field" || view === "air") mapCells(old, codes, split);
        labels(old, stage.project, showLabels && model.style.visibility !== "hidden", shot, split);
        if (view === "field" || view === "air") mapCells(d, codes, split);
      } else labels(d, stage.project, showLabels && model.style.visibility !== "hidden", shot, split);
    }
    scopes(d);
  }
  if (slow > 0) wake();
}
function focus(i: number, destination = view) {
  if (!ready || i < 0) return;
  stop();
  move(strokeOrigin(i, destination) / take.rate);
  inspectIndex = i;
  pinned = true;
  if (view === "bridge") {
    selected = take.events[i]!.key;
    watch.value = String(selected);
  }
  wake();
}
function updateTrail(i: number) {
  if (concert) return;
  const e = take.events[i]!,
    pos = path.indexOf(view);
  const pinnedName = note(e.key) + " · " + (i + 1);
  write("holdKey", pinned ? "◆ " + pinnedName : "Trace " + note(e.key) + " →");
  write("audition", previewUntil ? "■ Stop" : "▶ Hear attack");
  write(
    "trailTitle",
    pinned
      ? (e.gesture === "descent" ? "Return bass" : e.gesture === "turn" ? "Ornament" : "Bar " + e.bar) +
          " · " +
          (e.hand ? "Left" : "Right") +
          " hand"
      : "Choose a note in the score, then follow its two strings.",
  );
  if (el("path").hidden === pinned) {
    el("path").hidden = !pinned;
    el("holdKey").setAttribute("aria-pressed", String(pinned));
  }
  if (pinned) write("pathNext", "Next · " + pathNames[(pos + 1) % path.length] + " ›");
}
function follow(i: number, v: View) {
  focus(i, v);
  if (v === "sound") paths = false;
  pick(v);
  if (v === "bridge" || v === "air" || v === "field" || v === "sound" || v === "spectrum") {
    // Let the first packet reach the support and the receiver.
    position += v === "spectrum" ? 0.145 : 0.056;
  }
  if (v === "wire" || v === "cycle") {
    manual = true;
    micro.value = "0";
    slow = -1;
  }
  last = -1;
  wake();
}
function installTrail(t: Take) {
  if (concert || !t.assets["edge-0"]) {
    for (const v of ["release", "sound"])
      el("views").querySelector<HTMLButtonElement>('[data-view="' + v + '"]')!.hidden = true;
    return;
  }
  el("trail").hidden = false;
  const passage = el<HTMLSelectElement>("passage");
  const stops: [string, number, number, View][] = [
    ["Opening · bass A", 1, 57, "release"],
    ["Lean on F♯", 1, 78, "pair"],
    ["First suspension", 6, 71, "bridge"],
    ["G octaves", 9, 43, "bridge"],
    ["Trill over D♯", 13, 68, "cycle"],
    ["Bass into the repeat", 14, 54, "keys"],
    ["Repeat · D–E–F♯", 16, 74, "keys"],
    ["The lower neighbour", 29, 70, "release"],
    ["A high reply", 31, 79, "sound"],
    ["Last roll · A5 to A4", 50, 81, "keys"],
    ["Final octave", 50, 45, "spectrum"],
  ];
  const moments = new Map<string, [number, View]>();
  for (const [title, bar, key, v] of stops) {
    const j = t.events.findIndex(
      (e) => e.playBar === bar && e.key === key && (bar !== 13 || e.gesture === "turn"),
    );
    if (j < 0 || (v === "pair" && !catalog.some((c) => c.stagger))) continue;
    moments.set(String(j), [j, v]);
    passage.add(new Option(title, String(j)));
  }
  passage.onchange = () => {
    const s = moments.get(passage.value);
    if (s && ready) follow(...s);
    passage.value = "";
  };
  el("holdKey").onclick = () => {
    if (ready) follow(currentStroke(), "release");
  };
  const advance = (n: number) => {
    if (!ready) return;
    const j = path.indexOf(view);
    follow(currentStroke(), path[j < 0 ? (n < 0 ? path.length - 1 : 0) : (j + n + path.length) % path.length]!);
  };
  el("pathBack").onclick = () => advance(-1);
  el("pathNext").onclick = () => advance(1);
  el("resumeScore").onclick = () => {
    if (!ready) return;
    if (previewUntil) {
      stop();
      previewUntil = 0;
    }
    if (view === "bridge") {
      selected = -1;
      watch.value = "-1";
    }
    pinned = manual = false;
    slow = 0;
    last = -1;
  };
  el("audition").onclick = () => {
    if (!ready) return;
    if (previewUntil) {
      stop();
      previewUntil = 0;
      focus(inspectIndex);
      return;
    }
    const i = currentStroke(),
      e = take.events[i]!;
    focus(i);
    position = Math.max(0, e.on - 0.095);
    previewUntil = Math.min(take.seconds, e.on + Math.max(1.12, Math.min(2.5, e.off - e.on + 0.23)));
    void context.resume();
    start();
  };
}
let longest = 0;
function connect(t: Take) {
  longest = t.events.reduce((length, e) => Math.max(length, e.off - e.on), 0);
  new IntersectionObserver(
    (entries) => {
      showReadings = !!entries[0]?.isIntersecting;
      if (showReadings) {
        last = -1;
        wake();
      }
    },
    { rootMargin: "180px" },
  ).observe(el("phrasing"));
  const heard = new Set<number>();
  const cue = new URLSearchParams(location.search);
  starts = [];
  for (const e of t.events) {
    if (heard.has(e.playBar)) continue;
    const k = heard.size;
    starts.push(k === 0 ? 0 : Math.max(0, e.on - 0.035));
    heard.add(e.playBar);
    const repeat = e.playBar > 39 || (e.playBar > 14 && e.playBar <= 28);
    const option = new Option("Bar " + e.bar + (repeat ? " · ii" : ""), String(k));
    bars.add(option);
    // A link uses the written bar and pass, just like the listening notes.
    // Live mode must still open without loading the recorded performance.
    if (cue.get("live") !== "1" && cue.get("bar") === String(e.bar) && repeat === (cue.get("pass") === "2"))
      position = starts[k]!;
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
  const adjustable = catalog.some((c) => c.stagger);
  installTrail(t);
  const hasGold = catalog.some((c) => c.wood === metalName);
  el("metals").hidden = el("alloyStudy").hidden = !hasGold;
  const option = new Option("14K yellow gold", "gold");
  option.hidden = true;
  option.disabled = true;
  wood.add(option);
  el("whyGold").onclick = () => openNotes(true);
  alloy.onclick = () => {
    wantsGold = !wantsGold;
    void change();
  };
  alloy.onpointerenter = alloy.onfocus = () => {
    if (!ready || smallDevice || loading) return;
    const entry = selectedEntry(!wantsGold),
      receiver = mic.value;
    void loadTake(entry)
      .then(async (target) => {
        if (loading || entry !== selectedEntry(!wantsGold) || receiver !== mic.value) return;
        const tasks: Promise<unknown>[] = [mechanics(target)];
        if (source || position > 0) tasks.push(recordingFor(target, receiver));
        stage?.prepare(target);
        await Promise.all(tasks);
      })
      .catch(() => {}); // a speculative read must not interrupt playback
  };
  if (concert) {
    for (const v of ["bridge", "cycle", "wire", "field", "air", "release", "sound"]) {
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
      "<small>02 &nbsp; THE SUSPENSION</small><strong>Where does the board move? ↗</strong>Press play and follow the strongest pattern through the suspension. The plate carries several shapes at once.",
    );
    el("experiment").hidden = true;
    for (const d of Array.from(document.querySelectorAll<HTMLElement>("#lessons details:not(#offlineBank)")).slice(0, 2))
      d.hidden = true;
    descriptions.case[1] =
      "One key raises two jacks. Compare both force peaks and the energy left ringing in each wire. Visit Pluck to watch them slip in slow motion.";
    descriptions.modes[1] =
      "The white line follows the bridge. The dot marks the last key. Mint traces the energy in one of 24 dry board patterns.";
    el("run").before(
      Object.assign(document.createElement("p"), {
        textContent:
          "Concert edition · Level quills, stereo chamber recordings at 160 kb/s. The full studio has lossless playback, three listening positions, both woods, two quill settings and eight more views.",
      }),
    );
  }
  for (const id of ["offset", "experiment"]) el(id).hidden = !adjustable;
  document.querySelector<HTMLButtonElement>("button[data-view=pair]")!.hidden = !adjustable;
  el("comparison").textContent = catalog
    .filter((c) => !c.stagger)
    .map(
      (a) =>
        a.wood +
        "  ·  " +
        a.rho.toFixed(1) +
        " kg/m³  ·  " +
        (a.el / 1e9).toFixed(2) +
        (a.wood === metalName ? " GPa isotropic  ·  " : " GPa along grain  ·  ") +
        (a.work * 1000).toFixed(2) +
        " mJ net bridge work with level quills",
    )
    .join("   /   ");
  el("pairPrev").onclick = () => {
    if (ready) focus(Math.max(0, currentStroke() - 1));
  };
  el("pairNext").onclick = () => {
    if (ready) focus(Math.min(take.events.length - 1, currentStroke() + 1));
  };
  el("pairPlay").onclick = () => {
    if (!ready) return;
    const e = take.events[currentStroke()]!;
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
    if (source) start(source);
  };
  el("loop").onclick = () => {
    loop = !loop;
    el("loop").setAttribute("aria-pressed", String(loop));
    if (source) start(source);
  };
  for (const [id, k] of [
    ["back", -1],
    ["forward", 1],
  ] as const)
    el(id).onclick = () => {
      if (sampleView()) return stepSample(k);
      if (!ready) return;
      stop();
      if (showingPlayer()) {
        const keep = pinned;
        move(position + k / 1000);
        pinned = keep;
      } else move((Math.floor(position * 60 + 1e-6) + k) / 60);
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
    if (!ready) return;
    split = split ? undefined : sectionBuffers(take.nodes.length);
    el("explain").textContent = storyFor(view);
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
      const project = stage.project;
      let best = -1,
        dist = 22 ** 2;
      for (const w of take.wires) {
        const p = project(w.x, take.card.bridge_height_m, -w.length);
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
        slow = -1;
      } else if (v === "touch" || v === "pair") {
        partial = 1;
        rank.value = "0";
        focus(i);
      } else move(t.events[i]!.on + 0.16);
      el("desk").scrollIntoView({ block: "start" });
    };
  new ResizeObserver(() => {
    wake();
    last = -1;
  }).observe(el("stage"));
  pick("case");
}
async function init() {
  catalog = JSON.parse(new TextDecoder().decode(await insist(() => bytes("catalog.json"))));
  wantsGold &&= catalog.some((c) => c.wood === metalName);
  const first = await insist(() => loadTake(selectedEntry()));
  const startLive = !concert && new URLSearchParams(location.search).get("live") === "1";
  if (!startLive) void mechanics(first);
  playAsMusic();
  context = new AudioContext({ sampleRate: first.rate, latencyHint: "interactive" });
  context.onstatechange = awaitSound;
  connect(first);
  // The instrument is playable as soon as its construction is known,
  // even if the separate score assets are still loading or unavailable.
  take = first;
  renders?.follow(take);
  for (const item of document.querySelectorAll<HTMLElement>("[data-fingers]")) item.hidden = !take.levers;
  for (const item of document.querySelectorAll<HTMLElement>("[data-spring]"))
    item.hidden = (item.dataset.spring === "sprung") !== !!take.action;
  for (const item of document.querySelectorAll<HTMLElement>("[data-arms]")) item.hidden = !take.arm;
  for (const item of document.querySelectorAll<HTMLElement>("[data-joins]")) item.hidden = !take.articulation;
  for (const item of document.querySelectorAll<HTMLElement>("[data-cam]")) item.hidden = !!take.levers;
  if (take.levers && !catalog.some(c => c.wood === "cedar-western-red") && !startLive) pick("keys");
  if (!take.levers) {
    el("views").querySelector<HTMLButtonElement>('[data-view="keys"]')!.textContent = "Keys";
    descriptions.keys[1] = "Follow the returning jacks. As each drops, its felt pad closes on the wire.";
  }
  // A sample can be pinned before the first recorded frame arrives.
  inspectIndex = inspectionAt(position);
  codes = new Int16Array(first.nodes.length);
  document.body.dataset.take = first.id;
  describe();
  if (!concert) {
    el("liveSwitch").hidden = false;
    el("liveSwitch").onclick = switchManual;
  }
  if (startLive) {
    // Start compilation and the port-table transfer before the GPU starts up.
    switchManual();
  }
  const rendering = import("./harpsichordStage")
    .then(({ createStage }) => createStage(el<HTMLCanvasElement>("model"), first, el("renderer"), wake))
    .then((s) => {
      stage = s;
      el<HTMLButtonElement>("space").disabled = false;
      if (take) stage.activate(take);
      stage.select(view);
      if (view === "case") stage.aim(shot);
      if (split) stage.open(true);
      wake();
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
  const grips = document.querySelectorAll<HTMLButtonElement>("[data-grip]");
  handView.onchange = () => {
    if (pinned && !live && +handView.value >= 0 && take.events[inspectIndex]!.hand === +handView.value) {
      // Keep the running excerpt on its own clock when looking across
      // the keyboard. Only move the pin and the camera to the other hand.
      pinned = false;
      if (previewUntil) {
        inspectIndex = traceHand(eventAt(now()));
        pinned = true;
      }
    }
    followHand();
  };
  for (const button of grips) button.onclick = () => {
    handMode = button.dataset.grip as HandMode;
    for (const b of grips) b.setAttribute("aria-pressed", String(b === button));
    stage?.invalidate();
    followHand();
  };
  el("reset").onclick = () => pick(view);
  play.onclick = toggle;
  seek.oninput = () => move(+seek.value);
  voicing.onchange = mic.onchange = () => {
    void change();
  };
  wood.onchange = () => {
    boardChoice = wood.value;
    void change();
  };
  document.addEventListener("keydown", (e) => {
    // Let Enter repeat on steppers. A toggle or playback start happens once.
    if (
      e.repeat &&
      (e.code === "Enter" || e.code === "NumpadEnter") &&
      e.target instanceof HTMLButtonElement &&
      e.target.matches("[aria-pressed], #play, #audition, #pairSwap, #pairPlay, #replay")
    ) {
      e.preventDefault();
      return;
    }
    if (live) return;
    if (
      (e.target instanceof Element && e.target.closest("button, input, select, summary, a[href], audio")) ||
      el<HTMLDialogElement>("notes").open
    )
      return;
    if (e.code === "Space") {
      e.preventDefault();
      if (!e.repeat) toggle();
    }
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      move(now() + (e.key === "ArrowLeft" ? -5 : 5));
    }
  });
  const freeze = freezeSample;
  for (const id of ["vectors", "history", "echoes", "arrows", "powerHistory", "raw", "relief"])
    el(id).onclick = () => {
      el(id).setAttribute("aria-pressed", String(!active(id)));
      if (id === "relief") {
        stage?.invalidate();
        cutawayCaption();
      }
      last = -1;
    };
  for (const id of ["directions", "reflection"])
    el(id).onclick = () => {
      paths = id === "reflection";
      pick("sound");
      if (paths && ready && !source) {
        manual = true;
        micro.value = "0";
        slow = -1;
      }
    };
  for (const [id, offset] of [
    ["touching", -1],
    ["escaped", 0],
  ] as const)
    el(id).onclick = () => {
      freeze();
      micro.value = String(slipMark(inspectIndex) + offset);
    };
  for (const [button, direction] of [
    ["previous", -1],
    ["next", 1],
  ] as const)
    el(button).onclick = () => {
      if (!ready) return;
      focus(clamp(currentStroke() + direction, take.events.length - 1));
    };
  for (const [item, step] of [
    ["tickAhead", 1],
    ["tickBack", -1],
  ] as const)
    el(item).onclick = () => stepSample(step);
  el("space").onclick = () => {
    macro = !macro;
    el("space").textContent = macro ? "2D" : "3D";
    el("space").setAttribute("aria-pressed", String(macro));
    const keep = [slow, inspectIndex] as const;
    pick("jack", inspection());
    [slow, inspectIndex] = keep;
  };
  micro.oninput = freeze;
  el("replay").onclick = () => {
    freeze();
    slow = -1;
  };
  rank.onchange = () => {
    if (view === "release" && manual) return;
    manual = false;
    slow = 0;
  };
  el("return").onclick = () => {
    returning = !returning;
    manual = false;
    slow = 0;
    micro.max = String(strokeLimit());
    el("return").setAttribute("aria-pressed", String(returning));
  };
  frame();
  if (!startLive) await change();
  await rendering;
}
function strokeLimit() {
  return view === "release" ? take.edgeRows - 1 : sampleView() ? 768
    : view === "wire" ? 32 : (returning ? take.returnRows : take.attackRows) - 1;
}
function freezeSample() {
  stop();
  inspectIndex = currentStroke();
  previewUntil = 0;
  manual = true;
  slow = 0;
  pinned = true;
  last = -1;
}
el("method").onclick = el("about").onclick = () => openNotes();
init().catch(fail);
