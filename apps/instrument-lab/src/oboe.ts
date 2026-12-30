import "./oboe.css";
// @ts-expect-error Shared post-solve autocorrelation in the Partita packer.
import { frequency } from "../tools/oboe-pitch.mjs";
import type { createOboeStage } from "./oboeStage";
import { fingerPorts, thumbRest } from "./oboeContacts";
import { contactForce } from "./windContacts";
import { playAsMusic } from "./live/liveAudio";
import { saveTransfer } from "./openPerformance";
import { createScore } from "./oboeScore";
import { tipStudy } from "./oboeTip";
import {
  capture,
  createBench,
  drawing,
  el,
  leader,
  endpoints,
  endpointReadings,
  mapTime,
  mapTop,
  rate,
  width,
  traceCount,
  stride,
  trialPlot,
  tapAt,
  performanceChart,
  gestures,
} from "./oboeLab";

type Note = [number, number, number, number, number, boolean];
// A key that travels inside one 20 ms window, and the notes on either side.
type Moment = { at: number; from: number; to: number };
type Take = {
  contacts?: number;
  breaths?: number[];
  strokes?: [quarter: number, touch: number | null, peak: number, lift: number | null][];
  gas: string; player?: string; key: string; commands: string; pages: string[][]; pitches: (number | null)[][];
  tip?: string; bore?: number[][]; joined?: boolean[]; timing?: [number, number, number][]; substitutions?: [number, number][];
  cues?: { ventBefore?: number; sharpTouch?: number; sharpMs?: number; sharpVent?: number; sharps?: number[]; windReturn?: number; trill?: number[];
    opening?: Moment; closing?: Moment };
  // A player who takes the piece at another pace ends at another second.
  seconds?: number; dances?: [string, number][];
};
type Index = {
  rate: number;
  fs: number[];
  step: number;
  seconds: number;
  notes: Note[];
  dances: [string, number][];
  geometry: { bore: number[][]; holes: number[][] };
  takes: Take[];
  studies: Take[];
  comparisons: string[];
  movingWall?: boolean;
  alloy?: { radius: number; thickness: number; young: number; poisson: number; density: number };
};
const host = window.frameElement as HTMLIFrameElement | null;
if (host && new URLSearchParams(location.search).has("embed")) {
  const main = document.querySelector("main")!;
  // The frame fits the whole recital. Measuring the stage in frame vh
  // would feed each height increase back into the next layout.
  const outer = window.parent;
  const sizeStage = () => main.style.setProperty("--oboe-viewport", outer.innerHeight + "px");
  sizeStage();
  window.addEventListener("pageshow", () => {
    sizeStage();
    outer.addEventListener("resize", sizeStage);
  });
  window.addEventListener("pagehide", () => outer.removeEventListener("resize", sizeStage));
  new ResizeObserver(() => {
    requestAnimationFrame(() => {
      host.style.height = Math.ceil(main.getBoundingClientRect().height) + "px";
    });
  }).observe(main);
}

declare const __OBOE__: Index;
const recital = __OBOE__;
const { step, takes, studies, geometry } = recital;
const lengthOf = (source: Take) => studies.includes(source) ? 4 : source.seconds ?? recital.seconds;
const dancesOf = (index: number) => takes[index]?.dances ?? recital.dances;
const play = el<HTMLButtonElement>("play"),
  seek = el<HTMLInputElement>("seek");
const venue = el<HTMLSelectElement>("room"),
  speed = el<HTMLSelectElement>("speed");
const scrub = el<HTMLInputElement>("scrub"),
  bar = el<HTMLSelectElement>("bar");
const slow = el("slow"),
  repeat = el("repeat"),
  canvas = el<HTMLCanvasElement>("oboe");
const roll = el<HTMLCanvasElement>("roll"),
  notice = el("notice"),
  loading = el("load");
const harmonic = el<HTMLSelectElement>("harmonic");
let warning = notice.textContent!;
const stamp = (t: number) => Math.floor(t / 60) + ":" + String(Math.floor(t) % 60).padStart(2, "0");
const buttons = (name: string) =>
  Array.from(document.querySelectorAll<HTMLButtonElement>("[data-" + name + "]"));
const pressed = (button: HTMLElement, yes: boolean) => button.setAttribute("aria-pressed", String(yes));
const names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B"];
const pitchName = (midi: number) => names[midi % 12] + String(Math.floor(midi / 12) - 1);
const labels: Record<string, [string, string]> = {
  whole: [
    "The player",
    "One breath feeds the reed, nine fingers and the right thumb hold the oboe. Choose Inside to see the tongue meet the reed, the lungs empty and the tendons pull while the piece plays.",
  ],
  hands: [
    "Finger pressure",
    "Follow a finger from tendon to key. The pad moves against its spring. The left thumb presses up to open the register vent.",
  ],
  lips: [
    "Embouchure",
    "The lips roll in over the teeth, and the corners draw in like a purse string to seal the cane. Watch them yield as the jaw moves. Between phrases the player can draw air in at the corners.",
  ],
  mouth: [
    "Tongue and lips",
    "Watch the tongue leave the blades. The lips keep pressing as the reed starts to vibrate. Use Inspect to step through a stroke.",
  ],
  chest: [
    "Breath",
    "The two lungs empty at different rates. Watch the diaphragm return between phrases. Choose Rib cage to see the ribs lift as the player draws breath.",
  ],
  player: [
    "Player inputs",
    "Click to seek. White markers track the simulated response. Rose marks a partly covered key. A dip below zero asks for a breath through the lip corners.",
  ],
  instrument: [
    "The instrument",
    "Drag to orbit. Open a label to explore the reed or trace the air. Select a bar below to locate an outlet. The bars follow flow from the reed end to the bell.",
  ],
  keys: [
    "Keywork",
    "Select a numbered bar to look under a cup. A press moves the pad through a smooth stroke. Some holes stay partly covered to adjust the pitch.",
  ],
  octave: [
    "Register vents",
    "The first three holes are all less than a millimetre wide. Try the experiment above to hear how opening just the third changes which wave survives.",
  ],
  reed: [
    "Between the blades",
    "Inspect a single closure. Rose marks contact. Air can still slip through at one edge even as the middle shuts. Try First E for all 24 solver steps between snapshots.",
  ],
  bore: [
    "A returning wave",
    "Slide the rose ring along the bore. Gold marks compression and teal marks rarefaction. In Inspect, the blue lines show the highest and lowest pressures in 20 ms. Where do they meet?",
  ],
  waves: [
    "Standing waves",
    "Select a time and place. Each row runs from reed to bell. Read down to follow a single point for 20 ms. Look for dark stripes where the pressure barely changes.",
  ],
  vents: [
    "Twenty-four sources",
    "Gold points out of the bore. Teal points back in. Compare the arrows at the first open hole and the bell. Select a bar for a closer look.",
  ],
  field: [
    "Direct pressure",
    "Move the ring to sample a harmonic. Gold shows compression and teal rarefaction. Peak map reveals quiet spots that persist throughout the cycle.",
  ],
};

const hasCantabile = takes[4]?.player === "cantabile";
const hasSoaked = takes[5]?.gas === "soaked";
let comparing = false;
let study = false,
  gas = hasSoaked ? 5 : hasCantabile ? 4 : 0,
  trial = 0,
  room = 4, // the hall
  seconds = lengthOf(takes[gas]!);
let view = "instrument",
  mode = "wave",
  pin = -1,
  selected = -1,
  isolate = false;
let stage: Awaited<ReturnType<typeof createOboeStage>> | undefined;
let tap = 13;
let peaks = true;
const station = el<HTMLInputElement>("station");
let context: AudioContext | undefined,
  position = 0,
  cursorTime = 0,
  token = 0,
  playing = false,
  waiting = false,
  opening = false, // the page under the cursor is on its way
  fetching = false;
let inspecting = false,
  sliceStart = 0,
  slowFrame = 0,
  looping = false,
  repeatBar = false;
let closeUp = false,
  dragging = false,
  returnTo = 0;
const take = () => (study ? studies[trial]! : takes[gas]!);
// The phrased player still uses the soaked reed and its measured inlet.
// Cantabile alone has a separate view on the warm instrument.
const variant = () => take().player === "cantabile" ? "cantabile" : take().gas;
const running = () => playing || waiting;
const cache = new Map<string, Promise<Float32Array>>();
let display: Float32Array | undefined,
  onPage = -1;
const pageAt = (t: number, length = seconds) => Math.min(Math.floor(t / step), Math.ceil(length / step) - 1);
// Preserve the original clock for the three identical-input material
// studies. A player's timing applies to the roll, staff and note seeks.
const schedules = takes.map(({ timing, substitutions }) => {
  if (!timing && !substitutions) return recital.notes;
  const adjusted = recital.notes.slice();
  for (const [i, start, duration] of timing ?? []) {
    const [, , pitch, bar, dance, joined] = recital.notes[i]!;
    adjusted[i] = [start, duration, pitch, bar, dance, joined];
  }
  for (const [i, pitch] of substitutions ?? []) {
    const [start, duration, , bar, dance, joined] = adjusted[i]!;
    adjusted[i] = [start, duration, pitch, bar, dance, joined];
  }
  return adjusted;
});
let notes = schedules[gas]!;
const ventSteps = el("ventSteps");
const ventButtons = buttons("vent-frame");
let ventFrames: number[] = [];
const trillSteps = el("trillSteps"), trillButtons = buttons("trill-step");
const trillFrames = takes[5]?.cues?.trill ?? [];
const barSchedules = schedules.map((notes, index) => notes
  .filter((n, i) => !i || n[3] !== notes[i - 1]![3] || n[4] !== notes[i - 1]![4])
  .map((n, i, starts) => {
    const [name, time] = dancesOf(index)[n[4] - 1]!;
    const first = starts[i - 1]?.[4] !== n[4];
    return { start: (first ? time : n[0]) / rate, label: n[3] ? "Bar " + n[3] : "Pickup", name };
  }));
let bars = barSchedules[gas]!;
// Two players reach the same note at different seconds. Find the same
// moment of the music on the other clock: the attack of every note and the
// start of every dance are shared, and time runs evenly between them.
const attacks = schedules.map((notes, index) => [
  ...notes.flatMap((n, i) => n[4] === notes[i - 1]?.[4] ? [n[0]] : [dancesOf(index)[n[4] - 1]![1], n[0]]),
  lengthOf(takes[index]!) * rate,
]);
function align(at: number, from: number, to: number) {
  if (schedules[from] === schedules[to] && lengthOf(takes[from]!) === lengthOf(takes[to]!)) return at;
  const a = attacks[from]!, b = attacks[to]!, frame = at * rate;
  let i = 0;
  while (i + 2 < a.length && a[i + 1]! <= frame) i++;
  const share = Math.max(0, Math.min(1, (frame - a[i]!) / (a[i + 1]! - a[i]!)));
  return Math.min(Math.round(b[i]! + share * (b[i + 1]! - b[i]!)), lengthOf(takes[to]!) * rate) / rate;
}
function barIndex(time: number, schedule = bars) {
  let i = 0;
  while (i + 1 < schedule.length && schedule[i + 1]!.start <= time + 0.000001) i++;
  return i;
}
const spoken = (t: number) => {
  if (study) return t.toFixed(1) + " seconds";
  const { name, label } = bars[barIndex(t)]!;
  return stamp(t) + ", " + name + ", " + label.toLowerCase();
};
const score = createScore(el("score"), notes, (t) => void start(t, true), (i) => take().joined?.[i]);
const bench = createBench(geometry.holes, geometry.bore.at(-1)![0]!, (k) => {
  if (view === "player" || anatomy(view)) choose(k === 23 ? "instrument" : "keys");
  pin = pin === k ? -1 : k;
  if (k === 23 && view !== "field" && view !== "bore") stage?.reset();
  paint();
});

// A lost line comes back. A take that has been replaced does not.
class Lost extends Error {}
class Replaced extends Error {}
const reason = (e: unknown) => e instanceof Error ? e.message : String(e);
const weights = new Map<string, number>();
async function unpack(hash: string) {
  // Give up on a line that says nothing for eight seconds. A slow one that
  // still delivers may take as long as it needs.
  const line = new AbortController();
  let silence = 0;
  const heard = () => {
    clearTimeout(silence);
    silence = window.setTimeout(() => line.abort(), 8000);
  };
  const parts: Uint8Array<ArrayBuffer>[] = [];
  heard();
  try {
    const response = await fetch("./" + hash + ".bin", { signal: line.signal });
    if (response.status === 404) throw new Replaced("This performance has been replaced. Reload the page to hear the new one.");
    if (!response.ok) throw Error("HTTP " + response.status);
    const reader = response.body!.getReader();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      heard();
    }
  } catch (e) {
    throw e instanceof Replaced ? e : new Lost("The performance data did not arrive");
  } finally {
    clearTimeout(silence);
  }
  const bytes = await new Blob(parts).arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest), (x) => x.toString(16).padStart(2, "0")).join("");
  if (hex !== hash) throw Error("Take verification failed");
  weights.set(hash, bytes.byteLength);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}
// The probes are identical at every seat. Share the verified request even
// if the listener switches while the first page is still in flight.
const probes = new Map<string, Promise<ArrayBuffer>>();
function loadProbes(hash: string) {
  const prior = probes.get(hash);
  if (prior) return prior;
  const request = unpack(hash).catch((e) => {
    if (probes.get(hash) === request) probes.delete(hash);
    throw e;
  });
  // Current page plus two pages of audio lookahead.
  if (probes.size >= 3) probes.delete(probes.keys().next().value!);
  probes.set(hash, request);
  return request;
}
// Lossless inverse of build-oboe's byte planes. The clock uses fixed
// offsets even on a seat change partway through the last, short page.
// The main take carries one anatomical observation per acoustic row.
// Keep it with that verified page, independent of the current camera.
const poses = new WeakMap<Float32Array, Float32Array>();
const bodyWords = 61;
async function fetchPage(hashes: string[], size: number, seat: number, contacts = 0) {
  const [fields, audio] = await Promise.all([loadProbes(hashes[0]!), unpack(hashes[seat + 1]!)]);
  if (![0, bodyWords, bodyWords + 2, bodyWords + 6].includes(contacts))
    throw Error("Unexpected contact layout");
  const values = new Float32Array(size * stride);
  const out = new Uint8Array(values.buffer);
  function write(buffer: ArrayBuffer, start: number, width: number, extra = 0) {
    const bytes = new Uint8Array(buffer);
    const n = size * (width + extra);
    if (bytes.length !== 4 * n) throw Error("Damaged performance data");
    const body = extra ? new Float32Array(size * extra) : undefined;
    const tail = body && new Uint8Array(body.buffer);
    let j = 0;
    function copy(dest: Uint8Array, a: number, count: number) {
      for (let i = a; i < a + 4 * count; i += 4, j++) {
        dest[i] = bytes[j]!;
        dest[i+1] = bytes[n+j]!;
        dest[i+2] = bytes[2*n+j]!;
        dest[i+3] = bytes[3*n+j]!;
      }
    }
    for (let s = 0; s < size; s++) {
      copy(out, 4 * (s * stride + start), width);
      if (tail) copy(tail, 4 * s * extra, extra);
    }
    if (body) {
      for (let i = 0; i < body.length; i++)
        if (!Number.isFinite(body[i])) throw Error("Invalid contact reading");
      poses.set(values, body);
    }
  }
  write(fields, 2 * rate, stride - 2 * rate, contacts * 4 * 253);
  write(audio, 0, (seat === 4 ? 2 : 1) * rate);
  // Nearly a million floats per page. Keep the integrity check in the
  // typed loop instead of invoking a callback for every sample.
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw Error("Damaged performance data");
  }
  return values;
}
const chart = performanceChart(),
  commands = new Map<string, Float64Array>();
let span = 4;
const pending = new Set<string>();
function preparePlayer() {
  const hash = take().commands,
    duration = seconds;
  if (pending.has(hash) || commands.has(hash)) return;
  pending.add(hash);
  void unpack(hash)
    .then((data) => {
      commands.set(hash, gestures(data, duration));
      if (view === "player" && take().commands === hash) paint();
    })
    .catch((e) => {
      if (view === "player" && take().commands === hash)
        notice.textContent = String(e) + " · Gesture chart unavailable. Reopen this view to retry.";
    })
    .finally(() => pending.delete(hash));
}
function load(page: number, source = take(), seat = room) {
  const hashes = source.pages[page]!;
  const hash = hashes[0]! + hashes[seat + 1]!;
  if (!cache.has(hash)) {
    if (cache.size >= 6) cache.delete(cache.keys().next().value!);
    const request = fetchPage(hashes, Math.min(step, lengthOf(source) - page * step), seat, source.contacts)
      .catch((e) => {
        if (cache.get(hash) === request) cache.delete(hash);
        throw e;
      });
    cache.set(hash, request);
  }
  return cache.get(hash)!;
}

// Each interval ties Web Audio time to source time, including a partial
// first page, a loop crossing a page boundary or an underrun. Read the
// visible field from that same interval, even at reduced playback rate.
type Segment = {
  when: number;
  until: number;
  at: number;
  end: number;
  speed: number;
  page: number;
  data: Float32Array;
  node: AudioBufferSourceNode;
};
type Choice = { index: number; seat: number; gold: boolean };
let requestedChoice: Choice | undefined, preparingChoice: Choice | undefined;
let handoff: { choice: Choice; when: number; from: number; to: number } | undefined;
const queue: Segment[] = [];
const active = new Set<AudioBufferSourceNode>();
let repeatFrom = 0,
  limit = seconds;
function now() {
  if (!playing || !queue.length) return position;
  const t = context!.currentTime;
  while (queue.length > 1 && queue[1]!.when <= t) queue.shift();
  const q = queue[0]!;
  display = q.data;
  onPage = q.page;
  if (handoff && handoff.when <= t) {
    const { choice, from, to } = handoff;
    handoff = undefined;
    repeatFrom = from;
    limit = to;
    room = choice.seat;
    comparing = choice.gold;
    if (!requestedChoice) loading.textContent = "";
    selectTake(study, choice.index);
    if (view === "player") preparePlayer();
  }
  return Math.min(q.end, q.at + Math.max(0, t - q.when) * q.speed);
}
function showPlay(busy: boolean) {
  const name = busy ? "Pause" : "Play";
  if (play.getAttribute("aria-label") === name) return;
  play.setAttribute("aria-label", name);
  play.querySelector("span")!.textContent = name;
  el("icon").setAttribute("d", busy ? "M5 4H10V20H5ZM14 4H19V20H14Z" : "M6 3L21 12L6 21Z");
}
// A live region is read out whenever it is written, also with the same words.
function say(text: string) {
  if (notice.textContent !== text) notice.textContent = text;
}
function stop() {
  position = now();
  if (requestedChoice || handoff) {
    requestedChoice = handoff = undefined;
    venue.selectedIndex = room;
    loading.textContent = "";
  }
  token++;
  playing = waiting = fetching = opening = dry = false;
  retryAt = tries = 0;
  for (const node of active) node.stop();
  active.clear();
  queue.length = 0;
  showPlay(false);
}
// Stand still here. A page or a comparison still on its way arrives first.
function pause() {
  const at = now();
  if (waiting || opening || requestedChoice || handoff || pageAt(at) !== onPage) {
    void start(at, false);
    return;
  }
  stop();
  looping = false;
  loading.textContent = "";
  paint();
}
function fail(e: unknown) {
  stop();
  // A failed seat change or seek must not relabel the last page's
  // pressures and field as belonging to the requested seat or time.
  el("console").toggleAttribute("data-loading", !display || onPage !== pageAt(position));
  say(reason(e) + (e instanceof Replaced ? "" : " · Playback stopped. Press play to retry."));
  loading.textContent = "Performance unavailable";
}
// The decoded page belongs to one seat. Repeated bars and paused/resumed
// playback can reuse its immutable PCM while each source node stays one-shot.
const buffers = new WeakMap<Float32Array, AudioBuffer>();
function audioPage(data: Float32Array, seat: number) {
  const ctx = context!,
    frames = (rate * data.length) / stride;
  let buffer = buffers.get(data);
  if (!buffer) {
    buffer = ctx.createBuffer(seat === 4 ? 2 : 1, frames, rate);
    for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
      const samples = buffer.getChannelData(ch);
      for (let s = 0; s < frames / rate; s++) {
        const src = s * stride + ch * rate;
        for (let i = 0; i < rate; i++) samples[s * rate + i] = data[src + i]! / recital.fs[seat + ch]!;
      }
    }
    buffers.set(data, buffer);
  }
  return buffer;
}
function enqueue(data: Float32Array, page: number, at: number, seat = room, to = limit, startAt?: number) {
  const ctx = context!, buffer = audioPage(data, seat);
  const node = ctx.createBufferSource();
  node.buffer = buffer;
  node.connect(ctx.destination);
  active.add(node);
  node.onended = () => {
    node.disconnect();
    active.delete(node);
  };
  const end = Math.min(to, page * step + buffer.duration);
  const ratio = Number(speed.value);
  node.playbackRate.value = ratio;
  const planned = queue.at(-1)?.until ?? 0;
  // A 1/128 s tick is exactly representable and spans 375 samples at
  // 48 kHz. Otherwise WebKit can interpolate even a whole-frame start.
  // Align only a fresh start. Rounding queued pages would open gaps.
  const clock = ctx.currentTime;
  const when = startAt ?? (planned > clock ? planned : Math.ceil((clock + 0.055) * 128) / 128);
  node.start(when, at - page * step, end - at);
  queue.push({ when, until: when + (end - at) / ratio, at, end, speed: ratio, page, data, node });
}
// A page that fails to arrive is asked for again while the queued sound plays
// on. If the queue runs dry first, the music waits here for the line.
let dry = false, cutOff = false, retryAt = 0, tries = 0;
async function ahead() {
  if (!playing) return;
  // A background tab can stop receiving animation frames while Web Audio
  // continues. Retire elapsed segments here too, or the queue fills and stalls.
  now();
  const last = queue.at(-1)!;
  if (!dry && context!.currentTime >= last.until && (repeatBar || last.end < limit)) {
    dry = true;
    loading.textContent = "Waiting for the connection…";
  }
  if (fetching || handoff || performance.now() < retryAt) return;
  const own = token;
  fetching = true;
  try {
    while (queue.length < 5 && queue.at(-1)!.until - context!.currentTime < step + 1) {
      let at = queue.at(-1)!.end;
      if (at >= limit) {
        if (!repeatBar) break;
        at = repeatFrom;
      }
      const page = pageAt(at),
        data = await load(page);
      if (own !== token) return;
      enqueue(data, page, at);
      tries = 0;
      if (dry) {
        dry = false;
        loading.textContent = requestedChoice ? "Loading comparison…" : "";
      }
    }
    fetching = false;
  } catch (e) {
    if (own !== token) return;
    // Data that is wrong three times stays wrong. Play what is here first.
    if (dry && tries >= 2 && !(e instanceof Lost)) {
      fail(e);
      return;
    }
    fetching = false;
    retryAt = performance.now() + Math.min(8000, 500 * 2 ** tries++);
  }
}
function microscope(on: boolean) {
  inspecting = on;
  el("micro").hidden = !on;
  slow.textContent = on ? "Return to performance" : "Inspect at 1/100 speed";
  pressed(slow, on);
  if (!on) {
    looping = false;
    el("questionBar").hidden = true;
  }
}
type Landmark = {
  at: number;
  view: string;
  mode: string;
  title: string;
  prompt: string;
  hole?: number;
  closest?: boolean;
};
// A bookmark selects a 20 ms observation, not a precomputed result.
// Find contact in the active take. Changing the gas can shift its phase.
function inspectMoment(mark: Landmark, data: Float32Array, page: number) {
  const second = Math.floor(mark.at);
  const tick = 15 * Math.floor((mark.at - second) * 4);
  const rows = capture(data, second - page * step, tick, 0, room).window;
  let index = traceCount / 2;
  pin = mark.hole === undefined ? -1 : mark.hole - 1;
  if (mark.closest || pin >= 0) {
    let best = Infinity;
    for (let i = 0; i < traceCount; i++) {
      const distance = mark.closest
        ? rows[i * width + 2]!
        : Math.abs(rows[i * width + 5 + pin]! - 0.5);
      if (distance < best) {
        best = distance;
        index = i;
      }
    }
  }
  freeze(index);
  el("moment").textContent = mark.title;
  el("questionText").textContent = mark.prompt;
  el("questionBar").hidden = false;
  scrub.focus({ preventScroll: true });
}
async function start(at: number, run: boolean, frame: number | Landmark = -1, animate = false) {
  now();
  const choice = requestedChoice ?? handoff?.choice;
  stop();
  if (choice) {
    // A seek, a new speed or a pause takes a comparison still on its way along.
    if (!study) at = align(at, gas, choice.index);
    room = venue.selectedIndex = choice.seat;
    comparing = choice.gold;
    onPage = -1;
    display = undefined;
    el("console").setAttribute("data-loading", "");
    selectTake(study, choice.index);
  }
  if (view === "player") preparePlayer();
  const own = token;
  position = Math.max(0, Math.min(Math.round(at * rate) / rate, seconds));
  seek.setAttribute("aria-valuetext", spoken(position));
  microscope(false);
  const i = barIndex(position);
  repeatFrom = study ? 0 : bars[i]!.start;
  limit = repeatBar && !study ? Math.min(seconds, bars[i + 1]?.start ?? seconds) : seconds;
  const page = pageAt(position);
  waiting = run;
  opening = true;
  showPlay(run);
  say(warning);
  loading.textContent = "Loading performance…";
  try {
    if (run) {
      if (!context) {
        playAsMusic();
        context = new AudioContext({ sampleRate: rate });
        // A call or another device can take the sound away.
        context.onstatechange = () => {
          if (!playing || context!.state === "running") return;
          pause();
          say("The sound was interrupted. Press play to go on.");
        };
      }
      await context.resume();
      if (own !== token) return;
    }
    const data = await load(page);
    if (own !== token) return;
    opening = false;
    display = data;
    onPage = page;
    el("console").removeAttribute("data-loading");
    loading.textContent = "";
    if (saveTransfer && !study && !warning.startsWith("Playing")) {
      // A phone hears what playing costs before it presses play. The pages
      // are nearly equal, so the first one is the measure.
      const hashes = take().pages[page]!;
      const bytes = weights.get(hashes[0]!)! + weights.get(hashes[room + 1]!)!;
      const megabytes = bytes * 60 / Math.min(step, seconds - page * step) / 1e6;
      warning = "Playing uses about " + Math.round(megabytes) + " MB a minute · " + warning;
      say(warning);
    }
    if (run && position < seconds) {
      host?.dispatchEvent(new Event("studio-play"));
      playing = true;
      waiting = false;
      enqueue(data, page, position);
      void ahead();
    } else {
      waiting = false;
      showPlay(false);
      if (typeof frame !== "number") inspectMoment(frame, data, page);
      else if (frame >= 0) freeze(frame, animate);
    }
    paint();
  } catch (e) {
    if (own === token) fail(e);
  }
}
function freeze(frame: number, animate = false) {
  // There is nothing to look into before its page is here.
  if (opening) return;
  if (requestedChoice || handoff) {
    void start(now(), false, frame, animate);
    return;
  }
  stop();
  loading.textContent = "";
  microscope(true);
  slowFrame = (frame + 240) % 240;
  looping = animate;
  sliceStart = performance.now() - slowFrame / 0.12;
  el("cycle").textContent = animate ? "Hold" : "Cycle";
  paint();
}
function toggle() {
  if (running()) pause();
  else void start(position >= seconds ? 0 : position, true);
}
const grip = el<HTMLSelectElement>("grip"), section = el("bodySection");
const strokeSteps = buttons("stroke-frame");
const anatomy = (name: string) => name === "whole" || name === "hands" || name === "mouth" || name === "lips" || name === "chest";
const bodyRow = new Float32Array(119 + bodyWords + 6);
function showAnatomy(page: Float32Array, field: number, probe: Float32Array) {
  const source = poses.get(page);
  if (!source) throw Error("Missing player observation");
  const count = take().contacts!;
  const row = source.subarray(field * count, (field + 1) * count);
  // The shared player views read 119 acoustic fields, then the nine
  // presses, tongue, jaw, lips, teeth and respiratory compartments.
  bodyRow.set(probe.subarray(0, 119));
  bodyRow.set(row, 119);
  const quarter = onPage * step * 4 + Math.floor(field / 253);
  const stroke = view === "mouth" && inspecting
    ? take().strokes?.find(s => s[0] === quarter) : undefined;
  el("tongueSteps").hidden = !stroke;
  el("findStroke").textContent = stroke ? "Next stroke" : "Inspect stroke";
  if (stroke) {
    for (const button of strokeSteps) {
      const sample = stroke[Number(button.dataset.strokeFrame)];
      if (button.dataset.strokeFrame === "2")
        button.textContent = stroke.includes(null) ? "Window peak" : "Peak";
      button.disabled = sample == null;
      pressed(button, slowFrame === sample);
      button.onclick = sample == null ? null : () => freeze(sample);
    }
    el("strokeTime").textContent = stroke[1] === null ? "Already touching at the start"
      : stroke[3] === null ? "Still touching at the end"
      : ((stroke[3] - stroke[1]) / 12).toFixed(2) + " ms in contact";
  }
  const digit = view === "hands" ? Number(grip.value) : -1;
  const port = fingerPorts[digit] ?? -1;
  const readout = el("bodyReading");
  const mm = (i: number) => (1000 * row[i]!).toFixed(2) + " mm";
  let load = 0;
  for (let i = 2; i < 45; i += 5) load += row[i]!;
  // Before a deep breath the player lets old air out through the open mouth: the same reading with the other sign.
  const breath = (row[61]! < 0 ? "Exhale " : "Inhale ") + Math.abs(row[61]! * 1000).toFixed(2) + " L/s";
  if (view === "whole") {
    readout.textContent = (row[61] ? breath : "Lungs "
      + Math.round(1e6 * (row[55]! + row[56]!)) + " mL") + " · Tongue " + (row[45]! > 0 ? contactForce(row[45]!) : "clear")
      + "\nLips " + contactForce(row[49]!) + " / " + contactForce(row[50]!) + " · Keys " + contactForce(load);
  } else if ((view === "chest" || view === "lips") && row[61]) {
    // Two corners of 12 mm by the solved height. Wider than 3 mm it is one open mouth.
    readout.textContent = breath
      + (view === "chest" ? "\nLungs " + Math.round(1e6 * (row[55]! + row[56]!)) + " mL"
        : row[62]! > 0.00301 ? "\nMouth open " + (240 * row[62]!).toFixed(2) + " cm²" : "\nLip corners " + mm(62));
  } else if (view === "chest" && count === 67 && section.getAttribute("aria-pressed") === "true") {
    readout.textContent = "Muscles " + (row[58]! / 1000).toFixed(2) + " · Recoil " + (row[65]! / 1000).toFixed(2)
      + " kPa\nFlow " + Math.round(row[64]! * 1e6) + " mL/s · Δp " + Math.round(row[66]!) + " Pa";
  } else if (view === "chest") {
    readout.textContent = "Lungs " + Math.round(1e6 * (row[55]! + row[56]!)) + " mL · Limit "
      + (row[59]! / 1000).toFixed(1) + " kPa\nDiaphragm travel " + mm(57);
  } else if (view === "lips") {
    readout.textContent = "Upper " + mm(51) + " · " + contactForce(row[49]!)
      + "\nLower " + mm(52) + " · " + contactForce(row[50]!)
      + (count === 67 ? " · Cheek " + mm(63) : "");
  } else if (view === "mouth") {
    readout.textContent = (row[45]! > 0 ? "Tongue load " + contactForce(row[45]!) : "Tongue clearance " + mm(46))
      + "\nLips " + contactForce(row[49]!) + " / " + contactForce(row[50]!);
  } else if (digit === 9) {
    const { force, depth } = thumbRest(row);
    readout.textContent = "Rest ≈ " + contactForce(force) + "\nPad compression ≈ " +
      (1000 * depth).toFixed(2) + " mm";
  } else if (digit >= 0) {
    const j = 5 * digit;
    readout.textContent = "Hole " + (port + 1) + " · Stroke " + mm(j + 1)
      + "\nContact " + contactForce(row[j + 2]!) + " · Flexor " + contactForce(row[j + 3]!);
  } else {
    readout.textContent = "Total key load " + contactForce(load);
  }
  stage?.draw(view, bodyRow.subarray(0, 119 + count), variant(), {
    port, rest: digit === 9, inside: section.getAttribute("aria-pressed") === "true",
  });
}
function choose(name: string, port = view === name ? pin : -1) {
  const body = anatomy(name);
  if (body && !take().contacts) return;
  pin = port;
  view = name;
  buttons("view").forEach((b) => pressed(b, b.dataset.view === (body ? "hands" : name)));
  buttons("body").forEach((b) => pressed(b, b.dataset.body === name));
  el("bodyTab").hidden = !take().contacts;
  el("bodyInfo").hidden = !body;
  el("keystrip").hidden = body || name === "reed" || name === "waves";
  grip.hidden = view !== "hands";
  el("findBreath").hidden = !(name === "lips" || name === "chest" || name === "whole") || !take().breaths?.length;
  el("findStroke").hidden = name !== "mouth" || !take().strokes?.length;
  section.textContent = view === "mouth" ? "Inside" : view === "lips" ? "Seal"
    : view === "chest" ? "Rib cage" : view === "whole" ? "Inside" : "Bones";
  pressed(section, false);
  const [topic, caption] = labels[name]!;
  el("topic").textContent = topic;
  el("caption").textContent = caption;
  const field = view === "field",
    flat = field || view === "waves" || view === "player";
  for (const k of ["camera", "renderer"]) el(k).hidden = flat;
  el("leaders").hidden = flat || body;
  el("tags").hidden = view !== "instrument";
  el("tip").hidden = view !== "reed";
  if (view !== "instrument") el("atReed").hidden = el("atBell").hidden = true;
  el("overlay").hidden = body || view === "waves" || view === "player" || view === "instrument";
  el("player").hidden = el("scale").hidden = view !== "player";
  if (view === "player") preparePlayer();
  el("slitView").hidden = view !== "reed";
  el("waves").hidden = view !== "waves";
  el("boreTools").hidden = view !== "bore";
  if (view === "bore") station.valueAsNumber = tap;
  el("field").hidden = el("partials").hidden = el("probe").hidden = !field;
  // WebGL recovery can replace the original WebGPU canvas.
  const surface = el("oboe");
  surface.tabIndex = flat ? -1 : 0;
  surface.parentElement!.classList.toggle("radiating", field);
  paint();
}
function scope(next: string) {
  mode = next;
  buttons("mode").forEach((b) => pressed(b, b.dataset.mode === mode));
  paint();
}
const estimates = takes.map((t, player) =>
  t.pitches.map((series) =>
    series.map((f, i) => (f === null ? null : 1200 * Math.log2(f / 440) - 100 * (schedules[player]![i]![2] - 69))),
  ),
);
let misses = estimates[gas]![room]!;
function summarize() {
  misses = estimates[gas]![room]!;
  const large = misses.filter((x) => x !== null && Math.abs(x) > 150).length;
  const unknown = misses.filter((x) => x === null).length;
  el("jump").toggleAttribute("disabled", !large);
  el("jump").hidden = study;
  el("comparison").textContent = study
    ? "Hole 3 · 0.81 mm across · 129 mm from the tip · estimates every 20 ms"
    : venue.options[room]!.text +
      " · " +
      large +
      " of " +
      misses.length +
      " mic estimates differ by over 150 cents · " +
      unknown +
      " unclear";
  el("credit").textContent = "19 Dec 2026 · fs-wind-live · 288 kHz · " + take().key.slice(0, 16);
}
// In the full score the ink only changes at note boundaries. Keep the
// moving cursor separate so a held note doesn't redraw 2,109 rectangles
// on every animation frame.
const ink = document.createElement("canvas");
let inkKey = "", inkLabel = "", inkStart = 0, inkEnd = 0;
function timeline(t: number, micLabel: string) {
  const { ctx: c, w, h } = drawing(roll);
  const span = closeUp ? Math.min(seconds, w < 490 ? 4 : 8) : seconds;
  if (!dragging) {
    const a = Math.max(0, Math.min(seconds - span, t - span / 3));
    seek.min = String(a);
    seek.max = String(a + span);
    seek.value = String(t);
    el("clock").textContent = study ? t.toFixed(2) : stamp(t);
  }
  const left = Number(seek.min),
    x = (s: number) => ((s - left) * w) / span;
  let label = "Rest";
  const dances = dancesOf(gas);
  if (study) {
    c.fillStyle = "#ffc37425";
    c.fillRect(x(1.1), 0, w / 4, h);
    for (const [i, f] of take().pitches[room]!.entries())
      if (f) {
        c.fillStyle = trial === 0 ? "#ffc374" : "#73e4cd";
        c.fillRect(x(i / 50), h - ((f - 280) * h) / 670, w / 200, 3);
      }
    const hz = take().pitches[room]![Math.round(t * 50)];
    label = hz ? "Mic " + hz.toFixed(1) + " Hz" : "No clear period";
    el("context").textContent = trial
      ? "Plugged throughout"
      : t < 1.1
        ? "Hole 3 sealed"
        : t < 2.1
          ? "Hole 3 opens"
          : "Hole 3 closes";
    trialPlot(
      studies.map((take) => take.pitches[room]!),
      trial,
      t,
    );
  } else {
    const current = barIndex(t),
      b = bars[current]!;
    const key = [roll.width, roll.height, w, h, left, gas, room, repeatBar, repeatFrom, limit].join("/");
    if (!closeUp && key === inkKey && t >= inkStart && t < inkEnd) {
      c.drawImage(ink, 0, 0, w, h);
      label = inkLabel;
    } else {
      label = drawNotes();
      if (!closeUp && w && h) {
        if (ink.width !== roll.width) ink.width = roll.width;
        if (ink.height !== roll.height) ink.height = roll.height;
        const ctx = ink.getContext("2d")!;
        ctx.clearRect(0, 0, ink.width, ink.height);
        ctx.drawImage(roll, 0, 0);
        inkKey = key;
        inkLabel = label;
      }
    }
    const d = dances.filter((d) => d[1] <= rate * t).length - 1;
    buttons("dance").forEach((btn, i) => pressed(btn, i === d));
    if (bar.selectedIndex !== current) bar.selectedIndex = current;
    el("context").textContent = b.name + (Number(speed.value) === 1 ? "" : " · speed lowers pitch");
    // The score ink and flags stay fixed through an ornament. The
    // pitch at the microphone can change many times within that note.
    if (label !== "Rest") label += " · Mic " + micLabel;
    score.draw(t);
  }
  c.fillStyle = "#ffcf8e";
  c.fillRect(Math.max(0, Math.min(w - 2, x(t))), 0, 2, h);
  el("note").textContent = label;

  function drawNotes() {
    inkKey = "";
    inkStart = 0;
    inkEnd = seconds;
    let name = "Rest";
    // Match the staff's sample clock. For example, the first A of
    // bar 47 falls just below its integer frame after a trip via seconds.
    const cursor = Math.floor(t * rate + 1e-7);
    if (repeatBar) {
      c.fillStyle = "#73e4cd30";
      c.fillRect(x(repeatFrom), 0, ((limit - repeatFrom) * w) / span, h);
    }
    for (const [i, n] of notes.entries()) {
      const [frame, len, pitch] = n;
      if (frame + len < left * rate) continue;
      if (frame > (left + span) * rate) break;
      const active = frame <= cursor && frame + len > cursor;
      if (active) {
        inkStart = frame / rate;
        inkEnd = (frame + len) / rate;
      } else if (frame > cursor) inkEnd = Math.min(inkEnd, frame / rate);
      else inkStart = (frame + len) / rate;
      const y = h - 5 - ((pitch - 60) * (h - 10)) / 33;
      c.fillStyle = active ? "#fff3d6" : frame <= cursor ? "#ffc374" : "#819b9e";
      c.fillRect(
        x(frame / rate),
        y,
        Math.max(1, (len * w) / (rate * span) - (closeUp ? 1 : 0)),
        active ? 5 : 3,
      );
      if (closeUp && (len * w) / (rate * span) > 23) {
        c.font = "10px monospace";
        c.fillText(pitchName(pitch), x(frame / rate) + 1, y > 13 ? y - 3 : y + 13);
      }
      if (Math.abs(misses[i] ?? 0) > 150) {
        c.fillStyle = "#ef8574";
        c.fillRect(x(frame / rate), h - 3, 2, 3);
      }
      if (active) name = pitchName(pitch);
    }
    for (const [, f] of dances) {
      c.fillStyle = "#678184";
      c.fillRect(x(f / rate), 0, 1, h);
    }
    return name;
  }
}
function zoomScore(on: boolean) {
  closeUp = on;
  pressed(el("focus"), on);
  el("focus").textContent = on ? "Full" : "Phrase";
  el("focus").setAttribute("aria-label", on ? "Show the full score" : "Zoom to the current phrase");
  paint();
}
let lastT = -1,
  lastSlow = -1;
const showLabels = () => view === "instrument" && pin < 0 && el("tags").getAttribute("aria-pressed") === "true";
function overlay() {
  if (!stage || view === "field" || view === "waves" || view === "player" || anatomy(view)) return;
  if (showLabels()) {
    endpoints(stage.axisPoint(0), stage.axisPoint(geometry.bore.at(-1)![0]!));
    return;
  }
  el("atReed").hidden = el("atBell").hidden = true;
  const anchor = pin >= 0 || view === "octave" || view === "keys" || view === "vents";
  leader(anchor ? stage.portPoint(selected) : undefined, selected);
}

// All three observations have the same gesture time, aperture and seat.
// Keep the comparison on a separate request so listening to Bach alone
// never pulls data from another material.
let comparison: Float32Array | undefined, requested = -1, lastCut = "";
const specimens = buttons("cut");
function comparisonAt(t: number, row: Float32Array) {
  if (!comparing || study) return;
  const page = onPage;
  const record = recital.movingWall ? 311 : 247;
  if (requested !== page) {
    comparison = undefined;
    requested = page;
    el("atelier").setAttribute("aria-busy", "true");
    el("cutFoot").textContent = "Loading the three reed traces…";
    void unpack(recital.comparisons[page]!).then((bytes) => {
      if (requested !== page) return;
      const values = new Float32Array(bytes);
      if (values.length !== Math.min(step,recital.seconds-step*page)*4*3*record)
        throw Error("Incomplete cut comparison");
      comparison = values;
      lastCut = "";
      el("atelier").removeAttribute("aria-busy");
      paint();
    }).catch(() => {
      if (requested !== page) return;
      el("atelier").removeAttribute("aria-busy");
      for (const button of specimens) {
        const canvas = button.querySelector("canvas")!;
        canvas.getContext("2d")!.clearRect(0, 0, canvas.width, canvas.height);
        button.querySelector("small")!.textContent = "Unavailable";
      }
      el("cutFoot").textContent = "Cut comparison unavailable";
    });
  }
  if (!comparison) return;
  const q = Math.floor(4 * t) - 4 * step * page;
  const station = view === "bore" || view === "waves" ? tap : 32;
  const x = stage?.rings[station]?.x;
  const elastic = recital.movingWall && x !== undefined && x >= 72 && station < 63;
  const key = [q,room,gas,inspecting ? slowFrame : -1,innerWidth,station,elastic].join("/");
  if (lastCut !== key) {
    lastCut = key;
    const data = comparison;
    specimens.forEach((button,i) => {
      const offset = record * (3*q + i);
      const {ctx:c,w,h} = drawing(button.querySelector("canvas")!);
      const y = (gap:number) => h * (.91 - gap * 1600);
      c.strokeStyle = "#f1d9ab55";
      c.beginPath();
      c.moveTo(0,y(0)); c.lineTo(w,y(0)); c.stroke();
      c.strokeStyle = i ? "#ffc164" : "#78e8d2";
      c.lineWidth = 1.3;
      c.beginPath();
      for (let j=0;j<240;j++) c.lineTo(w*j/239,y(data[offset+j]!));
      c.stroke();
      if(inspecting) {
        c.fillStyle="#fff4d0";
        c.fillRect(w*slowFrame/239,0,1,h);
      }
      const mean = data[offset+240]! * 1e6;
      const rms = data[offset+241+room]! * 1000;
      const small = button.querySelector("small")!;
      const flow = document.createElement("span"), sound = document.createElement("span");
      flow.textContent=(Math.abs(mean)<.05 ? 0 : mean).toFixed(1)+" mL/s";
      sound.textContent=rms.toFixed(rms<10 ? 2 : 0)+" mPa";
      small.replaceChildren(flow,"  ",sound);
      if (elastic) {
        const motion = document.createElement("span");
        motion.className = "movement";
        const pm = data[offset+247+station]! * 1e12;
        motion.textContent = (pm > 0 ? "+" : "") + pm.toFixed(1) + " pm";
        small.append(motion);
      }
    });
  }
  let wall = "";
  if ((gas === 2 || gas === 3) && recital.alloy && stage) {
    const {density, young, poisson} = recital.alloy;
    const ring = stage.rings[station];
    wall = " · 14K body before drilling " + (stage.blankVolume * density).toFixed(2) + " kg";
    if (ring) {
      // Static open-ended Lamé ring under the pressure at this exact tap.
      const {x, inner: r, outer: R} = ring;
      const u = row[51+station]! * r * ((R*R+r*r)/(R*R-r*r)+poisson) / young;
      wall += " · Static wall at " + Math.round(x) + " mm  " + (u*1e12).toFixed(1) + " pm";
    } else wall += " · Tap before the body";
  }
  if (elastic) wall += " · Wall at " + Math.round(x) + " mm when the window opens (+ out)";
  else if (recital.movingWall && x !== undefined) wall += " · Fixed " + (station === 63 ? "radiation plane" : "socket");
  el("cutFoot").textContent = "20 ms from "+(Math.floor(4*t)/4+.1).toFixed(3)+
    " s · centre gap, same scale · mean jet · "+(room===4 ? "left " : "")+"mic RMS"+wall;
}
// Use the continuous 20 ms intervals in Tone, including the final
// second of a short page. The aperture microscope only samples four
// such windows per second and can miss a whole turn.
let pitchPage: Float32Array | undefined, pitchBin = -1, pitchLabel = "—";
function micPitch(page: Float32Array, bin: number) {
  if (page !== pitchPage || bin !== pitchBin) {
    const start = Math.floor(bin / 50) * stride + (bin % 50) * 960;
    const hz = frequency(page.subarray(start, start + 960), { liveMic: true });
    pitchLabel = hz ? Math.round(hz) + " Hz" : "—";
    pitchPage = page;
    pitchBin = bin;
  }
  return pitchLabel;
}
function paint() {
  const time = Math.min(now(), seconds - 1 / rate);
  if (!display || pageAt(time) !== onPage) return;
  const second = Math.floor(time),
    tick = Math.floor((time - second) * 60 + 1e-8);
  const frame = capture(display, second - onPage * step, tick, inspecting ? slowFrame : -1, room);
  // A captured aperture and the nearest 60 Hz picture can straddle a
  // note. When inspecting, follow the aperture through the score as well.
  const { p } = frame,
    t = second + frame.time;
  cursorTime = inspecting ? t : time;
  const tone = bench.toneAt(display, cursorTime - onPage * step);
  const pitch = study ? "" : micPitch(display, tone.cursor);
  const stopped = !running() && !inspecting && !study && gas === 5;
  const sample = Math.round(cursorTime * rate);
  const atVent = stopped && view === "octave" && pin === 1 ? ventFrames.indexOf(sample) : -1;
  const atTrill = stopped && view === "keys" && pin === 15 ? trillFrames.indexOf(sample) : -1;
  if (atVent >= 0 || atTrill >= 0 || !ventSteps.hidden || !trillSteps.hidden) {
    ventSteps.hidden = atVent < 0;
    trillSteps.hidden = atTrill < 0;
    el("viewHint").hidden = atVent >= 0 || atTrill >= 0;
    trillButtons.forEach((button, i) => pressed(button, i === atTrill));
    if (atTrill >= 0) el("trillPitch").textContent = (frame.stereo ? "Left " : "Mic ") + pitch;
    ventButtons.forEach((button, i) => pressed(button, i === atVent));
    if (atVent >= 0) {
      // On a phone the Tone chart is below the score. Show the same
      // measured interval beside the keys, even with the stage expanded.
      const { pressure, cursor } = tone;
      el("ventLevel").textContent = (frame.stereo ? "Left " : "Mic ") + pressure[cursor]!.toFixed(2) + " mPa";
    }
  }
  if (view === "player") chart.render(commands.get(take().commands), p, cursorTime, t, seconds, span);
  else if (anatomy(view)) showAnatomy(display, frame.fieldIndex, p);
  else if (view === "bore") {
    stage?.draw(view, p, variant(), { tap, window: inspecting && peaks ? frame.window : undefined });
    el("extremes").textContent = inspecting ? "20 ms peaks" : "Inspect peaks";
    pressed(el("extremes"), inspecting && peaks);
  } else if (view !== "field" && view !== "waves") stage?.draw(view, p, variant(), { port: pin });
  comparisonAt(t, p);
  const k = bench.render(frame, mode, view, pin, Number(harmonic.value), isolate, tap, onPage * step, cursorTime);
  if (view === "instrument") {
    el("overlay").hidden = pin < 0;
    if (showLabels()) endpointReadings(frame);
  }
  if (k !== selected) {
    selected = k;
    overlay();
  }
  el("slit").textContent = Math.round(p[2]! * 1e6) + " µm";
  el("pressure").textContent = "Inlet " + (p[1]! / 1000).toFixed(2) + " kPa";
  el("flow").textContent = "Jet " + (p[3]! * 1e6).toFixed(1) + " mL/s";
  el("pads").textContent = p.subarray(5, 28).filter((v) => v >= 0.5).length + " / 23 above half lift";
  el("stamp").textContent = t.toFixed(5) + " s";
  el("slice").textContent = "Capture " + (second + Math.floor(tick / 15) * 0.25 + 0.1).toFixed(3) + " s";
  if (inspecting) {
    const next=el<HTMLButtonElement>("touch");
    const rows=frame.window;
    // Find successive positive-to-contact crossings in this capture.
    // Never invent a crossing between two noncontiguous apertures.
    let jump=-1;
    for (let j=1;j<traceCount;j++) {
      const i=(slowFrame+j)%traceCount;
      if(i && rows[(i-1)*width+116]===1 && rows[i*width+116]!<1) {jump=i;break}
    }
    next.disabled=jump<0;
    next.textContent=jump<0 ? "No new contact" : "Next contact";
    next.onclick=()=>{if(jump>=0) freeze(jump)};
    scrub.value = String(slowFrame);
    el("elapsed").textContent = (slowFrame / 12).toFixed(3) + " / 20 ms";
  }
  timeline(cursorTime, pitch);
}
function loop() {
  if (playing) {
    const t = now();
    if (!repeatBar && t >= seconds) {
      stop();
      paint();
    } else if (t !== lastT) {
      paint();
      lastT = t;
    }
  } else if (looping) {
    slowFrame = Math.floor((performance.now() - sliceStart) * 0.12) % 240;
    if (slowFrame !== lastSlow) {
      paint();
      lastSlow = slowFrame;
    }
  }
  requestAnimationFrame(loop);
}
const passageTimes: (() => void)[] = [];
function selectTake(newStudy: boolean, index: number) {
  study = newStudy;
  if (study) trial = index;
  else {
    gas = index;
    notes = schedules[gas]!;
    bars = barSchedules[gas]!;
    score.follow(notes);
    for (const show of passageTimes) show();
  }
  el("bodyTab").hidden = !take().contacts;
  if (anatomy(view) && !take().contacts) choose("instrument");
  seconds = lengthOf(take());
  el("total").textContent = study ? "4 s" : stamp(seconds);
  for (const k of ["dances", "score", "gas", "focus", "bars"]) el(k).hidden = study;
  el("studies").hidden = el("trial").hidden = !study;
  buttons("take").forEach((b, i) => pressed(b, i === trial));
  buttons("gas").forEach((b) => pressed(b, Number(b.dataset.gas) === gas));
  el("material").hidden = study || !recital.alloy;
  el("wallLaw").hidden = !recital.movingWall;
  el("rigidBore").hidden = !!recital.movingWall;
  pressed(el("material"), comparing);
  el("atelier").hidden = study || !comparing;
  specimens.forEach((b) => pressed(b, Number(b.dataset.cut)===gas));
  el("cutName").textContent = gas===3 ? "Gold foil" : gas===2 ? "14K · original cut" : "Wet cane";
  el("cutDetail").textContent = gas===3 ?
    "The thinner, flatter blades recover the cane’s mass and stiffness. Try the original cut." :
    gas===2 ? "Original breath and cut. Gold barely sounds. Keep the volume steady. Try thinner foil to hear why the cut matters." :
      "Follow the green trace through one closure. Now try the same breath with gold.";
  el("study").querySelector("small")!.textContent = study ? "The Partita" : "Try the experiment";
  el("question").textContent = study ? "Return to Bach" : "Can a pinhole raise an octave?";
  pressed(el("study"), study);
  repeat.textContent = study ? "Loop" : "Loop bar";
  summarize();
}
function alternate(newStudy: boolean, index: number, at: number, run: boolean, lens?: "keep" | Landmark) {
  const frame = lens === "keep" ? (inspecting ? slowFrame : -1) : (lens ?? -1),
    animate = lens === "keep" && looping;
  const seat = (requestedChoice ?? handoff?.choice)?.seat ?? room;
  stop();
  room = venue.selectedIndex = seat;
  onPage = -1;
  display = undefined;
  el("console").setAttribute("data-loading","");
  selectTake(newStudy, index);
  return start(at, run, frame, animate);
}

// Keep the previous seat audible and its score and probes current until the
// replacement has passed verification. A second selection can supersede the
// first during the fetch, or follow it once Web Audio has committed the cut.
function changeListening(choice: Choice) {
  const at = now();
  if (!playing) {
    room = choice.seat;
    comparing = choice.gold;
    void alternate(study, choice.index, study ? at : align(at, gas, choice.index), waiting, "keep");
    return;
  }
  say(warning);
  const target = handoff?.choice ?? { index: study ? trial : gas, seat: room, gold: comparing };
  if (choice.index === target.index && choice.seat === target.seat && choice.gold === target.gold) {
    requestedChoice = undefined;
    loading.textContent = "";
    return;
  }
  requestedChoice = choice;
  loading.textContent = "Loading comparison…";
  void switchWhenReady();
}
function splicePoint() {
  const when = Math.ceil((context!.currentTime + 0.055) * 128) / 128;
  if (!queue.length || queue[0]!.when >= when) return;
  const current = queue.find(q => q.when <= when && q.until > when);
  if (!current) return;
  const at = Math.round((current.at + (when - current.when) * current.speed) * rate) / rate;
  if (at < current.end) return { when, at };
}
async function switchWhenReady() {
  const choice = requestedChoice;
  if (!choice || handoff || preparingChoice === choice) return;
  const point = splicePoint();
  if (!point) return;
  preparingChoice = choice;
  const { index, seat } = choice;
  const source = (study ? studies : takes)[index]!, length = lengthOf(source);
  const meet = (at: number) => study ? at : align(at, gas, index);
  const page = pageAt(meet(point.at), length);
  try {
    const data = await load(page, source, seat);
    if (requestedChoice !== choice) return;
    audioPage(data, seat);
    // A slow connection can cross pages, including a loop back to the
    // preceding bar. Recompute from the audio clock, never the seek slider.
    const cut = splicePoint();
    if (!cut) return;
    const { when } = cut, at = meet(cut.at);
    if (pageAt(at, length) !== page) return;
    const schedule = study ? bars : barSchedules[index]!;
    const bar = barIndex(at, schedule);
    const from = study ? 0 : schedule[bar]!.start;
    const to = repeatBar && !study ? schedule[bar + 1]?.start ?? length : length;
    if (at >= to) return;
    // Near an edge verify the continuation too. Recheck the clock next tick
    // if that download took us past the planned start.
    const edge = Math.min(to, (page + 1) * step);
    const next = edge < to ? edge : repeatBar ? from : length;
    const following = edge - at < 1 && next < length ? await load(pageAt(next, length), source, seat) : undefined;
    if (requestedChoice !== choice) return;
    if (following) audioPage(following, seat);
    if (context!.currentTime + 0.02 >= when) return;
    const old = queue.length;
    enqueue(data, page, at, seat, to, when);
    // The first segment may last only a few samples. Put its successor
    // on the audio clock now, before the next prefetch timer can fire.
    if (following) enqueue(following, pageAt(next, length), next, seat, to);
    token++;
    fetching = false;
    requestedChoice = undefined;
    handoff = { choice, when, from, to };
    for (let i = 0; i < old; i++) {
      if (queue[i]!.until > when) queue[i]!.node.stop(when);
    }
    const first = queue.findIndex(q => q.when >= when);
    queue.splice(first, old - first);
  } catch (error) {
    if (requestedChoice !== choice) return;
    requestedChoice = undefined;
    venue.selectedIndex = room;
    loading.textContent = "";
    say(reason(error) + " · Still playing the previous selection. Try again.");
  } finally {
    if (preparingChoice === choice) preparingChoice = undefined;
  }
}
function setRepeat(on: boolean) {
  repeatBar = on;
  pressed(repeat, on);
}
function jumpBar(i: number) {
  void start(bars[Math.max(0, Math.min(bars.length - 1, i))]!.start, running());
}
function playPassage(at: number, camera: string, scopeName: string, player = gas, run = true, port = -1) {
  setRepeat(false);
  speed.value = "1";
  choose(camera, port);
  scope(scopeName);
  zoomScore(true);
  const ready = alternate(false, player, at, run);
  if (run) play.focus({ preventScroll: true });
  else {
    // The canvas is hidden while the new page is being verified.
    const own = token, from = document.activeElement;
    // Hiding the previous view can return focus to the body one frame
    // later. Respect a listener who moved to another control meanwhile.
    const obscured = from && getComputedStyle(from).visibility === "hidden";
    const focus = () => {
      if (own !== token || !display || view !== camera) return;
      if (document.activeElement !== from && !(obscured && document.activeElement === document.body)) return;
      const target = el(camera === "player" ? "player" : "oboe");
      // A verified page can arrive before the first visible 3D frame.
      if (camera !== "player" && target.dataset.ready !== camera) {
        target.parentElement!.addEventListener("oboe-frame", focus, { once: true });
      } else {
        target.focus({ preventScroll: true });
        // On short displays, include the lower traces or the key label.
        const detail = camera === "player" ? target :
          !ventSteps.hidden ? ventSteps : !trillSteps.hidden ? trillSteps : el("keystrip");
        detail.scrollIntoView({ block: "nearest" });
      }
    };
    void ready.then(focus);
  }
  el("choices").scrollIntoView({ block: "start" });
}
function init() {
  if (hasCantabile) {
    document.querySelector<HTMLButtonElement>('[data-gas="4"]')!.hidden = false;
    buttons("gas").forEach((b) => pressed(b, Number(b.dataset.gas) === gas));
    el("lineGuide").hidden = false;
    buttons("phrase").forEach((b) => {
      b.onclick = () => {
        comparing = false;
        const player = Number(b.dataset.phrase);
        playPassage(dancesOf(player)[2]![1] / rate, "reed", "tone", player);
      };
    });
    el<HTMLSelectElement>("nativeTake").add(new Option("Wet cane · Cantabile"));
    if (hasSoaked) {
      document.querySelector<HTMLButtonElement>('[data-gas="5"]')!.hidden = false;
      document.querySelector<HTMLButtonElement>('[data-phrase="5"]')!.hidden = false;
      el("soakedGuide").hidden = false;
      const listen = (note: Note, player = 5) => () => {
        comparing = false;
        buttons("span")[0]!.click();
        playPassage(note[0] / rate, "player", "tone", player);
      };
      el("heldA").onclick = listen(notes.filter(([, , m, , dance]) => m === 69 && dance === 3).at(-1)!);
      el("echo").onclick = listen(notes.find(([, , , bar, dance]) => dance === 4 && bar === 39)!);
      if (takes[5]?.timing) {
        const entrance = notes.findIndex(([, , , bar, dance]) => dance === 2 && bar === 53);
        el("breathGuide").hidden = false;
        el("opening").onclick = listen(notes[0]!);
        // The player tongues the first of these fourths and slurs the second.
        const leaps = notes.filter((n, i) =>
          n[4] === 1 && n[3] === 1 && n[2] === 81 && notes[i - 1]?.[2] === 76);
        const freezePlayer = (frame: number) => () => {
          comparing = false;
          el("scale").querySelector<HTMLButtonElement>('[data-span=".2"]')!.click();
          playPassage(frame / rate, "player", "tone", 5, false);
        };
        ["firstSlur", "secondSlur"].forEach((id, i) => {
          el(id).onclick = freezePlayer(leaps[i]![0]);
        });
        el("breathe").onclick = listen(schedules[4]![entrance]!, 4);
        el("carry").onclick = listen(schedules[5]![entrance]!);
        if (takes[5].player === "phrased") {
          const ascent = schedules[5]!.filter(n => n[4] === 1 && n[3] === 47);
          const { ventBefore, sharpTouch, windReturn } = takes[5].cues ?? {};
          if (ventBefore !== undefined) {
            // Bracket the key command on the native 60 Hz field clock.
            // The 12 kHz microscope windows miss this particular closure.
            ventFrames = ventButtons.map(b => ventBefore + Number(b.dataset.ventFrame) * (rate / 60));
            el("lastLeap").onclick = listen(ascent[0]!);
            el("followVent").onclick = () => {
              comparing = false;
              playPassage(ventFrames[0]! / rate, "octave", "tone", 5, false, 1);
            };
            ventButtons.forEach((button, i) => {
              button.onclick = () => void start(ventFrames[i]! / rate, false);
            });
            el("highAGuide").hidden = false;
          }
          const sarabande = schedules[5]!.filter(n => n[4] === 3 && n[3] === 1);
          if (sharpTouch !== undefined) {
            el("sharpMs").textContent = String(takes[5].cues?.sharpMs ?? 5);
            el("answerSharp").onclick = listen(sarabande[0]!);
            el("sharpTouch").onclick = freezePlayer(sharpTouch);
            el("sharpGuide").hidden = false;
          }
          if (trillFrames.length === 3) {
            const lead = schedules[5]!.find(n => n[4] === 3 && n[3] === 36)!;
            const focusTrill = (frame: number, run: boolean) => () => {
              comparing = false;
              playPassage(frame / rate, "keys", "tone", 5, run, 15);
            };
            el("hearTrill").onclick = focusTrill(lead[0], true);
            el("followTrill").onclick = focusTrill(trillFrames[0]!, false);
            trillButtons.forEach((button, i) => {
              button.onclick = () => void start(trillFrames[i]! / rate, false);
            });
            el("trillGuide").hidden = false;
          }
          el("phrasing").hidden = false;
          el("cadence").onclick = listen(notes.find((n) => n[4] === 1 && n[3] === 20)!);
          el("turn").onclick = listen(notes.find((n) => n[4] === 3 && n[3] === 33)!);
          if (takes[5].substitutions) {
            el("registers").hidden = false;
            // Read both instants on the oboe clock, even when the visitor
            // comes from a different player, a loop or the vent experiment.
            const corrente = schedules[5]!.filter(n => n[4] === 2);
            const sharpVent = takes[5].cues?.sharpVent ?? 2;
            el("sharpVent").textContent = String(sharpVent + 1);
            const octaveCue = (note: Note, play: boolean, still?: number) => () => {
              comparing = false;
              const frame = still ?? note[0] + (play ? 0 : Math.floor(note[1] / 2));
              playPassage(frame / rate, "octave", "tone", 5, play, sharpVent);
              stage?.reset();
            };
            el("octaves").onclick = octaveCue(corrente.find(n => n[3] === 14)!, true);
            el("upperSharp").onclick = octaveCue(corrente.find(n => n[3] === 15 && n[2] === 80)!, false, takes[5].cues?.sharps?.[0]);
            el("lowerSharp").onclick = octaveCue(corrente.find(n => n[3] === 15 && n[2] === 68)!, false, takes[5].cues?.sharps?.[1]);
            // Only offer the comparison on a reading that carries the first
            // descent through F. It may tongue the second one's F.
            const line = schedules[5]!;
            const falls = line.filter(([,, pitch, bar, dance], i) =>
              dance === 2 && (bar === 34 || bar === 41) && pitch === 65 &&
              line[i - 1]?.[2] === 67);
            const slurred = falls.map(fall => takes[5]!.joined?.[line.indexOf(fall)]);
            if (falls.length === 2 && slurred[0] && windReturn !== undefined) {
              const [start, length] = falls[0]!;
              const pickup = corrente.find(n => n[3] === 35)!;
              el("breathGap").textContent = Math.round((pickup[0] - start - length) * 1000 / rate) + " ms";
              el("secondFall").textContent = slurred[1] ? "" : ", where the tongue strikes F,";
              el("fallRest").onclick = listen(corrente.find(n => n[3] === 34)!);
              el("fallLeap").onclick = listen(corrente.find(n => n[3] === 40)!);
              // Fit the approach, tongue hold and release in the 200 ms window.
              el("windReturn").onclick = freezePlayer(windReturn);
              // First field frame of the note strictly after the tongue command ends, which
              // on a low key can be a few ms after the beat.
              const tick = rate / 60, freed = windReturn + 0.055 * rate;
              el("windRelease").onclick = freezePlayer((Math.floor(Math.max(pickup[0], freed) / tick) + 1) * tick);
              el("twoFalls").hidden = false;
            }
            el("bassLine").onclick = listen(line.find((n) => n[4] === 4 && n[3] === 48)!);
            const freezeBass = (bar: number, pitch: number) => () => {
              const [start, length] = line.find(n => n[4] === 4 && n[3] === bar && n[2] === pitch)!;
              comparing = false;
              playPassage((start + Math.floor(length / 2)) / rate, "keys", "tone", 5, false, 18);
              stage?.reset();
            };
            el("bassD").onclick = freezeBass(48, 62);
            el("bassC").onclick = freezeBass(50, 60);
            el("brokenChords").onclick = listen(notes.find((n) => n[4] === 4 && n[3] === 7)!);
          }
        }
        el("reply").onclick = listen(notes.find(([, , , bar, dance]) => dance === 3 && bar === 31)!);
      }
      el<HTMLSelectElement>("nativeTake").add(new Option("Soaked reed"));
    }
  }
  if (takes.every((take) => take.tip)) {
    tipStudy(takes.map((take) => take.tip!), unpack, () => {
      pause();
      return gas;
    });
  }
  const metal = el("material");
  metal.hidden = !recital.alloy;
  el("goldMethod").hidden = !recital.alloy;
  // The experiment always uses the original warm player's controls,
  // including when it was opened from another reed or performance.
  // Keep that control distinct from the take to restore on exit.
  let beforeGold = gas;
  function material(index:number, show:boolean) {
    now();
    if (show && !comparing) {
      beforeGold = gas;
      const source = document.querySelector<HTMLButtonElement>(`[data-gas="${gas}"]`)!;
      el("leaveGold").textContent = "Return to " + source.textContent;
    }
    changeListening({ index, seat: venue.selectedIndex, gold: show });
  }
  metal.onclick = () => {
    const open = requestedChoice?.gold ?? handoff?.choice.gold ?? comparing;
    material(open ? beforeGold : 2, !open);
  };
  specimens.forEach((b)=>b.onclick=()=>material(Number(b.dataset.cut),true));
  el("leaveGold").onclick=()=>material(beforeGold,false);
  el("listenGold").onclick=()=>{
    setRepeat(false);
    choose("reed");
    scope("wave");
    void start(.6, false, 120);
  };
  el("total").textContent = stamp(seconds);
  for (const b of bars) {
    const group = bar.lastElementChild as HTMLOptGroupElement | null;
    const g = group?.label === b.name ? group : document.createElement("optgroup");
    if (g !== group) {
      g.label = b.name;
      bar.append(g);
    }
    g.append(new Option(b.label));
  }
  for (let i = 1; i <= 6; i++)
    harmonic.append(new Option(i === 1 ? "Fundamental" : "Harmonic " + i, String(i)));
  harmonic.onchange = paint;
  station.oninput = () => {
    tap = station.valueAsNumber;
    scope("wave");
  };
  el("extremes").onclick = () => {
    if (!inspecting) {
      peaks = true;
      slow.click();
    } else {
      peaks = !peaks;
      paint();
    }
  };
  el("tags").onclick = () => {
    const b = el("tags");
    pressed(b, b.getAttribute("aria-pressed") !== "true");
    overlay();
    paint();
  };
  el("atReed").onclick = () => choose("reed");
  el("atBell").onclick = () => choose("vents");
  const field = el("field");
  const move = (e: PointerEvent) => {
    bench.locate(e.offsetX / field.clientWidth, e.offsetY / field.clientHeight);
    paint();
  };
  field.onpointerdown = (e) => {
    field.setPointerCapture(e.pointerId);
    move(e);
  };
  field.onpointermove = (e) => {
    if (field.hasPointerCapture(e.pointerId)) move(e);
  };
  field.onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) {
      e.preventDefault();
      bench.nudge(e.key);
      paint();
    }
  };
  el("amplitude").onclick = () => {
    const b = el("amplitude");
    pressed(b, b.getAttribute("aria-pressed") !== "true");
    paint();
  };
  el("solo").onclick = () => {
    isolate = !isolate;
    pressed(el("solo"), isolate);
    paint();
  };
  el("prev").onclick = () => jumpBar(barIndex(now()) - 1);
  el("next").onclick = () => jumpBar(barIndex(now()) + 1);
  bar.onchange = () => jumpBar(bar.selectedIndex);
  repeat.onclick = () => {
    setRepeat(!repeatBar);
    if (running()) void start(now(), true);
    else {
      const i = barIndex(position);
      repeatFrom = study ? 0 : bars[i]!.start;
      limit = study ? 4 : (bars[i + 1]?.start ?? seconds);
      paint();
    }
  };
  speed.onchange = () => {
    if (running()) void start(now(), true);
    else paint();
  };
  el("focus").onclick = () => zoomScore(!closeUp);
  el("study").onclick = () => {
    setRepeat(false);
    if (!study) {
      returnTo = now();
      // The experiment moves hole 3 even if the listener was inspecting
      // the high A on hole 2 in the same camera view.
      choose("octave", -1);
      scope("wave");
      alternate(true, 0, 0, true);
    } else {
      choose("instrument");
      alternate(false, gas, returnTo, false);
    }
  };
  buttons("take").forEach(
    (b, i) => (b.onclick = () => alternate(true, i, inspecting ? position : 0, !inspecting, "keep")),
  );
  for (const [id, t] of [
    ["freeze", 2.11],
    ["recover", 2.36],
  ] as const) {
    el(id).onclick = () => {
      choose("octave", -1);
      void start(t, false, 120);
    };
  }
  el("chart").onclick = (e) => void start((e.offsetX / el("chart").clientWidth) * 4, running());
  buttons("span").forEach(
    (b) =>
      (b.onclick = () => {
        span = Number(b.dataset.span);
        buttons("span").forEach((btn) => pressed(btn, b === btn));
        paint();
      }),
  );
  el("player").onclick = (e) => void start(chart.timeAt(e.offsetX), running());
  el("player").onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      void start(now() + ((e.key === "ArrowRight" ? 1 : -1) * span) / 40, running());
    }
  };
  el("waves").onclick = (e) => {
    const point = tapAt(e.offsetX, e.offsetY);
    tap = point.tap;
    scope("wave");
    freeze(point.frame);
  };
  el("waves").onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      tap = Math.min(63, Math.max(0, tap + (e.key === "ArrowLeft" ? -1 : 1)));
      paint();
    }
  };
  const plot = el("plot");
  plot.onclick = (e) => {
    const x = Math.min(0.999, Math.max(0, e.offsetX / plot.clientWidth));
    if (mode === "tone" && display && onPage >= 0) {
      const count = (display.length / stride) * 50;
      void start(onPage * step + (Math.round(x * (count - 1)) + 0.5) / 50, false);
    } else if (mode === "spectrum") {
      if (e.offsetY >= mapTop(plot.clientHeight) && display && onPage >= 0) {
        const duration = display.length / stride;
        void start(
          onPage * step + Math.min(duration - 1 / rate, mapTime(e.offsetX, plot.clientWidth) * duration),
          false,
        );
        return;
      }
      const t = Math.min(seconds - 1 / rate, now());
      const f0 = display && capture(display, Math.floor(t) % step, Math.floor((t % 1) * 60), 0, room).q[0];
      if (!f0) return;
      harmonic.value = String(
        Math.min(
          6,
          Math.max(1, Math.round((((x * plot.clientWidth - 37) / (plot.clientWidth - 45)) * 8000) / f0)),
        ),
      );
      choose("field");
    } else if (mode === "loop") {
      if (inspecting) freeze(slowFrame, !looping);
      else slow.click();
    } else if (mode === "work") {
      void start(Math.floor(now() * 4) / 4 + x * 0.25, false);
    } else freeze(Math.floor(x * 240));
  };
  plot.onkeydown = (e) => {
    if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
      e.preventDefault();
      if (mode === "tone") {
        const centre = (Math.floor(cursorTime * 50 + 1e-8) + 0.5) / 50;
        void start(Math.max(0.01, Math.min(seconds - 0.01, centre + (e.key === "ArrowRight" ? 0.02 : -0.02))), false);
        return;
      }
      freeze(slowFrame + (e.key === "ArrowRight" ? 1 : -1));
    }
  };
  // Seconds here are on the clock of the first take.
  const { dances } = recital;
  const passages: [string, string, number, number, string, string, string, Landmark][] = [
    [
      "I",
      "First breath",
      0,
      9,
      "reed",
      "wave",
      "The long first E gives the reed time to settle. Inspect the pressure under the two blades.",
      {
        at: 0.6, view: "reed", mode: "force", closest: true,
        title: "Where the blades come closest",
        prompt: "At the narrowest gap, how much of the slit still passes air? Step back a frame and compare the contact force.",
      },
    ],
    [
      "I",
      "Up to high A",
      171,
      185,
      "player",
      "force",
      "Follow the climb to bar 47. The lips take in more reed, shortening its vibrating span. On Soaked reed, listen for one last swell.",
      {
        at: 175.85, view: "player", mode: "wave",
        title: "High A",
        prompt: "Find the peak in lip support. Count complete cycles in 20 ms of inlet pressure and multiply by 50 to estimate the pitch in Hz.",
      },
    ],
    [
      "II",
      "The rising scale",
      dances[1]![1] / rate,
      213,
      "vents",
      "wave",
      "Track the strongest outlet. As the fingerwork climbs, does the bell still do most of the work?",
      {
        at: 183.1, view: "vents", mode: "wave", hole: 6,
        title: "A key opening",
        prompt: "Hole 6 is halfway open. Press Cycle and watch the flow reverse several times while the pad rises just once.",
      },
    ],
    [
      "III",
      "Weight on beat two",
      dances[2]![1] / rate,
      362,
      "reed",
      "work",
      "Follow the opening phrase. Watch how the air powers the blades as a long note blooms.",
      {
        at: 313.35, view: "reed", mode: "loop", closest: true,
        title: "Inside the long F",
        prompt: "Follow the gold path into contact. Step through the turn. When does the air start taking energy back from the blades?",
      },
    ],
    [
      "IV",
      "Off the beat",
      dances[3]![1] / rate,
      537,
      "keys",
      "wave",
      "The pickup starts between beats. Compare the short tongue strokes and the motion of the pads.",
      {
        at: 469.85, view: "octave", mode: "wave", hole: 3,
        title: "A vent closing",
        prompt: "Watch hole 3 shut on the descent from E to F below it. Step to the end of the flow trace. Does the microphone fall silent too?",
      },
    ],
    [
      "IV",
      "After the last A",
      549,
      619,
      "field",
      "spectrum",
      "Switch between rooms. The air in the bore goes still before the last reflections die away.",
      {
        at: 553.6, view: "waves", mode: "wave",
        title: "The room alone",
        prompt: "Compare Over the keys with Direct. These two microphones occupy the same spot. Only one receives the last echoes.",
      },
    ],
  ];
  for (const [id, title, at, source, camera, scopeName, story, mark] of passages) {
    if (at >= seconds) continue;
    const row = document.createElement("article");
    const movement = document.createElement("div");
    movement.className = "kicker";
    movement.textContent = id + " · " + dances[["I", "II", "III", "IV"].indexOf(id)]![0];
    const heading = document.createElement("h3");
    heading.textContent = title;
    const description = document.createElement("p");
    description.textContent = story;
    const actions = document.createElement("div");
    actions.className = "line";
    row.append(movement, heading, description, actions);
    const listen = document.createElement("button"),
      reference = document.createElement("a");
    const show = () => { listen.textContent = "▶ " + stamp(align(at, 0, gas)); };
    passageTimes.push(show);
    show();
    listen.setAttribute("aria-label", "Play " + title);
    listen.onclick = () => playPassage(align(at, 0, gas), camera, scopeName);
    reference.href = "https://www.youtube.com/watch?v=yBP2V7-Uuw8&t=" + source + "s";
    reference.textContent = "Park " + stamp(source) + " ↗";
    reference.setAttribute("aria-label", "Open Park’s performance of " + title);
    reference.target = "_blank";
    reference.rel = "noopener noreferrer";
    actions.append(listen, reference);
    if (mark.at < seconds) {
      const inspect = document.createElement("button");
      inspect.className = "landmark";
      inspect.textContent = "Inspect · " + mark.title;
      inspect.onclick = () => {
        setRepeat(false);
        pin = -1;
        choose(mark.view);
        scope(mark.mode);
        stage?.reset();
        if (mark.view === "player") buttons("span")[0]!.click();
        zoomScore(true);
        // Follow the sampled key travel in this performance. A 20 ms
        // observation from the other player's clock can show a seated pad.
        const { opening, closing } = takes[gas]?.cues ?? {};
        const moment = { ...mark, at: align(mark.at, 0, gas) };
        if (mark.hole === 6 && opening) moment.at = opening.at / rate;
        if (mark.hole === 3 && closing) {
          moment.at = closing.at / rate;
          moment.prompt = `Watch hole 3 shut on the way from ${pitchName(closing.from)} to ${pitchName(closing.to)}. Does the microphone fall silent as soon as the vent closes?`;
        }
        alternate(false, gas, moment.at, false, moment);
        el("choices").scrollIntoView({ block: "start" });
      };
      row.append(inspect);
    }
    el("passages").append(row);
  }
  dances.forEach(([name], i) => {
    const b = document.createElement("button");
    b.dataset.dance = String(i);
    const number = document.createElement("i");
    number.textContent = ["I", "II", "III", "IV"][i]!;
    b.append(number, name);
    b.onclick = () => void start(dancesOf(gas)[i]![1] / rate, running());
    el("dances").append(b);
  });
  buttons("view").forEach((b) => (b.onclick = () => choose(b.dataset.view!)));
  buttons("body").forEach((b) => (b.onclick = () => choose(b.dataset.body!)));
  grip.onchange = () => paint();
  el("findBreath").onclick = () => {
    const breaths = take().breaths;
    if (!breaths?.length) return;
    const here = Math.round(now() * rate);
    const frame = breaths.find(f => f > here) ?? breaths[0]!;
    setRepeat(false);
    void start(frame / rate, false);
  };
  el("findStroke").onclick = () => {
    const strokes = take().strokes;
    if (view !== "mouth" || !strokes?.length) return;
    const here = Math.floor(now() * 4);
    const [quarter, first, peak] = strokes.find(s => s[0] > here) ?? strokes[0]!;
    setRepeat(false);
    pressed(section, true);
    scope("force");
    void start(quarter / 4 + 0.1, false, first ?? peak);
  };
  section.onclick = () => {
    pressed(section, section.getAttribute("aria-pressed") !== "true");
    paint();
  };
  buttons("mode").forEach((b) => (b.onclick = () => scope(b.dataset.mode!)));
  venue.selectedIndex = room;
  venue.onchange = () => {
    const choice = requestedChoice ?? handoff?.choice;
    changeListening({
      index: choice?.index ?? (study ? trial : gas),
      seat: venue.selectedIndex,
      gold: choice?.gold ?? comparing,
    });
  };
  buttons("gas").forEach((b) => {
    const i = Number(b.dataset.gas);
    b.onclick = () => {
      if (takes[i] && (gas !== i || comparing || requestedChoice || handoff)) material(i,false);
    };
  });
  summarize();
  el("jump").onclick = () => {
    const from = now() + 0.45,
      points = notes.filter((_, i) => Math.abs(misses[i] ?? 0) > 150);
    const target = points.find((n) => n[0] / rate > from) ?? points[0];
    setRepeat(false);
    if (target) void start(target[0] / rate - 0.4, true);
  };
  el("expand").onclick = () => {
    const wide = document.querySelector(".desk")!.classList.toggle("large");
    pressed(el("expand"), wide);
    paint();
  };
  el("in").onclick = () => stage?.zoom(1.27);
  el("out").onclick = () => stage?.zoom(1 / 1.27);
  el("reset").onclick = () => {
    pressed(el("tip"),false);
    stage?.tip(false);
    pin = -1;
    paint();
  };
  el("tip").onclick = () => {
    const on=el("tip").getAttribute("aria-pressed")!=="true";
    pressed(el("tip"),on);
    stage?.tip(on);
  };
  play.onclick = toggle;
  seek.onpointerdown = () => {
    dragging = true;
  };
  seek.onpointerup = seek.onpointercancel = () => {
    dragging = false;
  };
  seek.oninput = () => {
    dragging = true;
    el("clock").textContent = study ? seek.valueAsNumber.toFixed(2) : stamp(seek.valueAsNumber);
  };
  seek.onchange = () => {
    dragging = false;
    void start(seek.valueAsNumber, running());
  };
  seek.onfocus = () => seek.setAttribute("aria-valuetext", spoken(now()));
  // The slider's own step is a millisecond, for the pointer.
  seek.onkeydown = (e) => {
    const moves: Record<string, number> =
      { ArrowRight: 5, ArrowUp: 5, ArrowLeft: -5, ArrowDown: -5, PageUp: 30, PageDown: -30 };
    const move = moves[e.key];
    if (!move || e.altKey || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    void start(now() + (study ? move / 50 : move), running());
  };
  slow.onclick = () => {
    if (inspecting) {
      void start(position, false);
      return;
    }
    const at = now();
    if (view === "instrument") choose("reed");
    void start(!study && at < 0.5 ? 0.6 : at, false, 0, true);
  };
  el("exit").onclick = () => void start(position, false);
  el("cycle").onclick = () => freeze(slowFrame, !looping);
  el("back").onclick = () => freeze(slowFrame - 1);
  el("forward").onclick = () => freeze(slowFrame + 1);
  scrub.oninput = () => freeze(scrub.valueAsNumber);
  window.addEventListener("keydown", (e) => {
    if (
      e.code === "Space" &&
      !e.repeat &&
      !play.disabled &&
      !(
        e.target instanceof HTMLButtonElement ||
        (e.target instanceof HTMLInputElement && e.target.type !== "range") ||
        e.target instanceof HTMLSelectElement ||
        (e.target instanceof Element && e.target.closest("summary, a"))
      )
    ) {
      e.preventDefault();
      toggle();
    }
  });
  window.addEventListener("resize", paint);
  // A new caption or scale can change the plot aspect ratio without a
  // window resize. The pressure probe uses that ratio for physical distance.
  let scheduled = false;
  const resize = new ResizeObserver((entries) => {
    if (scheduled || !entries.some((e) => e.contentRect.width && e.contentRect.height)) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      paint();
    });
  });
  resize.observe(el("field"));
  resize.observe(plot);
  host?.addEventListener("studio-pause", pause);
  // The Back button can bring this page back as it was left. A download cut
  // off by leaving starts again then.
  window.addEventListener("pagehide", () => {
    cutOff = opening || !!requestedChoice || !!handoff;
    pause();
  });
  window.addEventListener("pageshow", (e) => {
    if (e.persisted && (cutOff || !display)) void start(position, false);
  });
  window.addEventListener("online", () => { retryAt = 0; });
  // If a lost WebGPU device needs a fresh WebGL canvas, keep listening on
  // the enclosing frame.
  canvas.parentElement!.addEventListener("oboe-frame", overlay);
  canvas.parentElement!.addEventListener("oboe-renderer", (e) => {
    el("renderer").textContent = (e as CustomEvent<string>).detail;
  });
  choose(view);
}
init();
// Let the transport own the clock from the first click. Warming up
// the 3D renderer must never start a second seek over a listener's cue.
void start(position, false);
play.disabled = false;
setInterval(() => {
  void ahead();
  void switchWhenReady();
}, 100);
requestAnimationFrame(loop);
Promise.all([import("./oboeStage"), import("./anatomy/valve")])
  .then(([{ createOboeStage }, { oralValve }]) =>
    createOboeStage(canvas, { ...geometry, foil: recital.alloy, soaked: takes[5]?.bore },
      takes.some((t) => t.contacts) ? oralValve : undefined))
  .then((result) => {
    stage = result;
    paint();
  })
  .catch((e) => {
    el("renderer").textContent = "3D unavailable · Check WebGPU or WebGL 2 support";
    // The gauges, sections and plots need no 3D. They wait on this flag.
    canvas.removeAttribute("aria-busy");
    warning = "3D view unavailable · " + reason(e) + " · " + warning;
    say(warning);
    paint();
  });
