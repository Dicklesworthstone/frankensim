// All time references start at the first substep of the performance.
// Audio, the fast overview and the magnified solve use the same seconds.
import { clamp, mix, type Position } from "./positions.ts";
import { type Note, type Phrase } from "./score.ts";
import { RATE } from "./solver.ts";

export const SEATS = {
  stalls: "Stalls · 2.5 m", bell: "Beside the bell · 1.5 m",
  player: "Player’s ears", balcony: "Balcony · 10 m",
};
export type Seat = keyof typeof SEATS;
export type Metal = "brass" | "gold";
export type Event = Omit<Note, "phrase"> & Position & { phrase: string };
export type Recital = { notes: Event[]; phrases: Phrase[] };

export type Mode = { hz: number; loss: number; mass: number; axial: number[]; radial: number[] };
export type Skin = { points: number[]; load: number; mass: number; modes: Mode[] };
export type Horn = {
  stations: [number, number][];
  geometry: {
    railEnd: number; turn: number; rim: number; stem: number; radius: number;
    stretch: [number, number]; length: number;
  };
  wrap: {
    joint: number; bowRadius: number; grip: number; fixedBrace: number; outerRadius: number; outerGauge: number;
    braceRadius: number; braceGauge: number; stocking: number; travel: number; bellGauge: number;
    rimWire: number; tuningRadius: number; bracesFromRim: number[]; braceRod: number;
  };
  lips: { width_m: number; thickness_m: number; hinge_m: [number, number]; sag_m: number; power: number };
  grip: { wrist_m: [number, number]; projection: number; angle_rad: number };
  metals: Record<Metal, Skin>;
};
export type Beam = { f: number[]; angle: number[]; lobe: number[][] };
export type Layout = { cells?: number; bore: number[]; tract: number[]; walls: number; stride: number };
export type Take = {
  layout: Layout; card: string;
  scales: [number[], number[], number[]];
  energy?: number[];
  motion: string[]; detail: string[];
  audio: Record<Seat, { files: string[]; peak: number; envelope: string }>;
};
export type Book = {
  rate: number; block: number; detail: number; samples: number; pascals: number;
  horn: string; score: string; engine: string; beam: string;
  responses: Record<Seat, string>; takes: Record<Metal, Take>;
  room: { size: number[]; source: number[]; intake: number[]; axis: number[]; seats: Record<Seat, [number[], number[]]> };
};

// Browser-built pages embed the name of the precise book they were built for.
export async function bytes(name: string, signal?: AbortSignal) {
  const path = "./data/" + name;
  // A new content-addressed object can reach the edge slightly later
  // than its index. Recover one transient miss without an alert, while
  // keeping scrubbing able to cancel a now-obsolete request.
  const get = async (retry: boolean) => {
    if (retry) await new Promise(done => setTimeout(done, 380));
    signal?.throwIfAborted();
    return fetch(path, { signal, cache: retry ? "reload" : "default" });
  };
  const first = await get(false).catch(e => {
    if (signal?.aborted || !(e instanceof TypeError)) throw e;
    return undefined;
  });
  const response = !first || first.status === 404 || first.status >= 500 ? await get(true) : first;
  if (!response.ok) throw Error("Missing recital data (" + response.status + "). Reload this page.");
  const data = await response.arrayBuffer();
  if (crypto.subtle) {
    const sum = await crypto.subtle.digest("SHA-256", data);
    const key = Array.from(new Uint8Array(sum), b => b.toString(16).padStart(2, "0")).join("");
    if (key !== name.split(".")[0]) throw Error("This take has changed. Please reload.");
  }
  return data;
}
export const read = async (name: string) => new TextDecoder().decode(await bytes(name));
export const json = async <T>(name: string): Promise<T> => JSON.parse(await read(name));

export async function program() {
  const book = await json<Book>(import.meta.env.TROMBONE_BOOK);
  if (book.rate !== RATE) throw Error("Wrong sample rate");
  const [horn, score, beam] = await Promise.all([json<Horn>(book.horn), json<Recital>(book.score), json<Beam>(book.beam)]);
  return { book, horn, score, beam };
}
export type Program = Awaited<ReturnType<typeof program>>;

export const TIP = { bell: 0, cup: 1, mouth: 2, out: 3, gap: 4, jet: 5, swept: 6, contact: 7, forward: 8 } as const;
export const BODY = {
  left: 0, right: 1, recoil: 2, muscle: 3, descent: 4, flow: 5, inhale: 6, jaw: 7, blade: 8, press: 9, corners: 10,
  slide: 11, speed: 12, hand: 13, reaction: 14, load: 15, shoulder: 16, elbow: 17, wrist: 18, lungs: 19,
  throat: 20, gate: 21, mass: 22, spring: 23, reach: 24, half: 25, actual: 26,
  effort: 30, tongue: 31, nose: 32, goal: 33, jetW: 34, sweepW: 35, cupW: 36, closed: 37,
  // Each digit supplies normal force (N), pad compression (mm, negative if open),
  // then deep and superficial flexor tensions (N).
  palm: 38, thumb: 39, index: 43, middle: 47,
} as const;

export type Trace = { rate: number; start: number; values: Float32Array; cursor?: number };
export type Snapshot = {
  time: number; metal: Metal; detail: boolean; layout?: Layout;
  tip: Float32Array; body: Float32Array; field: Float32Array; energy?: Float32Array;
  trace(group: "tip" | "body" | "field", column: number, duration: number): Trace;
  pressureRms?(tap: number, duration: number): Trace;
};

// One independently decodable group of planar signals. Sample j belongs
// to the end of interval j, including for the spatial pressure snapshots.
type Signals = { rate: number; channels: Float32Array[] };
type Page = { start: number; tip: Signals; body: Signals; field: Signals; energy?: Signals };
type Layer = "motion" | "detail";

async function decode(book: Book, take: Take, layer: Layer, i: number, signal: AbortSignal): Promise<Page> {
  const block = layer === "detail" ? book.detail : book.block, start = block * i;
  const size = Math.min(book.samples - start * RATE, block * RATE);
  const data = await bytes(take[layer][i]!, signal);
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"));
  const words = new Int16Array(await new Response(stream).arrayBuffer());
  let p = 0;
  function unpack(scale: number[], stride: number): Signals {
    const n = Math.floor(size / stride);
    const channels = scale.map(unit => {
      const out = new Float32Array(n);
      let a = 0, b = 0;
      for (let j = 0; j < n; j++) {
        a = (a + words[p++]!) << 16 >> 16;
        b = (b + a) << 16 >> 16;
        out[j] = b * unit;
      }
      return out;
    });
    return { rate: RATE / stride, channels };
  }
  const high = layer === "detail";
  const tip = unpack(take.scales[0], high ? 1 : 8);
  const body = unpack(take.scales[1], high ? 48 : 96);
  const field = unpack(take.scales[2], high ? 4 : 192);
  const energy = !high && take.energy ? unpack(take.energy, 384) : undefined;
  if (p !== words.length) throw Error("Unexpected probe count");
  return { start, tip, body, field, energy };
}

// A small, bounded cache. A long scrub must not occupy the connection
// with pages the visitor has passed, or show an old page at the new time.
export class Pictures {
  private readonly cache = new Map<string, Page>();
  private readonly pending = new Map<string, AbortController>();
  private readonly retry = new Map<string, number>();
  private active = new Set<string>();
  private book: Book;
  private changed: () => void;
  private report: (message: string) => void;

  constructor(book: Book, changed: () => void, report: (message: string) => void) {
    this.book = book;
    this.changed = changed;
    this.report = report;
  }

  // Find the first touching sample after a free one. A search begun
  // during an impact must first see the lips separate. Scan whole
  // high-rate pages so even a contact shorter than 1/6000 s counts.
  async nextContact(metal: Metal, time: number, end: number, signal: AbortSignal) {
    const step = this.book.detail * RATE, from = Math.max(0, Math.round(time * RATE) - 1);
    let free = false;
    for (let i = Math.floor(from / step); i * step < Math.min(end * RATE, this.book.samples); i++) {
      signal.throwIfAborted();
      const page = this.cache.get(metal + "detail" + i) ??
        await decode(this.book, this.book.takes[metal], "detail", i, signal);
      const load = page.tip.channels[TIP.contact]!;
      for (let j = Math.max(from - step * i, 0); j < load.length; j++) {
        const t = (i * step + j + 1) / RATE;
        if (t > end) return;
        if (free && load[j]! > 0 && t > time) return t;
        free = load[j]! <= 0;
      }
    }
  }

  private want(metal: Metal, layer: Layer, i: number) {
    const take = this.book.takes[metal];
    if (i < 0 || i >= take[layer].length) return;
    const key = metal + layer + i;
    this.active.add(key);
    const page = this.cache.get(key);
    if (page) { this.cache.delete(key); this.cache.set(key, page); return page; }
    if (this.pending.has(key) || (this.retry.get(key) ?? 0) > performance.now()) return;
    const ctl = new AbortController();
    this.pending.set(key, ctl);
    decode(this.book, take, layer, i, ctl.signal).then(result => {
      if (ctl.signal.aborted) return;
      this.cache.set(key, result);
      this.retry.delete(key);
      while (this.cache.size > 10) this.cache.delete(this.cache.keys().next().value!);
      this.changed();
    }).catch(e => {
      if (ctl.signal.aborted) return;
      this.retry.set(key, performance.now() + 2000);
      this.report(String(e.message));
      window.setTimeout(this.changed, 2050);
    }).finally(() => { if (this.pending.get(key) === ctl) this.pending.delete(key); });
  }

  at(metal: Metal, time: number, detail: boolean, moving: boolean): Snapshot | undefined {
    this.active.clear();
    const t = clamp(time, 0, (this.book.samples - 1) / RATE);
    const ask = (layer: Layer, step: number) => {
      const i = Math.floor(t / step), local = t - i * step;
      const page = this.want(metal, layer, i);
      const before = local < .55 ? this.want(metal, layer, i - 1) : undefined;
      const after = step - local < (moving ? 1.6 : .55) ? this.want(metal, layer, i + 1) : undefined;
      return { page, before, after };
    };
    const quick = ask("motion", this.book.block);
    const fine = detail ? ask("detail", this.book.detail) : undefined;
    const { page, before, after } = fine?.page ? fine : quick;
    for (const [k, c] of this.pending) if (!this.active.has(k)) { c.abort(); this.pending.delete(k); }
    if (!page) return;
    const sample = (group: "tip" | "body" | "field" | "energy") => {
      const { channels, rate } = page[group]!;
      const u = (t - page.start) * rate - 1;
      const j = Math.floor(u + 1e-7), f = clamp(u - j);
      return Float32Array.from(channels, (x, k) => {
        const a = x[j] ?? before?.[group]?.channels[k]?.at(-1) ?? x[0]!;
        const b = x[j + 1] ?? after?.[group]?.channels[k]?.[0] ?? a;
        return group === "energy" ? mix(a * Math.abs(a), b * Math.abs(b), f) : mix(a, b, f);
      });
    };
    const trace = (group: "tip" | "body" | "field" | "energy", column: number, duration: number) => {
      const signals = page[group]!;
      const rate = signals.rate, n = Math.round(rate * duration);
      const index = Math.round((t - page.start) * rate) - 1;
      const start = index - (n >> 1);
      const values = new Float32Array(n);
      const add = (item: Page | undefined, offset: number) => {
        const x = item?.[group]?.channels[column];
        if (!x || start >= offset + x.length || start + n <= offset) return;
        const first = Math.max(0, start - offset), end = Math.min(x.length, start + n - offset);
        values.set(x.subarray(first, end), offset + first - start);
      };
      if (before) add(before, -before[group]!.channels[column]!.length);
      add(page, 0);
      add(after, signals.channels[column]!.length);
      return { start: page.start + (start + 1) / rate, rate, values };
    };
    return {
      time: t, metal, detail: !!fine?.page, tip: sample("tip"), body: sample("body"), field: sample("field"),
      energy: page.energy ? sample("energy") : undefined, trace,
      // The pressure channels of the packed moment array are already
      // square roots. Use those directly for a concert-speed time plot.
      pressureRms: page.energy ? (tap, duration) => trace("energy", tap, duration) : undefined,
    };
  }
}
