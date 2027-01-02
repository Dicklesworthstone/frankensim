// Every timestamp on the public page measures seconds from the first
// integration step, including the preparation before the initial B flat.
export type V3 = [number, number, number];
export type Station = [number, ...V3, number, number];
export type Hole = [...V3, number, number, number, number, number, number];
export type Geometry = { joints: [number, number, number, number, number, number, number];
  stations: Station[]; holes: Hole[]; oral: number[]; names: string[] };
export type Room = "seat" | "near" | "loft";
export type Body = "maple" | "gold" | "vent";
export type Note = [number, number, number, number, number];
export type Written = [ms: number, name: string, length: number, slur: boolean, tie: boolean, mark: string, dynamic: string];
type Score = { duration: number; bars: [string, number][]; notes: Note[]; part: Written[][];
  keys: Record<number, [number, number, number, number, number]> };
export type Take = { pascals: number; seconds: number; page: number; planes?: boolean;
  listen: Record<Room, { blocks: string[]; envelope: number[]; peak: number; sha: string }>;
  body: string[]; tip: string[]; onset: string[] };

declare const __K292__: { clock: Score; geometry: Geometry; takes: [Take, Take, Take]; solver: string; hall: string };
const { clock, geometry, takes, solver, hall } = __K292__;
export { clock, geometry, solver, hall };
export const versions = { maple: takes[0], gold: takes[1], vent: takes[2] };
export const duration = clock.duration / 1000;
export const rate = 48000;
export const clamp = (x: number, low = 0, high = 1) => Math.max(low, Math.min(x, high));
export const noteName = (key: number) => ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"][key % 12]! + (Math.floor(key / 12) - 1);
export const timeName = (t: number) => Math.floor(t / 60) + ":" + String(Math.floor(t) % 60).padStart(2, "0");
export const timeAt = (bar: number) => bar <= 0 ? 0 : (clock.bars[bar]?.[1] ?? clock.duration) / 1000;
function locate<T>(list: T[], at: number, when: (item: T) => number) {
  let lo = 0, hi = list.length;
  while (lo + 1 < hi) {
    const i = (lo + hi) >>> 1;
    if (when(list[i]!) <= at * 1000 + 1e-7) lo = i;
    else hi = i;
  }
  return lo;
}
export const noteAt = (s: number) => locate(clock.notes, s, n => n[0]);
export const barAt = (s: number) => locate(clock.bars, s, n => n[1]);

// Separate decoded audio and display caches. A view change can never
// invalidate, abort or reschedule an audio page.
export async function fetchBytes(hash: string, timeout = 20000) {
  const reply = await fetch("./" + hash + ".bin", { signal: AbortSignal.timeout(timeout) });
  if (!reply.ok) throw new Error("Packet returned " + reply.status);
  const bytes = await reply.arrayBuffer();
  if (window.crypto.subtle) {
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    if (Array.from(digest.slice(0, 12), v => v.toString(16).padStart(2, "0")).join("") !== hash)
      throw new Error("Damaged packet");
  }
  return bytes;
}

export class Packets<T> {
  private store = new Map<string, T>();
  private pending = new Map<string, Promise<T>>();
  constructor(private max: number, private decode: (bytes: ArrayBuffer) => Promise<T>) {}
  peek(key: string | undefined) { return key ? this.store.get(key) : undefined; }
  get(key: string): Promise<T> {
    const known = this.store.get(key);
    if (known) {
      this.store.delete(key);
      this.store.set(key, known);
      return Promise.resolve(known);
    }
    const other = this.pending.get(key);
    if (other) return other;
    const task = fetchBytes(key).then(this.decode).then(value => {
      this.store.set(key, value);
      if (this.store.size > this.max) this.store.delete(this.store.keys().next().value!);
      return value;
    }).finally(() => this.pending.delete(key));
    this.pending.set(key, task);
    return task;
  }
}

const layouts = {
  body: { stride: 259, hz: 240, span: takes[0].page, lead: 199 / rate },
  tip: { stride: 6, hz: rate, span: 0.5, lead: 0 },
  onset: { stride: 16, hz: 6 * rate, span: 0.05, lead: 0 },
} as const;
export type Track = keyof typeof layouts;
export type Row = Float32Array;

function fieldCache(track: Track) {
  const { stride, hz, span } = layouts[track];
  const count = Math.round(hz * span);
  return new Packets(track === "body" ? 5 : 6, async buffer => {
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
    const bytes = await new Response(stream).arrayBuffer();
    if (bytes.byteLength !== (count * 2 + 4) * stride) throw new Error("Incomplete " + track + " field");
    const scale = new Float32Array(bytes, 0, stride);
    const words = new Int16Array(bytes, 4 * stride);
    const low = new Uint8Array(bytes, 4 * stride, words.length);
    const high = new Int8Array(bytes, 4 * stride + words.length);
    const rows = new Float32Array(count * stride);
    for (let c = 0; c < stride; c++) {
      const s = scale[c]!;
      for (let f = 0; f < count; f++) {
        const i = c * count + f;
        const word = takes[0].planes ? (high[i]! << 8) | low[i]! : words[i]!;
        rows[f * stride + c] = word * s;
      }
    }
    return rows;
  });
}

export class Fields {
  private data = { body: fieldCache("body"), tip: fieldCache("tip"), onset: fieldCache("onset") };
  private fetching = new Set<string>();
  private failed = new Map<string, { after: number; attempts: number }>();
  constructor(private update: () => void, private error: (retrying: boolean) => void) {}
  retry() { this.failed.clear(); }
  private request(name: Track, key?: string) {
    const cache = this.data[name];
    if (!key || this.fetching.has(key) || cache.peek(key) || this.fetching.size >= 5 ||
        (this.failed.get(key)?.after ?? 0) > performance.now()) return;
    this.fetching.add(key);
    cache.get(key).then(() => { this.failed.delete(key); this.update(); }, () => {
      const attempts = (this.failed.get(key)?.attempts ?? 0) + 1;
      const delay = attempts === 1 ? 1200 : attempts === 2 ? 3600 : Infinity;
      this.failed.set(key, { after: performance.now() + delay, attempts });
      this.error(Number.isFinite(delay));
      // Even a paused, unchanging view needs a new paint to retry.
      if (Number.isFinite(delay)) window.setTimeout(this.update, delay + 50);
    }).finally(() => this.fetching.delete(key));
  }
  // The downsampled body row closes at sample 199. The six inner
  // steps of a sample appear in order, with step zero at the origin.
  row(take: Take, name: Track, t: number, prepare = false, speed = 0) {
    if (name === "onset" && t >= 1) return;
    const { span, hz, stride, lead } = layouts[name], len = Math.round(span * hz);
    const packets = take[name];
    const i = clamp(Math.floor((t - lead) * hz + 1e-6), 0, len * packets.length - 1);
    const block = Math.floor(i / len), offset = (i % len) * stride;
    const key = packets[block]!;
    const bytes = this.data[name].peek(key);
    if (prepare) {
      if (!bytes) this.request(name, key);
      if (speed && (len - i % len) / hz < speed * (name === "body" ? 2 : 0.3)) {
        this.request(name, packets[block + 1]);
      }
    }
    return bytes?.subarray(offset, offset + stride);
  }
}

export interface Frame {
  time: number;
  take: Take;
  version: Body;
  room: Room;
  fields: Pick<Fields, "row">;
  live?: { stereo: boolean; ear(sample: number): number };
  body?: Row;
  tip?: Row;
  onset?: Row;
  key: number | null;
  bar: number;
  running: boolean;
  speed: number;
}
