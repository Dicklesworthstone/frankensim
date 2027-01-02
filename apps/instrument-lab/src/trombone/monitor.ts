import { RATE, PROBES } from "./solver.ts";
import { nameOf } from "./improvise.ts";
import { BATCH, EVERY, MS, READINGS, type Packet } from "./perform.ts";
import { clamp, positions, type Position } from "./positions.ts";
import { type Layout, type Metal, type Snapshot, type Trace } from "./take.ts";

const PAST = 4 * RATE;
const DEPTH = PAST / BATCH;
type Signal = "tip" | "body" | "field";
export type Played = Position & { pitch: string };

// Four seconds, about 27 MiB for 48 kHz valve, 12 kHz fields and 1 kHz
// body. The audio worklet stamps the two measured channels in context
// frames. "offset" puts them on the solver frame clock for this phrase.
export class Memory {
  readonly metal: Metal;
  readonly layout: Layout;
  private packets: (Packet | undefined)[] = Array(DEPTH);
  private ears = [new Float32Array(PAST), new Float32Array(PAST)];
  private arrival = 0;
  first = Infinity;
  last = 0;
  offset = 0;
  constructor(metal: Metal, layout: Layout) { this.metal = metal; this.layout = layout; }

  receive(packet: Packet) {
    this.packets[packet.start / BATCH % DEPTH] = packet;
    this.last = packet.start + BATCH;
    this.first = Math.max(Math.min(this.first, packet.start + 1), this.last - PAST + 1);
  }
  listen(start: number, ears: Float32Array[]) {
    const size = ears[0]!.length, from = start % PAST;
    for (const [i, a] of ears.entries()) {
      const b = this.ears[i]!, split = Math.min(PAST - from, size);
      b.set(a.subarray(0, split), from);
      if (split < size) b.set(a.subarray(split));
    }
    this.arrival = start + size;
  }
  keep() {
    const frozen = new Memory(this.metal, this.layout);
    frozen.packets = this.packets.slice();
    frozen.ears.forEach((a, i) => a.set(this.ears[i]!));
    frozen.first = this.first; frozen.last = this.last;
    frozen.offset = this.offset; frozen.arrival = this.arrival;
    return frozen;
  }
  microphone(time: number, length: number, ear: number, stopped: boolean) {
    const t = Math.round(time * RATE) + this.offset;
    const n = Math.round(length * RATE), cursor = stopped ? n >> 1 : n - 1;
    const end = stopped ? t : Math.min(t, this.arrival);
    if (end < 1 || end <= this.arrival - PAST) return;
    const values = new Float32Array(n), a = this.ears[ear]!;
    for (let i = 0; i < n; i++) {
      const index = end + i - cursor - 1;
      if (index >= Math.max(0, this.arrival - PAST) && index < this.arrival) values[i] = a[index % PAST]!;
    }
    return { rate: RATE, start: (end - cursor - this.offset) / RATE, cursor, values };
  }

  private get(end: number) {
    if (end < this.first || end > this.last) return;
    return this.packets[Math.floor((end - 1) / BATCH) % DEPTH];
  }
  note(end: number): Played | undefined {
    const p = this.get(end);
    if (p?.midi) {
      const stop = positions(p.midi).find(s => s.partial === p.partial)!;
      return { ...stop, pitch: nameOf(p.midi) };
    }
  }
  at(end: number, stopped: boolean, envelope: boolean): Snapshot | undefined {
    const sample = Math.round(clamp(end, this.first, this.last)), p = this.get(sample);
    if (!p) return;
    const width = this.layout.bore.length + this.layout.tract.length + this.layout.walls;
    const rates = { tip: 1, body: MS, field: EVERY };
    const cols = { tip: PROBES, body: READINGS, field: width };
    const current = (group: Signal) => {
      const step = rates[group], n = cols[group];
      const idx = Math.max(this.first + step - 1, sample - sample % step);
      const row = this.get(idx)!;
      const k = ((idx - row.start) / step - 1) * n;
      return row[group].subarray(k, k + n);
    };
    const trace = (group: Signal, j: number, duration: number): Trace => {
      const step = rates[group], rate = RATE / step;
      const n = Math.round(rate * duration), cursor = stopped ? n >> 1 : n - 1;
      const start = sample - sample % step - cursor * step;
      const values = new Float32Array(n);
      for (let i = 0; i < n;) {
        const s = start + i * step, row = this.get(s);
        if (!row) { i++; continue; }
        const data = row[group], w = cols[group];
        for (let k = ((s - row.start) / step - 1) * w + j; i < n && k < data.length; k += w) {
          values[i++] = data[k]!;
        }
      }
      return { rate, start: start / RATE, cursor, values };
    };
    const frame: Snapshot = { time: sample / RATE, detail: true, metal: this.metal, layout: this.layout,
      tip: current("tip"), body: current("body"), field: current("field"), trace };
    // For concert-speed animations, accumulate the covariance over real
    // field samples. Squaring after summing the modes keeps interference.
    if (envelope && !stopped) {
      const base = width - this.layout.walls;
      const e = new Float32Array(base + this.layout.walls * (this.layout.walls + 1) / 2);
      const n = Math.round(.052 * RATE / EVERY);
      let count = 0;
      for (let j = 0; j < n; j++) {
        const s = sample - sample % EVERY - j * EVERY;
        const data = this.get(s);
        if (!data) break;
        const a = data.field, off = ((s - data.start) / EVERY - 1) * width;
        for (let i = 0; i < base; i++) e[i] = e[i]! + a[off + i]! ** 2;
        let k = base;
        for (let i = base; i < width; i++) {
          for (let r = i; r < width; r++) {
            e[k] = e[k]! + a[off + i]! * a[off + r]!; k++;
          }
        }
        count++;
      }
      if (count) for (let i = 0; i < e.length; i++) e[i] = e[i]! / count;
      frame.energy = e;
    }
    return frame;
  }
}
