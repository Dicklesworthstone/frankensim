import { rate, versions, type Body, type Frame, type Take, type Track } from "./data";
import { detail, ears, probes, quantum, stride } from "./controls";

export type Received = {
  frame: number; data: Float32Array<ArrayBuffer>; note?: number; final: boolean; misses: number;
};

const history = 4 * rate, rows = 4096, tips = 2048;
// Sample-end blade loads in the same order as the opening loupe. The
// live solve has 48 kHz probe rows, never the recital's 288 kHz rows.
const columns = [0, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15] as const;

export class Stream {
  private pressure = new Float32Array(history);
  private mechanics = new Float32Array(rows * probes);
  private stamps = new Float64Array(rows).fill(-Infinity);
  private aperture = new Float32Array(tips * columns.length);
  private rest = new Float32Array([0, 0.0006, 0.0006, 1, 0.0006, 0, 0, 0, 0, 0, 0, 0]);
  private end = 0;
  private note?: number;
  private stopped = true;
  private resting?: Float32Array;
  stereo = false;
  readonly body: Body;
  constructor(body: Body) { this.body = body; }

  prepare(idle: Float32Array, stereo: boolean) {
    this.resting = idle;
    this.stereo = stereo;
  }

  append({ data, frame, note, final }: Received) {
    const start = frame - quantum;
    // The audio thread sleeps in rests. It can also outrun the paint
    // while a tab is hidden. Never show an old trace across either gap.
    if (start > this.end) {
      this.pressure.fill(0, this.end % history, Math.min(start - this.end + this.end % history, history));
      if (start - this.end >= history) this.pressure.fill(0);
      else if (start % history < this.end % history) this.pressure.fill(0, 0, start % history);
      for (let i = Math.max(this.end, start - tips); i < start; i++)
        this.aperture.set(this.rest, (i % tips) * columns.length);
    }
    for (let j = 0; j < quantum; j++) {
      const t = start + j, index = (t % tips) * columns.length;
      this.pressure[t % history] = data[(this.stereo ? ears + quantum : 0) + j]!;
      for (let c = 0; c < columns.length; c++)
        this.aperture[index + c] = data[detail + stride * j + columns[c]!]!;
    }
    const i = Math.floor(frame / quantum) % rows;
    this.mechanics.set(data.subarray(quantum, detail), i * probes);
    this.stamps[i] = frame;
    this.end = frame;
    this.note = note;
    this.stopped = final;
  }

  row(_take: Take, track: Track, t: number) {
    const sample = Math.floor(t * rate + 1e-6);
    if (track === "body") {
      if (sample < 0 || sample >= this.end) return;
      const i = Math.floor((sample + 1) / quantum) % rows;
      const age = sample + 1 - this.stamps[i]!;
      if (age < 0 || age >= quantum) return;
      return this.mechanics.subarray(i * probes, (i + 1) * probes);
    }
    if (sample < 0 || sample >= this.end || this.end - sample > tips) return this.rest;
    const at = sample % tips * columns.length;
    return this.aperture.subarray(at, at + columns.length);
  }
  ear(sample: number) {
    return sample >= 0 && sample < this.end && this.end - sample <= history ? this.pressure[sample % history]! : 0;
  }
  snapshot(): Frame {
    const time = Math.max(0, (this.end - 1) / rate), take = versions[this.body];
    return { time, take, version: this.body, room: "seat", fields: this, live: this,
      body: this.end ? this.row(take, "body", time) : this.resting, onset: this.row(take, "onset", time),
      key: this.note ?? null, bar: 0, running: !this.stopped, speed: 1 };
  }
}
