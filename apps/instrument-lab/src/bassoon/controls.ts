// Sample clock for an unscripted player. Every request ends at fingers,
// thoracic pressure (Pa), jaw position (µm), lip support or tongue force
// (N). The air column has no note, volume envelope or oscillator input.
import type { Body } from "./data";
import type { Expression } from "../live/monophonicMidi";

export type Chart = Record<number, [number, number, number, number, number]>;
export type Touch = Expression & { note: number; effort: number; jaw: number; vibrato: number };
export type Gesture = { time: number; key?: Touch; strike?: boolean; release?: number; cancel?: boolean };
export type Column = {
  memory: WebAssembly.Memory;
  folded_init: (metal: number) => number;
  folded_paths: (length: number) => number;
  folded_listen: () => number;
  folded_pose: (ports: number, pa: number, gap: number, support: number, force: number, shade: number) => number;
  folded_span: (n: number) => number;
  folded_rest: (n: number) => number;
};

export const quantum = 128, probes = 259, detail = quantum + probes, stride = 16;
export const ears = detail + quantum * stride, size = ears + 2 * quantum;
const frames = (ms: number) => Math.round(48 * ms);
const clip = (x: number, lower = 0, upper = 1) => Math.min(upper, Math.max(lower, x));

// Approaches from silence differ from Mozart's running line. Support
// the low notes, relieve the G cup on C, shade A and A♭ individually.
// The same hand and breath positions are used for both blade stocks.
const fromRest: Record<number, [number, number, number, number]> = {
  41: [0.81, 0.986, 0, 1 << 22], 42: [1.02, 0.96, 0.02, 0], 43: [1, 0.97, 0.035, 0],
  44: [1, 0.89, 0.03, 1 << 17], 45: [1.02, 1, 0.11, 1 << 12],
  46: [1, 0.96, 0.06, 0], 55: [1, 1, 0.02, 0], 60: [1, 1, 0, 1 << 13],
};

export class Performer {
  private readonly wind: Column;
  private readonly chart: Chart;
  private readonly vent: boolean;
  private readonly stereo: boolean;
  private readonly queue: (Gesture & { at: number })[] = [];
  private origin = 0;
  private held?: Touch;
  private blowing = false;
  private contact = 0;
  private began = 0;
  private released = 0;
  private until = 0;
  private frame = 0;
  private boundary = 0;
  private pressure = 0;
  private easeUntil = 0;
  private fromBelow = false;

  constructor(wind: Column, chart: Chart, body: Body, paths?: ArrayBuffer) {
    this.wind = wind;
    this.chart = chart;
    this.vent = body === "vent";
    const ptr = wind.folded_init(Number(body === "gold"));
    const spec = new Float32Array(wind.memory.buffer, ptr, 6);
    if (!ptr || [48000, quantum, 152, 3, probes, stride].some((v, i) => spec[i] !== v))
      throw Error("The column and probe layouts disagree. Reload the studio.");
    this.stereo = !!paths;
    if (paths) {
      const h = wind.folded_paths(62400);
      if (!h || paths.byteLength !== 50 * 62400 * 4) throw Error("Incomplete receiver paths.");
      new Uint8Array(wind.memory.buffer, h, paths.byteLength).set(new Uint8Array(paths));
      if (!wind.folded_listen()) throw Error("Invalid room response.");
    }
  }

  get active() { return this.blowing || this.queue.length > 0 || this.frame < this.until; }
  get note() { return this.blowing ? this.held?.note : undefined; }
  get elapsed() { return this.frame; }

  input(g: Gesture) {
    if (g.cancel || this.queue.length >= 64) {
      this.queue.length = 0;
      if (!g.key) { this.change(g); return; }
    }
    if (!this.active) {
      if (!g.key) return;
      // Only the quiet gap belongs to the sleeping lung. Never charge
      // the release (already simulated) a second time on restart.
      const rest = clip(frames(g.time - this.origin) - this.frame, 0, 60 * 48000);
      if (this.frame && !this.wind.folded_rest(rest)) throw Error("The airway failed to settle.");
      this.origin = g.time - this.frame / 48;
    }
    // Never revise solved frames. A delayed UI burst can retain its
    // fine timing without leaving an ever-growing queue of future notes.
    if (Math.abs(frames(g.time - this.origin) - this.frame) > frames(32))
      this.origin = g.time - this.frame / 48;
    const last = this.queue.at(-1);
    const at = Math.max(this.frame, last?.at ?? 0, frames(g.time - this.origin));
    if (last && last.at === at && !g.strike && g.key && last.key?.note === g.key.note) last.key = g.key;
    else this.queue.push({ ...g, at });
  }

  private change(g: Gesture) {
    const prev = this.held, k = g.key;
    this.boundary = this.frame;
    if (!k) {
      if (!this.blowing) return;
      this.blowing = false;
      this.released = this.frame;
      this.contact = this.frame + frames(155 - 40 * clip(g.release ?? 0.45));
      this.until = this.frame + frames(this.stereo ? 1680 : 380);
      return;
    }
    if (!prev || !this.blowing || k.note !== prev.note || g.strike) {
      const cold = !prev || (!this.blowing && this.frame - this.released > frames(118));
      const repeat = g.strike && prev?.note === k.note;
      const leap = prev && (Math.abs(k.note - prev.note) > 7 || (k.note < 54) !== (prev.note < 54));
      const settle = k.note === 45 && prev && prev.note < 45;
      this.fromBelow = !!settle && !cold;
      const hold = cold ? (k.note === 41 ? 48 : Math.round(Math.max(17, this.chart[k.note]![1] / 99 - 7)))
        : repeat ? 16 : settle ? 17 : !this.blowing ? 12 : leap && !k.legato ? 10 : 0;
      this.began = this.frame;
      this.contact = this.frame + frames(hold);
      // The lung cannot make a step in pressure. Cross a long
      // downward interval under the tongue and let the lips relax
      // as the long return from the boot catches up with the hands.
      this.easeUntil = 0;
      if (!cold && prev && k.note === 41 && prev.note - k.note >= 8) {
        // Let the pressure in the long boot subside under the tongue,
        // then start the new exhalation 12 ms before articulation.
        this.contact = this.frame + frames(78);
        this.easeUntil = this.contact - frames(12);
      } else if (!cold && prev && k.note <= 51 && prev.note - k.note >= 8) {
        const aim = k.note < 48 ? 2470 : 3180;
        const rate = Math.max(30000, 7.1 * this.pressure);
        const drop = Math.ceil(1000 * (this.pressure - aim) / rate);
        if (drop > hold) {
          this.easeUntil = this.frame + frames(drop);
          this.contact = this.easeUntil;
        }
      }
    }
    this.blowing = true;
    this.held = k;
  }

  private pose() {
    const k = this.held!;
    const travel = clip(k.bend, 41 - k.note, 67 - k.note);
    const finger = Math.round(travel), lip = travel - finger;
    const key = k.note + finger;
    const [holes, pressure, opening, support, lift] = this.chart[key]!;
    const [wind, gap, grip, flip] = fromRest[key] ?? [1, 1, 0, 0];
    const age = (this.frame - this.began) / 48000;
    // Support C sharp above the break as the tongue leaves. Ease the
    // jaw and air together once the upper mode has had time to speak.
    const liftOff = key === 61 ? clip((0.112 - age) / 0.046) : 0;
    const loud = clip(k.velocity + 0.22 * k.pressure - 0.38 * k.soft) - 0.62;
    const pulse = clip(k.vibrato + k.modulation) * clip((age - 0.045) / 0.19) * Math.sin(age * Math.PI * 10.3);
    const accent = (k.tremolo ?? 0) * Math.sin(age * Math.PI * 12);
    const breath = Math.pow(clip(k.expression) * clip(k.breath ?? 1), 0.41);
    const air = clip(k.effort, 0.78, 1.22) * (1 + 0.14 * loud + 0.08 * pulse + 0.10 * accent)
      * (this.fromBelow && key === 45 ? 0.90 : 1);
    const turn = clip(k.jaw + 0.5 * k.timbre, -1, 1);
    const falling = this.frame < this.easeUntil;
    const reach = this.easeUntil && key > 41 && key < 48 && !falling
      ? clip((this.easeUntil + frames(88) - this.frame) / frames(26)) : 0;
    const pa = this.blowing && !falling ? pressure * wind * air * breath * (1 - 0.19 * reach + 0.075 * liftOff) : 0;
    const um = clip(opening * gap * (1 + 0.04 * loud + 0.06 * pulse + 0.08 * reach - 0.14 * liftOff) - 26 * turn - 54 * lip, 210, 650);
    const load = clip(support + grip + 0.08 * turn + 0.08 * pulse + 0.23 * lip + 0.10 * reach, 0, 2.5);
    const touch = this.frame < this.contact || (this.blowing && pa < 80);
    const ports = (holes ^ flip) | (this.vent ? 4 : 0);
    if (!this.wind.folded_pose(ports, pa, um * 1e-6, load, touch ? 0.31 : 0, lift))
      throw Error("The requested embouchure is out of range.");
    this.boundary = this.frame + quantum;
    if (this.contact > this.frame) this.boundary = Math.min(this.boundary, this.contact);
  }

  // Split at the exact request, tongue edge and next control knot.
  // Calling span(1) or span(83) cannot insert an extra control knot.
  render(out: Float32Array, count = quantum) {
    if (!Number.isInteger(count) || count < 0 || count > quantum) throw RangeError("Invalid live span");
    let cursor = 0;
    while (cursor < count) {
      let n = count - cursor;
      while (this.queue.length) {
        const g = this.queue[0]!;
        const same = g.key && g.key.note === this.held?.note;
        const tap = this.blowing && !g.cancel && (g.strike ? same : !same);
        const due = Math.max(g.at, tap ? this.contact + frames(31) : 0);
        if (due > this.frame) { n = Math.min(n, due - this.frame); break; }
        this.change(g);
        this.queue.shift();
      }
      if (!this.held) throw Error("No fingering selected");
      if (this.boundary <= this.frame) this.pose();
      n = Math.min(n, this.boundary - this.frame);
      const ptr = this.wind.folded_span(n);
      if (!ptr) throw Error("The airway stopped. Restart to play again.");
      const block = new Float32Array(this.wind.memory.buffer, ptr, size);
      this.pressure = block[quantum + 252]!;
      out.set(block.subarray(0, n), cursor);
      out.set(block.subarray(detail, detail + n * stride), detail + cursor * stride);
      if (this.stereo) {
        out.set(block.subarray(ears, ears + n), ears + cursor);
        out.set(block.subarray(ears + quantum, ears + quantum + n), ears + quantum + cursor);
      }
      cursor += n;
      this.frame += n;
      if (cursor === count) out.set(block.subarray(quantum, detail), quantum);
    }
  }
}
