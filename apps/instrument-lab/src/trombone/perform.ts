// The same Wasm, body, orders, outlet derivative and observation points
// as the recital. One exchange with the solver covers a millisecond,
// independent of how many frames the browser requests at a time.
import { Improviser, type Command } from "./improvise.ts";
import { BODY, GRASP, ORDER, PROBES, RATE, Solver } from "./solver.ts";
import type { Layout } from "./take.ts";

const BASE = 38;
// The player's ears see over 21 Pa at the extremes of the live controls.
// Keep a single full scale for all live keys, seats and metals.
export const LIVE_SCALE_PA = 32;
export const MS = RATE / 1000, EVERY = 4, READINGS = BASE + GRASP, BATCH = 4 * MS;
export type Packet = {
  start: number; tip: Float32Array; body: Float32Array; field: Float32Array;
  midi: number; partial: number;
};

export function liveCard(card: string, steps: 1 | 2) {
  if (!/^substeps 2$/m.test(card)) throw Error("Unexpected time grid");
  return card.replace(/^substeps 2$/m, "substeps " + steps);
}

export class Performance {
  readonly layout: Layout;
  readonly player: Improviser;
  readonly sim: Solver;
  private readonly fullScale: number;
  private readonly show: (packet: Packet) => void;
  private events: { at: number; event: Command }[] = [];
  private last = 0;
  private lastInlet = 0;
  private batch: Packet;
  private sound = new Float32Array(MS);
  private intake = new Float32Array(MS);
  private used = MS;
  private solved = 0;

  constructor(module: WebAssembly.Module, card: string, scale: number, load: number, show: (p: Packet) => void) {
    this.player = new Improviser(load);
    const sim = this.sim = new Solver(module, card);
    this.fullScale = scale;
    this.show = show;
    sim.run(this.player.write(0, 1));
    const [lo, hi] = sim.range("horn"), [a, b] = sim.range("tract");
    const sites = (i: number, j: number, count: number) => Array.from({ length: count },
      (_, k) => i + Math.round(k * (j - i - 1) / (count - 1)));
    const bore = sites(lo, hi, 81), tract = sites(a, b, 9);
    this.layout = {
      bore: bore.map(j => (j - lo) / (hi - lo - 1)), tract: tract.map(j => (j - a) / (b - a - 1)),
      cells: hi - lo - 1, walls: sim.bands, stride: EVERY,
    };
    sim.reset();
    sim.watch([...bore, ...tract], EVERY);
    this.batch = this.packet();
  }

  private packet(): Packet {
    return { start: this.solved, tip: new Float32Array(BATCH * PROBES),
      body: new Float32Array(BATCH / MS * READINGS), field: new Float32Array(BATCH / EVERY * this.sim.width),
      midi: 0, partial: 0 };
  }

  get sent() { return this.solved - (MS - this.used); }
  get idle() { return !this.events.length && this.player.idle(this.sent / RATE); }

  order(at: number, event: Command) {
    if ("quiet" in event) this.events.length = 0;
    // A delayed message can only act on the first unsolved sample.
    // Keep the physical order even if event stamps came from two clocks.
    const due = Math.max(Math.round(at), this.solved, this.events.at(-1)?.at ?? 0);
    this.events.push({ at: due, event });
    return due;
  }

  // Several events can fall inside one millisecond. Split the input row,
  // not the observation clock. The Wasm samples the field every fourth
  // output frame across all rows of one run.
  private orders() {
    const end = this.solved + MS;
    let pos = this.solved, split: number[] | undefined;
    while (this.events[0] && this.events[0].at < end) {
      const next = this.events[0];
      const at = Math.max(pos, next.at, Math.ceil(this.player.earliest(next.event) * RATE));
      if (at >= end) { next.at = at; break; }
      const { event } = this.events.shift()!;
      if (at > pos) (split ??= []).push(...this.player.write(at / RATE, at - pos));
      this.player.tell(at / RATE, event);
      pos = at;
    }
    const last = this.player.write(end / RATE, end - pos);
    if (!split) return last;
    split.push(...last);
    return Float64Array.from(split);
  }

  private tick() {
    const sim = this.sim, rows = this.orders(), tip = sim.run(rows);
    if (tip.length !== MS * PROBES) throw Error("Incomplete step");
    const p = this.batch, offset = this.solved - p.start;
    p.tip.set(tip, offset * PROBES);
    const inlet = sim.intake;
    if (inlet) {
      // Unlike the bell probe in cm³/s, this flow is already in m³/s.
      for (let k = 0; k < MS; k++) {
        this.intake[k] = (inlet[k]! - this.lastInlet) * (RATE / this.fullScale);
        this.lastInlet = inlet[k]!;
      }
    }
    let jet = 0, sweep = 0, power = 0, contacts = 0;
    for (let k = 0; k < MS; k++) {
      const i = k * PROBES, flow = tip[i]!;
      this.sound[k] = (flow - this.last) * (1e-6 * RATE / this.fullScale);
      this.last = flow;
      const cup = tip[i + 1]!, dp = tip[i + 2]! - cup;
      jet += dp * tip[i + 5]!;
      sweep += dp * tip[i + 6]!;
      power += cup * (tip[i + 5]! + tip[i + 6]!);
      if (tip[i + 7]! > 0) contacts++;
    }
    p.field.set(sim.seen, offset / EVERY * sim.width);
    const j = offset / MS * READINGS, start = rows.length - ORDER;
    const person = sim.body;
    p.body.set(person.subarray(0, BODY), j);
    p.body.set(person.subarray(BODY), j + BASE);
    p.body.set(sim.drive, j + BODY);
    p.body.set([rows[start + 1]!, rows[start + 2]!, rows[start + 3]!, rows[start + 9]!,
      jet * 1e-6 / MS, sweep * 1e-6 / MS, power * 1e-6 / MS, contacts / MS], j + 30);
    this.solved += MS;
    this.used = 0;
    // Sending a complete picture transfers its buffers to the page.
    // Observe the lungs on every tick before giving up ownership.
    this.player.observe(this.solved / RATE, (person[0]! + person[1]!) / 4000);
    if (offset + MS === BATCH) {
      p.midi = this.player.held ? this.player.slot.midi : 0;
      p.partial = this.player.slot.partial;
      this.show(p);
      this.batch = this.packet();
    }
  }

  pull(out: Float32Array, inlet?: Float32Array) {
    if (inlet && inlet.length !== out.length) throw Error("Different inlet and outlet clocks");
    let i = 0;
    while (i < out.length) {
      if (this.used === MS) this.tick();
      const count = Math.min(MS - this.used, out.length - i);
      out.set(this.sound.subarray(this.used, this.used + count), i);
      if (inlet) inlet.set(this.intake.subarray(this.used, this.used + count), i);
      this.used += count; i += count;
    }
  }
}
