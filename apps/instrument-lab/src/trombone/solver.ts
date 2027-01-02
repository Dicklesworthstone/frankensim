// One interface to the shared column in the live worker and the offline recital.
// No frequency, waveform or output level crosses this boundary.
export const RATE = 48_000, ORDER = 13, PROBES = 9, DRIVE = 11, BODY = 19;
export const GRASP = 13;

interface Engine extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  text(n: number): number;
  build(linear: number): number;
  reset(): void;
  rows(size: number): number;
  run(orders: number): number;
  frames(): number;
  intake(): number;
  places(): number;
  body(): number;
  drive(): number;
  watch(n: number, stride: number): number;
  seen(): number;
  field(): number;
}

export class Solver {
  x: Engine;
  bands: number;
  grasp: number;
  width = 0;
  every = 0;
  count = 0;
  input?: Float64Array;
  output?: Float32Array;

  constructor(wasm: WebAssembly.Module, card: string, linear = false) {
    const x = this.x = new WebAssembly.Instance(wasm).exports as Engine;
    const bytes = new TextEncoder().encode(card);
    const p = x.text(bytes.length);
    new Uint8Array(x.memory.buffer, p, bytes.length).set(bytes);
    const error = x.build(+linear);
    if (error) {
      const at = x.text(error);
      throw Error(new TextDecoder().decode(new Uint8Array(x.memory.buffer, at, error)));
    }
    this.bands = (card.match(/^wall /gm) ?? []).length;
    this.grasp = /^pinch /m.test(card) ? GRASP : 0;
  }

  reset() {
    this.x.reset();
  }

  // Run at least one order first. Returned limits are half open.
  range(duct: "tract" | "horn") {
    const x = this.x, at = x.places();
    if (!at || new Float64Array(x.memory.buffer, at, 1)[0] !== 4) throw Error("Expected one unswitched duct");
    const index = duct === "tract" ? 1 : 3;
    const [lo, hi] = new Float64Array(x.memory.buffer, at + 8 * (1 + 2 * index), 2);
    return [lo!, hi!] as const;
  }

  watch(nodes: number[], every = 1) {
    const x = this.x, at = x.watch(nodes.length, every);
    new Uint32Array(x.memory.buffer, at, nodes.length).set(nodes);
    this.width = nodes.length + this.bands;
    this.every = every;
  }

  // Returned views last until the next solver call. Ask for the offset
  // before touching memory, because any export can cause a grow.
  run(rows: Float64Array) {
    const x = this.x, n = rows.length;
    if (!n || n % ORDER) throw Error("An order needs a count and twelve controls");
    const p = x.rows(n);
    if (this.input?.length !== n || this.input.byteOffset !== p) {
      this.input = new Float64Array(x.memory.buffer, p, n);
    }
    this.input.set(rows);
    this.count = x.run(1);
    if (!this.count) throw Error("Column refused an order or diverged");
    const at = x.frames(), size = this.count * PROBES;
    if (this.output?.length !== size || this.output.byteOffset !== at) {
      this.output = new Float32Array(x.memory.buffer, at, size);
    }
    return this.output;
  }

  get seen() {
    const at = this.x.seen();
    return new Float32Array(this.x.memory.buffer, at, Math.floor(this.count / this.every) * this.width);
  }

  /** Oral inlet radiation. Outward signed m³/s on the output clock. */
  get intake() {
    if (!this.x.intake) return;
    const at = this.x.intake();
    if (!at) throw Error("Missing intake after an order");
    return new Float32Array(this.x.memory.buffer, at, this.count);
  }

  get body() {
    const at = this.x.body();
    if (!at) throw Error("No orders yet");
    return new Float32Array(this.x.memory.buffer, at, BODY + this.grasp);
  }

  get drive() {
    const at = this.x.drive();
    if (!at) throw Error("No drive yet");
    return new Float32Array(this.x.memory.buffer, at, DRIVE);
  }
}
