// One sample clock and event dispatch for the offline and browser solves.
export const RATE = 48000, STRIDE = 84, INTERVAL = RATE;
export const variants = ["wood", "bridge", "gold"];
export function cards(a, name) {
  const b = name === "gold" ? a.gold : a.wood;
  return new Float64Array([...b.wires.flat(), ...b.modes.flat(), ...a.rooms.flat(2)]);
}

export class Guitar {
  constructor(module, assembly, name) {
    const b = this.b = new WebAssembly.Instance(module).exports;
    const card = cards(assembly, name);
    if (card.length !== 2256 || b.box_channels() !== STRIDE) throw Error("Wrong soundbox ABI");
    const pointer = b.box_card();
    new Float64Array(b.memory.buffer, pointer, card.length).set(card);
    if (!b.box_prepare()) throw Error("Invalid soundbox");
    this.state = new Float64Array(b.memory.buffer, b.box_state(), b.box_count());
    this.row = new Float32Array(b.memory.buffer, b.box_output(), 128 * STRIDE);
    this.events = [];
    this.sample = this.cursor = 0;
    const near = name === "bridge" ? 0.4 : 1;
    for (const [t,s,f,end,d,x,finger,slur] of assembly.player.events) {
      this.events.push([t - (slur ? 0 : 550), 1, s, f, near*x/1000, slur ? 0 : d/1000, finger]);
      this.events.push([end, 0, s]);
    }
    this.events.sort((a,b)=>a[0]-b[0] || a[1]-b[1]);
  }
  save() {
    if (!this.b.box_checkpoint(false)) throw Error("Cannot save");
    return this.state.slice();
  }
  seek(sample, values) {
    if (this.state.length !== values.length) throw Error("Wrong checkpoint size");
    this.state.set(values);
    if (!this.b.box_checkpoint(true)) throw Error("Invalid checkpoint");
    this.sample = sample;
    this.cursor = this.events.findIndex(e=>e[0]>=sample);
    if (this.cursor < 0) this.cursor = this.events.length;
  }
  solve(count, visit) {
    const end = this.sample + count;
    while (this.sample < end) {
      while (this.events[this.cursor]?.[0] === this.sample) {
        const [,play,s,f,x,d,finger] = this.events[this.cursor++];
        if (!play) this.b.box_stop(s);
        else if (!this.b.box_play(s,f,x,d,finger)) throw Error("Unplayable at " + this.sample);
      }
      const n = Math.min(128, end-this.sample, (this.events[this.cursor]?.[0] ?? end)-this.sample);
      if (n <= 0 || !this.b.box_render(n)) throw Error("Outside contact domain at " + this.sample);
      visit(this.sample, this.row, n);
      this.sample += n;
    }
  }
}
