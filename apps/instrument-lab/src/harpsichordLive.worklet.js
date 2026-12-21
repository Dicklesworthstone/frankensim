// This processor owns the instrument. Only gestures go in and live probes come
// back. The display never supplies a waveform or a clock for the audio.
class PluckedManual extends AudioWorkletProcessor {
  constructor(options) {
    super();
    try {
      this.prepare(options.processorOptions);
    } catch (error) {
      this.dead = true;
      this.port.postMessage({ error: String(error) });
    }
  }

  prepare({ module, geometry, ports, stop, hand, arm }) {
    if (sampleRate !== 48000) throw Error("Expected a 48 kHz instrument context");
    const b = new WebAssembly.Instance(module, {}).exports;
    // The first export constructs the bank and can grow linear memory.
    const base = b.pluck_geometry();
    new Float64Array(b.memory.buffer, base, 112 * 13).set(geometry);
    new Float32Array(b.memory.buffer, b.pluck_ports(), ports.length).set(ports);
    if (hand) {
      if (hand.length !== 386) throw Error("Incomplete hand and lever data");
      new Float64Array(b.memory.buffer, b.pluck_hand(), hand.length).set(hand);
      // The mobile table contains only the residual high-mode mobility.
      // The older fixed-support table already includes the first 128 modes.
      if (!(arm ? b.pluck_connect(ports.length - stop, stop) : b.pluck_attach(ports.length)))
        throw Error("Incompatible hand, lever or bridge data");
      if (arm && (arm.length !== 3 || !b.pluck_arm(...arm))) throw Error("Incompatible arm data");
      // Reacquire memory after prepare. Rendering never grows the heap.
      this.pose = new Float64Array(b.memory.buffer, b.pluck_hand() + 8 * hand.length, arm ? 10 : 8);
    } else if (!b.pluck_prepare(ports.length)) throw Error("Incompatible bridge data");
    this.bank = b;
    this.out = new Float32Array(b.memory.buffer, b.pluck_output(), 592);
    if (hand) {
      const size = 56 * 12 + (arm ? 4 : 0);
      this.contact = new Float32Array(b.memory.buffer, b.pluck_output() + 4 * 592, size);
      this.report = new Float32Array(size);
    }
    // Two 112-wire strips (travel and energy), then the row that drives
    // each of the 56 shared keys in the earlier cam-based assemblies.
    this.probes = new Uint8Array(2 * 112 + 56);
    this.queue = [];
    this.active = false;
    this.dead = false;
    this.next = 0;
    this.port.onmessage = ({ data }) => {
      if (data === null) this.dead = true;
      else this.queue.push(data);
    };
    this.port.postMessage("ready");
  }

  process(_, [[left, right]]) {
    if (this.dead) return false;
    if (!this.active && !this.queue.length) return true;
    const b = this.bank,
      a = this.out;
    for (let i = 0; i < left.length;) {
      while (this.queue.length && this.queue[0].frame <= currentFrame + i) {
        const event = this.queue.shift();
        if (this.pose) {
          if (event.after) {
            b.pluck_pressure(event.key, event.pressure);
            continue;
          }
          if (event.velocity > 0) this.pose.set(event.pose);
          b.pluck_gesture(event.key, event.velocity, event.ranks, event.lift, event.pressure);
        } else b.pluck_key(event.key, event.velocity, event.ranks);
        // Keep the selection through key-up. A previous rank can still be
        // returning when a fresh stroke starts on the other rank.
        if (event.velocity > 0 && event.key >= 36 && event.key <= 91)
          this.probes[224 + event.key - 36] = event.ranks === 2 ? 1 : 0;
      }
      // Preserve sub-block ordering. Late arrivals take the first available sample.
      const end = Math.min(
        left.length,
        i + 128,
        this.queue.length ? this.queue[0].frame - currentFrame : Infinity,
      );
      this.active = b.pluck_render(end - i) !== 0;
      for (let j = 0; i < end; i++, j++) {
        left[i] = a[j];
        right[i] = a[j + 128];
      }
    }
    if (!this.active || currentFrame >= this.next) {
      let energy = 0;
      for (let j = 0; j < 112; j++) {
        this.probes[j] = Math.round(255 * a[256 + j]);
        const e = a[368 + j];
        energy += e;
        this.probes[j + 112] = Math.min(255, Math.round(255 * Math.sqrt(e / 0.0005)));
      }
      // postMessage clones just these two small arrays, never the Wasm heap.
      if (this.contact) this.report.set(this.contact);
      this.port.postMessage({ field: this.probes, energy, contact: this.report });
      this.next = currentFrame + 768;
    }
    return true;
  }
}
registerProcessor("frankensim-plucked-manual", PluckedManual);
