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

  prepare({ module, geometry, ports }) {
    if (sampleRate !== 48000) throw Error("Expected a 48 kHz instrument context");
    const b = new WebAssembly.Instance(module, {}).exports;
    // The first export constructs the bank and can grow linear memory.
    const base = b.pluck_geometry();
    new Float64Array(b.memory.buffer, base, 112 * 13).set(geometry);
    new Float32Array(b.memory.buffer, b.pluck_ports(), ports.length).set(ports);
    if (!b.pluck_prepare(ports.length)) throw Error("Incompatible bridge data");
    this.bank = b;
    this.out = new Float32Array(b.memory.buffer, b.pluck_output(), 592);
    // Two 112-wire strips (travel and energy), then the row that drives
    // each of the 56 shared keys. Both rows have the same cam when paired.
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
        b.pluck_key(event.key, event.velocity, event.ranks);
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
      this.port.postMessage({ field: this.probes, energy });
      this.next = currentFrame + 768;
    }
    return true;
  }
}
registerProcessor("frankensim-plucked-manual", PluckedManual);
