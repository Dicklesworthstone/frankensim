import { ears, Performer, quantum, size } from "./controls";

// Only this thread knows which sample reached the audio output. It
// stamps the matching probes and copies the actual output into the WAV.
class FoldedReceiver extends AudioWorkletProcessor {
  constructor({ processorOptions: config }) {
    super();
    if (sampleRate !== 48000 || !(config.pascals > 0)) throw Error("Invalid audio clock or scale");
    this.fullScale = config.pascals;
    this.stereo = config.stereo;
    this.fifo = [];
    this.pool = [];
    this.offset = 0;
    this.clock = 0;
    this.outstanding = 0;
    this.misses = 0;
    this.depth = 6;
    this.stable = 0;
    this.filling = true;
    if (config.module) {
      const column = new WebAssembly.Instance(config.module).exports;
      this.player = new Performer(column, config.chart, config.body, config.paths);
    }
    this.port.onmessage = ({ data }) => {
      if (data.link) {
        this.link = data.link;
        this.link.onmessage = event => this.fifo.push(event.data);
        this.link.postMessage({ credit: this.depth });
      }
      if (data.input) this.player.input(data.input);
      if (data.back) {
        this.outstanding--;
        this.recycle(data.back);
      }
      if (data.capture) {
        this.samples = data.capture;
        this.count = 0;
      }
      if (data.finish || data.close) this.finish();
      if (data.close) {
        this.closed = true;
        this.link?.close();
      }
    };
    this.port.postMessage({ ready: true });
  }
  finish() {
    if (!this.samples) return;
    this.port.postMessage({ saved: this.samples, count: this.count }, [this.samples.buffer]);
    this.samples = undefined;
  }
  recycle(back) {
    if (this.player) {
      if (this.pool.length < 32) this.pool.push(back);
    } else if (this.link && !this.closed) this.link.postMessage({ credit: 0, back }, [back.buffer]);
  }
  next() {
    const queue = this.fifo;
    if (this.player) {
      if (!queue.length && this.player.active) {
        const data = this.pool.pop() ?? new Float32Array(size);
        this.player.render(data);
        queue.push({ data, note: this.player.note, final: !this.player.active });
      }
    } else if (this.filling) {
      if (queue.length < this.depth - 1 && !queue.at(-1)?.final) return;
      this.filling = false;
    } else if (!queue.length) {
      // Do not consume a missing sample twice or skip unsolved time.
      this.misses++;
      this.filling = true;
      this.stable = 0;
      if (this.depth < 14) {
        this.depth += 2;
        this.link.postMessage({ credit: 2 });
      }
      return;
    }
    return queue[0];
  }
  process(_input, outputs) {
    if (this.closed) return false;
    const [speaker, right] = outputs[0];
    if (!speaker || (this.stereo && !right)) return true;
    let written = 0;
    while (written < speaker.length) {
      const block = this.next();
      if (!block) break;
      const n = Math.min(quantum - this.offset, speaker.length - written);
      const at = this.offset + (this.stereo ? ears : 0);
      for (let i = 0; i < n; i++) {
        speaker[written + i] = block.data[at + i] / this.fullScale;
        if (this.stereo) right[written + i] = block.data[at + quantum + i] / this.fullScale;
      }
      this.offset += n;
      written += n;
      if (this.offset !== quantum) continue;
      this.fifo.shift();
      this.offset = 0;
      if (this.link) {
        if (this.depth > 6 && ++this.stable > 1500 && this.fifo.length >= 5) {
          this.depth--; this.stable = 0;
        } else this.link.postMessage({ credit: 1 });
      }
      if (block.final) this.filling = true;
      if (this.outstanding < 32 || block.final) {
        this.outstanding++;
        block.frame = this.clock + written;
        block.misses = this.misses;
        this.port.postMessage(block, [block.data.buffer]);
      } else this.recycle(block.data);
    }
    if (this.samples) {
      const n = Math.min(speaker.length, (this.samples.length - this.count) / (this.stereo ? 2 : 1));
      for (let i = 0; i < n; i++) {
        this.samples[this.count++] = speaker[i];
        if (this.stereo) this.samples[this.count++] = right[i];
      }
      if (this.count === this.samples.length) this.finish();
    }
    this.clock += speaker.length;
    return true;
  }
}

registerProcessor("folded-receiver", FoldedReceiver);
