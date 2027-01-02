// One exact copy of what leaves the two receivers, in Pa, on the audio
// thread. The listener gets the unaltered Float32 samples. The display
// can miss a repaint without losing its place in a pressure cycle.
class Receivers extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.fullScale = options.processorOptions.pa;
    this.size = 512;
    this.used = 0;
    this.ears = [];
    this.on = true;
    this.port.onmessage = e => { this.on = e.data; this.used = 0; };
  }
  process(inputs, outputs) {
    const from = inputs[0], copy = outputs[0];
    for (let ear = 0; ear < copy.length; ear++) {
      const a = from[ear] || from[0];
      if (a) copy[ear].set(a);
    }
    if (!this.on) return true;
    for (let j = 0; j < copy[0].length; j++) {
      if (!this.used) {
        this.start = currentFrame + j;
        this.ears = [new Float32Array(this.size), new Float32Array(this.size)];
      }
      for (let c = 0; c < 2; c++) this.ears[c][this.used] = copy[c][j] * this.fullScale;
      if (++this.used === this.size) {
        this.port.postMessage({ start: this.start, ears: this.ears }, [this.ears[0].buffer, this.ears[1].buffer]);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("fs-receivers", Receivers);
