// AudioWorklet running a single live Rust/WASM Clare D Tin Whistle instance
// on the 48 kHz audio clock (192 kHz internal solver). Schedules only player
// fingerings, breath pressure, tonguing, and Irish ornament gestures; every
// oscillation, overblow, chiff, and force emerges strictly from physics.
class TinWhistleProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: options }) {
    super();
    this.engine = new WebAssembly.Instance(options.module, {}).exports;
    this.flags = -1;
    this.events = [];
    this.start = 0;
    this.serial = 0;
    this.release = 0;
    this.attackEnd = 0;
    this.gate = false;
    this.stopped = false;
    this.openMask = 0;
    this.notePressure = 92;
    this.scale = 1;
    this.manualPressure = 0;
    this.labiumOffset = 0.000055;
    this.breathGain = 1.0;
    this.vibrato = 0.03;
    this.setup(options);

    this.port.onmessage = ({ data: ev }) => {
      switch (ev.type) {
        case "stop":
          this.events.length = 0;
          this.off();
          break;
        case "release":
          if (ev.serial === this.serial) {
            this.events.push({ frame: Math.round(0.12 * sampleRate), index: -1 });
          }
          break;
        case "reset":
          this.events.length = 0;
          this.gate = false;
          this.flags = -1;
          this.setup(ev);
          break;
        case "end":
          this.stopped = true;
          break;
        case "player":
          this.setup(ev);
          break;
        case "ornament":
          if (this.gate && Array.isArray(ev.steps)) {
            const base = currentFrame;
            this.start = base;
            this.events = ev.steps.map((s) => ({ ...s }));
          }
          break;
        case "play":
          this.events = ev.events;
          this.start = currentFrame;
          this.serial = ev.serial;
          break;
      }
    };
  }

  setup({ flags, pressure, labiumOffset, breathGain, vibrato, useManualPressure }) {
    this.manualPressure = useManualPressure ? pressure : 0;
    this.labiumOffset = labiumOffset;
    this.breathGain = breathGain;
    this.vibrato = vibrato;
    if (flags === this.flags) return;
    const offset = this.engine.whistle_init(flags, 0.5, labiumOffset, breathGain);
    if (!offset) throw Error("Tin whistle engine rejected this setup.");
    const hdr = new Float32Array(this.engine.memory.buffer, offset, 8);
    if (hdr[0] !== 1 || hdr[1] !== sampleRate || hdr[2] !== 128) {
      throw Error("Tin whistle requires 128-frame blocks at 48 kHz.");
    }
    this.flags = flags;
    this.count = hdr[2] + (hdr[2] / hdr[3]) * hdr[4];
    this.buffer = undefined;
    this.release = 0;
    if (this.gate) this.attackEnd = currentFrame + Math.round(0.014 * sampleRate);
  }

  off() {
    if (this.gate) this.release = currentFrame + Math.round(0.9 * sampleRate);
    this.gate = false;
    this.attackEnd = 0;
  }

  process(_, outputs) {
    if (this.stopped) return false;
    const dest = outputs[0][0];
    if (dest.length !== 128) throw Error("Unexpected audio quantum.");

    while (this.events.length > 0 && currentFrame - this.start >= this.events[0].frame) {
      const msg = this.events.shift();
      if (msg.index < 0) {
        this.off();
      } else {
        this.openMask = msg.mask;
        this.notePressure = msg.pressure;
        this.scale = msg.scale ?? 1.0;
        const tongueMs = this.gate && msg.slur ? 0 : (msg.tongueMs ?? 14);
        this.attackEnd = tongueMs > 0 ? currentFrame + Math.round((tongueMs / 1000) * sampleRate) : 0;
        this.gate = true;
      }
      if (!msg.silentUi) {
        this.port.postMessage({
          type: "played",
          serial: this.serial,
          index: msg.index,
          at: currentFrame,
        });
      }
    }

    if (!this.gate && currentFrame >= this.release) return true;

    const pTarget = this.gate
      ? Math.min(1750, Math.max(0, (this.manualPressure > 0 ? this.manualPressure : this.notePressure) * this.scale))
      : 0;
    const tongue = currentFrame < this.attackEnd ? 0.85 : 0.0;

    const offset = this.engine.whistle_block(
      this.openMask,
      pTarget,
      this.labiumOffset,
      tongue,
      this.gate ? this.vibrato : 0.0,
      this.breathGain,
    );
    if (!offset) throw Error("Tin whistle solver refused an audio block.");
    if (
      !this.buffer ||
      this.buffer.byteOffset !== offset ||
      this.buffer.buffer !== this.engine.memory.buffer
    ) {
      this.buffer = new Float32Array(this.engine.memory.buffer, offset, this.count);
    }

    // Constant playback scale (2.5 Pa full scale -> comfortable listening level
    // matching 86 dB SPL at 0.5 m without clipping; raw pascals stay in buffer).
    for (let i = 0; i < 128; i++) {
      const s = this.buffer[i] / 2.5;
      dest[i] = Math.tanh(s * 0.9);
    }
    const packet = this.buffer.slice();
    this.port.postMessage({ type: "frame", at: currentFrame, packet }, [packet.buffer]);
    return true;
  }
}

registerProcessor("frankensim-tin-whistle", TinWhistleProcessor);
