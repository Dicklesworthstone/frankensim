// Generic AudioWorkletProcessor executing ANY declarative `.fsim` aeroacoustic
// device through FrankenSim's device-agnostic `aeroacoustic.wasm` binary.
// Zero instrument dimensions, presets, or pitch targets live in this processor.
class AeroacousticDeviceProcessor extends AudioWorkletProcessor {
  constructor({ processorOptions: options }) {
    super();
    this.engine = new WebAssembly.Instance(options.module, {}).exports;
    this.flags = -1;
    this.fsimBytes = null;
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
    this.edgeOffset = 0.000055;
    this.turbGain = 1.0;
    this.vibrato = 0.03;
    this.count = 0;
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
            this.start = currentFrame;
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

  loadFsimBytes(bytes, flags) {
    const ptr = this.engine.device_alloc(bytes.length);
    new Uint8Array(this.engine.memory.buffer, ptr, bytes.length).set(bytes);
    const hdrPtr = this.engine.device_load_fsim(bytes.length, flags);
    if (!hdrPtr) {
      const ePtr = this.engine.device_last_error_ptr();
      const eLen = this.engine.device_last_error_len();
      const raw = new Uint8Array(this.engine.memory.buffer, ePtr, eLen);
      let msg = "Aeroacoustic device rejected .fsim setup.";
      if (eLen > 0) msg = Array.from(raw, (b) => String.fromCharCode(b)).join("");
      throw Error(msg);
    }
    const hdr = new Float32Array(this.engine.memory.buffer, hdrPtr, 8);
    if (hdr[0] !== 2 || hdr[1] !== sampleRate || hdr[2] !== 128) {
      throw Error("Aeroacoustic device requires ABI v2, 128-frame blocks at 48 kHz.");
    }
    this.flags = flags;
    this.fsimBytes = bytes;
    this.count = hdr[2] + (hdr[2] / hdr[3]) * hdr[4];
    this.buffer = undefined;
    this.release = 0;
    if (this.gate) this.attackEnd = currentFrame + Math.round(0.014 * sampleRate);
  }

  setup({ fsimBytes, flags, pressure, edgeOffset, turbGain, vibrato, useManualPressure, forceReload }) {
    this.manualPressure = useManualPressure ? pressure : 0;
    this.edgeOffset = edgeOffset;
    this.turbGain = turbGain;
    this.vibrato = vibrato;
    const bytes = fsimBytes || this.fsimBytes;
    if (!bytes) return;
    if (forceReload || flags !== this.flags || bytes !== this.fsimBytes) {
      this.loadFsimBytes(bytes, flags);
    }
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
    if (!this.count) return true;

    const pTarget = this.gate
      ? Math.min(
          2400,
          Math.max(0, (this.manualPressure > 0 ? this.manualPressure : this.notePressure) * this.scale),
        )
      : 0;
    const articulation = currentFrame < this.attackEnd ? 0.85 : 0.0;

    const offset = this.engine.device_step_block(
      this.openMask,
      pTarget,
      this.edgeOffset,
      articulation,
      this.gate ? this.vibrato : 0.0,
      this.turbGain,
    );
    if (!offset) throw Error("Aeroacoustic solver refused an audio block.");
    if (
      !this.buffer ||
      this.buffer.byteOffset !== offset ||
      this.buffer.buffer !== this.engine.memory.buffer
    ) {
      this.buffer = new Float32Array(this.engine.memory.buffer, offset, this.count);
    }

    for (let i = 0; i < 128; i++) {
      dest[i] = this.buffer[i] / 2.5; // Pa to full scale, same as the performance
    }
    const packet = this.buffer.slice();
    this.port.postMessage({ type: "frame", at: currentFrame, packet }, [packet.buffer]);
    return true;
  }
}

registerProcessor("frankensim-aeroacoustic-device", AeroacousticDeviceProcessor);
