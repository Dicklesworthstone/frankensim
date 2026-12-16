import wasmUrl from "./whistle.wasm?url";
import workletSource from "./whistle.worklet.js?raw";

export interface WhistleNote {
  name: string;
  register: 1 | 2;
  mask: number;
  pressurePa: number;
  nominalHz: number;
  shortcut: string;
  note?: string;
}

// Mirror of FINGERINGS in crates/fs-whistle-live/src/geometry.rs (Davies 2006 Clare D).
// `nominalHz` is shown only as a reference label; the solver never receives it.
export const NOTES: WhistleNote[] = [
  { name: "D5",  register: 1, mask: 0b000000, pressurePa:  92, nominalHz:  587.33, shortcut: "a" },
  { name: "E5",  register: 1, mask: 0b000001, pressurePa: 105, nominalHz:  659.26, shortcut: "s" },
  { name: "F♯5", register: 1, mask: 0b000011, pressurePa: 118, nominalHz:  739.99, shortcut: "d" },
  { name: "G5",  register: 1, mask: 0b000111, pressurePa: 132, nominalHz:  783.99, shortcut: "f" },
  { name: "A5",  register: 1, mask: 0b001111, pressurePa: 150, nominalHz:  880.00, shortcut: "g" },
  { name: "B5",  register: 1, mask: 0b011111, pressurePa: 172, nominalHz:  987.77, shortcut: "h" },
  { name: "C6",  register: 1, mask: 0b100111, pressurePa: 185, nominalHz: 1046.50, shortcut: "j", note: "Cross-fingered OXXOOO" },
  { name: "C♯6", register: 1, mask: 0b111111, pressurePa: 200, nominalHz: 1108.73, shortcut: "k" },
  { name: "D6",  register: 2, mask: 0b100000, pressurePa: 320, nominalHz: 1174.66, shortcut: "a", note: "Vented hole 6 (Davies 2006)" },
  { name: "D6c", register: 2, mask: 0b000000, pressurePa: 440, nominalHz: 1174.66, shortcut: "s", note: "All-closed overblow" },
  { name: "E6",  register: 2, mask: 0b000001, pressurePa: 540, nominalHz: 1318.51, shortcut: "d" },
  { name: "F♯6", register: 2, mask: 0b000011, pressurePa: 680, nominalHz: 1479.98, shortcut: "f" },
  { name: "G6",  register: 2, mask: 0b000111, pressurePa: 820, nominalHz: 1567.98, shortcut: "g" },
  { name: "A6",  register: 2, mask: 0b001111, pressurePa: 1020, nominalHz: 1760.00, shortcut: "h" },
  { name: "B6",  register: 2, mask: 0b011111, pressurePa: 1260, nominalHz: 1975.53, shortcut: "j" },
];

export interface PlayerConfig {
  flags: number;
  pressure: number;
  useManualPressure: boolean;
  labiumOffset: number; // meters
  breathGain: number;
  vibrato: number;
}

export interface GestureEvent {
  frame: number;
  index: number;
  mask?: number;
  pressure?: number;
  slur?: boolean;
  scale?: number;
  tongueMs?: number;
  silentUi?: boolean;
}

export interface WhistleHole {
  x: number;
  radius: number;
  chimney: number;
  bore: number;
}

export interface WhistleGeometry {
  length: number;
  boreRadius: number;
  brassOuterRadius: number;
  wallThickness: number;
  brassLength: number;
  brassInserted: number;
  mouthpieceLength: number;
  flueWidth: number;
  flueDepthEntry: number;
  flueDepthExit: number;
  flueLength: number;
  windowLength: number;
  windowWidth: number;
  windowWall: number;
  wedgeUpperLength: number;
  wedgeAngleRad: number;
  pocketLength: number;
  yLabium: number;
  labiumOffset: number;
  xBrassStart: number;
  holes: WhistleHole[];
}

export interface CsgSlice {
  nx: number;
  ny: number;
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  data: Uint8Array;
}

interface WasmExports {
  memory: WebAssembly.Memory;
  whistle_init(flags: number, dist: number, labiumOffset: number, breathGain: number): number;
  whistle_geometry(): number;
  whistle_fingering_mask(index: number): number;
  whistle_fingering_pressure(index: number): number;
  whistle_csg_slice(x0: number, x1: number, y0: number, y1: number, nx: number, ny: number): number;
  whistle_block(
    mask: number,
    pressure: number,
    labiumOffset: number,
    tongue: number,
    vibrato: number,
    breathGain: number,
  ): number;
}

// Exact telemetry layout matching crates/fs-whistle-live/src/wasm.rs
export const RATE = 48_000;
export const BLOCK = 128;
export const STRIDE = 8;
export const SCALARS = 16;
export const BORE_NODES = 111; // CELLS + 1
export const JET_POINTS = 25;  // JET_NODES + 1
export const HOLES = 6;
export const BORE_START = SCALARS;
export const JET_START = BORE_START + BORE_NODES;
export const LIFT_START = JET_START + JET_POINTS;
export const HOLE_FLOW_START = LIFT_START + HOLES;
export const MIC_IDX = HOLE_FLOW_START + HOLES;
export const HALF_WIDTH_IDX = MIC_IDX + 1;
export const WIDTH = HALF_WIDTH_IDX + 1; // 166 floats
export const CAPTURE = 256;

export interface SpectrumReadout {
  binsDb: Float32Array;
  maxHz: number;
  pitchHz: number;
  hnrDb: number;
  h2Db: number;
  h3Db: number;
  splDb: number;
}

/** Synchronized telemetry & audio ring buffer on the AudioContext frame clock. */
export class WhistleHistory {
  private readonly data = new Float32Array(4096 * WIDTH);
  private first = 0;
  private end = 0;
  private pcm = new Float32Array(RATE * 16);
  private recorded = 0;
  private recentAudio = new Float32Array(2048);
  private recentPos = 0;
  private last?: Float32Array;

  get count(): number {
    return this.recorded;
  }

  insert(frame: number, block: Float32Array, save: boolean): void {
    if (save && this.recorded && frame > this.end) {
      const gap = Math.min(frame - this.end, this.pcm.length);
      const i = this.recorded % this.pcm.length;
      this.pcm.fill(0, i, Math.min(this.pcm.length, i + gap));
      if (i + gap > this.pcm.length) this.pcm.fill(0, 0, i + gap - this.pcm.length);
      this.recorded += gap;
    }
    this.last = undefined;
    if (frame !== this.end) this.first = frame;
    const index = ((Math.floor(frame / STRIDE) % 4096) + 4096) % 4096 * WIDTH;
    this.data.set(block.subarray(BLOCK), index);
    this.end = frame + BLOCK;
    this.first = Math.max(this.first, this.end - 4096 * STRIDE);

    // Keep rolling 2048-sample 48 kHz audio buffer for live spectrum & HNR analysis.
    const audio = block.subarray(0, BLOCK);
    for (let i = 0; i < BLOCK; i++) {
      this.recentAudio[this.recentPos] = audio[i]!;
      this.recentPos = (this.recentPos + 1) & 2047;
    }
    if (save) {
      const dst = this.recorded % this.pcm.length;
      const firstPart = Math.min(BLOCK, this.pcm.length - dst);
      this.pcm.set(audio.subarray(0, firstPart), dst);
      if (firstPart < BLOCK) this.pcm.set(audio.subarray(firstPart), 0);
      this.recorded += BLOCK;
    }
  }

  at(frame: number): Float32Array {
    const clamped = Math.max(this.first, Math.min(frame, this.end - STRIDE));
    const ptr = (((Math.floor(clamped / STRIDE) % 4096) + 4096) % 4096) * WIDTH;
    if (this.last?.byteOffset === ptr * 4) return this.last;
    return (this.last = this.data.subarray(ptr, ptr + WIDTH));
  }

  capture(frame: number): Float32Array[] {
    const last = Math.min(this.end - STRIDE, frame);
    return Array.from({ length: CAPTURE }, (_, i) =>
      this.at(last - (CAPTURE - 1 - i) * STRIDE).slice(),
    );
  }

  /** Compute live 2048-pt FFT spectrum, emergent pitch, H2/H3 ratios, HNR, and SPL from audio. */
  analyzeAudio(): SpectrumReadout {
    const n = 2048;
    const re = new Float64Array(n);
    const im = new Float64Array(n);
    let mean = 0;
    for (let i = 0; i < n; i++) mean += this.recentAudio[(this.recentPos + i) & 2047]!;
    mean /= n;
    let rmsSq = 0;
    for (let i = 0; i < n; i++) {
      const v = this.recentAudio[(this.recentPos + i) & 2047]! - mean;
      rmsSq += v * v;
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
      re[i] = v * w;
    }
    const rms = Math.sqrt(rmsSq / n);
    const splDb = rms > 1e-6 ? 20 * Math.log10(rms / 20e-6) : 0;

    fftRadix2(re, im);

    const binHz = RATE / n; // 23.4375 Hz/bin
    const maxHz = 6000;
    const displayBins = Math.min(n / 2, Math.ceil(maxHz / binHz));
    const binsDb = new Float32Array(displayBins);
    const mag = new Float64Array(n / 2);

    let peakBin = 0;
    let peakMag = 0;
    const minPitchBin = Math.floor(420 / binHz);
    const maxPitchBin = Math.ceil(2500 / binHz);

    for (let k = 0; k < n / 2; k++) {
      const m = Math.hypot(re[k]!, im[k]!) / (n * 0.25);
      mag[k] = m;
      if (k < displayBins) {
        binsDb[k] = 20 * Math.log10(Math.max(m, 1e-6));
      }
      if (k >= minPitchBin && k <= maxPitchBin && m > peakMag) {
        peakMag = m;
        peakBin = k;
      }
    }

    if (rms < 0.004 || peakMag < 0.002) {
      return { binsDb, maxHz, pitchHz: 0, hnrDb: 0, h2Db: -60, h3Db: -60, splDb };
    }

    // Subharmonic check (if radiation +6 dB/oct makes H2 or H3 beat H1 momentarily).
    let fundBin = peakBin;
    if (peakBin * binHz > 950) {
      const b2 = Math.round(peakBin / 2);
      const b3 = Math.round(peakBin / 3);
      const m2 = Math.max(mag[b2 - 1] ?? 0, mag[b2] ?? 0, mag[b2 + 1] ?? 0);
      const m3 = b3 >= minPitchBin ? Math.max(mag[b3 - 1] ?? 0, mag[b3] ?? 0, mag[b3 + 1] ?? 0) : 0;
      if (m3 > 0.35 * peakMag && m3 > m2) fundBin = b3;
      else if (m2 > 0.35 * peakMag) fundBin = b2;
    }

    // Parabolic interpolation on log-magnitude for crisp pitch readout.
    const a = Math.log(Math.max(mag[fundBin - 1] ?? 1e-9, 1e-9));
    const b = Math.log(Math.max(mag[fundBin] ?? 1e-9, 1e-9));
    const c = Math.log(Math.max(mag[fundBin + 1] ?? 1e-9, 1e-9));
    const denom = a - 2 * b + c;
    const delta = Math.abs(denom) > 1e-9 ? Math.max(-0.5, Math.min(0.5, 0.5 * (a - c) / denom)) : 0;
    const pitchHz = (fundBin + delta) * binHz;

    const peakNear = (f: number) => {
      const idx = Math.round(f / binHz);
      if (idx <= 1 || idx >= n / 2 - 1) return 1e-9;
      return Math.max(mag[idx - 1]!, mag[idx]!, mag[idx + 1]!);
    };
    const h1 = Math.max(peakNear(pitchHz), 1e-9);
    const h2Db = 20 * Math.log10(Math.max(peakNear(2 * pitchHz), 1e-9) / h1);
    const h3Db = 20 * Math.log10(Math.max(peakNear(3 * pitchHz), 1e-9) / h1);

    let harmP = 0;
    let noiseP = 0;
    const hiBin = Math.min(n / 2 - 1, Math.floor(10_000 / binHz));
    for (let k = 4; k <= hiBin; k++) {
      const p = mag[k]! * mag[k]!;
      const fk = k * binHz;
      const mult = Math.round(fk / pitchHz);
      const isHarm = mult >= 1 && mult <= 14 && Math.abs(fk - mult * pitchHz) <= 2.2 * binHz;
      if (isHarm) harmP += p;
      else noiseP += p;
    }
    const hnrDb = 10 * Math.log10(Math.max(harmP, 1e-18) / Math.max(noiseP, 1e-18));

    return { binsDb, maxHz, pitchHz, hnrDb, h2Db, h3Db, splDb };
  }

  wav(): Blob {
    const count = Math.min(this.recorded, this.pcm.length);
    const bytes = new ArrayBuffer(44 + 2 * count);
    const view = new DataView(bytes);
    const word = (i: number, x: number) => view.setUint16(i, x, true);
    const long = (i: number, x: number) => view.setUint32(i, x, true);
    const tag = (i: number, s: string) =>
      new Uint8Array(bytes, i, s.length).set(new TextEncoder().encode(s));
    tag(0, "RIFF");
    long(4, bytes.byteLength - 8);
    tag(8, "WAVEfmt ");
    long(16, 16);
    word(20, 1);
    word(22, 1);
    long(24, RATE);
    long(28, RATE * 2);
    word(32, 2);
    word(34, 16);
    tag(36, "data");
    long(40, 2 * count);
    for (let i = 0; i < count; i++) {
      const raw = this.pcm[(this.recorded - count + i) % this.pcm.length]! / 2.5;
      const s = Math.max(-1, Math.min(1, raw));
      view.setInt16(44 + 2 * i, Math.round(s * 32767), true);
    }
    return new Blob([bytes], { type: "audio/wav" });
  }
}

function fftRadix2(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j]!, re[i]!];
      [im[i], im[j]] = [im[j]!, im[i]!];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wCos = Math.cos(ang);
    const wSin = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wr = 1;
      let wi = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const uR = re[i + k]!;
        const uI = im[i + k]!;
        const vR = re[i + k + half]! * wr - im[i + k + half]! * wi;
        const vI = re[i + k + half]! * wi + im[i + k + half]! * wr;
        re[i + k] = uR + vR;
        im[i + k] = uI + vI;
        re[i + k + half] = uR - vR;
        im[i + k + half] = uI - vI;
        const nextWr = wr * wCos - wi * wSin;
        wi = wr * wSin + wi * wCos;
        wr = nextWr;
      }
    }
  }
}

export class WhistleEngine {
  private preview: WasmExports;
  private context?: AudioContext;
  private node?: AudioWorkletNode;
  private ready?: Promise<void>;
  private serial = 0;
  private pendingRelease = 0;
  private current: PlayerConfig = {
    flags: 0,
    pressure: 92,
    useManualPressure: false,
    labiumOffset: 0.000055,
    breathGain: 1.0,
    vibrato: 0.03,
  };
  readonly history = new WhistleHistory();
  played = (_index: number) => {};
  failed = (_err: unknown) => {};

  private constructor(private module: WebAssembly.Module) {
    this.preview = new WebAssembly.Instance(module, {}).exports as unknown as WasmExports;
  }

  static async load(): Promise<WhistleEngine> {
    const res = await fetch(wasmUrl);
    if (!res.ok) throw Error("Missing whistle.wasm");
    return new WhistleEngine(await WebAssembly.compile(await res.arrayBuffer()));
  }

  configure(cfg: PlayerConfig): { geometry: WhistleGeometry; csgSlice: CsgSlice } {
    this.current = cfg;
    this.node?.port.postMessage({ type: "player", ...cfg });
    const s = this.preview;
    const offset = s.whistle_init(cfg.flags, 0.5, cfg.labiumOffset, cfg.breathGain);
    if (!offset) throw Error("Tin whistle geometry initialization refused.");
    const hdr = new Float32Array(s.memory.buffer, offset, 28);
    if (hdr[0] !== 1 || hdr[1] !== RATE || hdr[2] !== BLOCK || hdr[4] !== WIDTH) {
      throw Error("Unexpected whistle.wasm ABI header.");
    }
    const holeFloats = new Float32Array(s.memory.buffer, offset + 28 * 4, HOLES * 4);
    const holes: WhistleHole[] = Array.from({ length: HOLES }, (_, j) => ({
      x: holeFloats[4 * j]!,
      radius: holeFloats[4 * j + 1]!,
      chimney: holeFloats[4 * j + 2]!,
      bore: holeFloats[4 * j + 3]!,
    }));
    const geometry: WhistleGeometry = {
      length: hdr[8]!,
      boreRadius: hdr[9]!,
      brassOuterRadius: hdr[10]!,
      wallThickness: hdr[11]!,
      brassLength: hdr[12]!,
      brassInserted: hdr[13]!,
      mouthpieceLength: hdr[14]!,
      flueWidth: hdr[15]!,
      flueDepthEntry: hdr[16]!,
      flueDepthExit: hdr[17]!,
      flueLength: hdr[18]!,
      windowLength: hdr[19]!,
      windowWidth: hdr[20]!,
      windowWall: hdr[21]!,
      wedgeUpperLength: hdr[22]!,
      wedgeAngleRad: hdr[23]!,
      pocketLength: hdr[24]!,
      yLabium: hdr[25]!,
      labiumOffset: hdr[26]!,
      xBrassStart: hdr[27]!,
      holes,
    };

    // Sample the exact Rust 3D CSG F-rep sagittal slice around the mouthpiece & labium!
    const nx = 220;
    const ny = 88;
    const x0 = -0.029;
    const x1 = 0.026;
    const y0 = -0.010;
    const y1 = 0.012;
    const slicePtr = s.whistle_csg_slice(x0, x1, y0, y1, nx, ny);
    const data = slicePtr
      ? new Uint8Array(s.memory.buffer, slicePtr, nx * ny).slice()
      : new Uint8Array(nx * ny);

    return { geometry, csgSlice: { nx, ny, x0, x1, y0, y1, data } };
  }

  /** Run a silent offline preview of `noteIndex` directly in WASM to populate initial visuals. */
  demo(noteIndex: number): { capture: Float32Array[]; spectrum: SpectrumReadout } {
    const s = this.preview;
    const hist = new WhistleHistory();
    s.whistle_init(this.current.flags, 0.5, this.current.labiumOffset, this.current.breathGain);
    const note = NOTES[noteIndex]!;
    const p = this.current.useManualPressure ? this.current.pressure : note.pressurePa;
    for (let i = 0; i < 120; i++) {
      const offset = s.whistle_block(
        note.mask,
        p,
        this.current.labiumOffset,
        i < 5 ? 0.85 : 0.0,
        this.current.vibrato,
        this.current.breathGain,
      );
      if (!offset) throw Error("Preview gesture refused.");
      hist.insert(
        i * BLOCK,
        new Float32Array(s.memory.buffer, offset, BLOCK + (BLOCK / STRIDE) * WIDTH),
        false,
      );
    }
    return { capture: hist.capture(Infinity), spectrum: hist.analyzeAudio() };
  }

  player(cfg: PlayerConfig): void {
    this.current = cfg;
    this.node?.port.postMessage({ type: "player", ...cfg });
  }

  frame(): number {
    const ctx = this.context;
    if (!ctx) return 0;
    return (ctx.getOutputTimestamp?.().contextTime || ctx.currentTime) * RATE;
  }

  private async connect(ctx: AudioContext): Promise<void> {
    if (!ctx.audioWorklet) throw Error("AudioWorklet requires HTTPS or localhost.");
    const blob = URL.createObjectURL(new Blob([workletSource], { type: "application/javascript" }));
    try {
      await ctx.audioWorklet.addModule(blob);
    } finally {
      URL.revokeObjectURL(blob);
    }
    const node = new AudioWorkletNode(ctx, "frankensim-tin-whistle", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: { module: this.module, ...this.current },
    });
    node.port.onmessage = ({ data }) => {
      if (data.type === "frame") {
        this.history.insert(data.at, data.packet, true);
      } else if (data.type === "played" && data.serial === this.serial) {
        this.played(data.index);
      }
    };
    node.onprocessorerror = () => this.failed(Error("Tin whistle audio thread stopped."));
    node.connect(ctx.destination);
    this.node = node;
  }

  async start(events: GestureEvent[]): Promise<void> {
    const serial = ++this.serial;
    if (!this.context) {
      const ctx = new AudioContext({ sampleRate: RATE, latencyHint: "interactive" });
      if (ctx.sampleRate !== RATE) {
        await ctx.close();
        throw Error(`Expected 48 kHz audio clock, got ${ctx.sampleRate} Hz.`);
      }
      this.context = ctx;
      this.ready = this.connect(ctx).catch((err) => {
        this.context = undefined;
        this.ready = undefined;
        ctx.close();
        throw err;
      });
    }
    await this.ready;
    if (this.context.state === "suspended") await this.context.resume();
    if (serial !== this.serial) return;
    const resolved = events.map((ev) => {
      if (ev.index < 0) return { frame: ev.frame, index: -1 };
      const note = NOTES[ev.index]!;
      return {
        frame: ev.frame,
        index: ev.index,
        mask: ev.mask ?? note.mask,
        pressure: ev.pressure ?? note.pressurePa,
        slur: Boolean(ev.slur),
        scale: ev.scale ?? 1.0,
        tongueMs: ev.tongueMs,
        silentUi: Boolean(ev.silentUi),
      };
    });
    this.node!.port.postMessage({ type: "play", serial, events: resolved });
    if (this.pendingRelease === serial) {
      this.node!.port.postMessage({ type: "release", serial });
    }
  }

  /** Trigger a genuine Irish finger ornament (Cut, Tap, or Roll) on the held note! */
  ornament(kind: "cut" | "tap" | "roll", noteIndex: number): void {
    if (!this.node) return;
    const note = NOTES[noteIndex]!;
    const baseMask = note.mask;
    const p = note.pressurePa;
    // Find highest closed hole to briefly lift (Cut) and lowest open hole to briefly strike (Tap).
    let cutMask = baseMask;
    for (let bit = 5; bit >= 0; bit--) {
      if ((baseMask & (1 << bit)) === 0) {
        cutMask = baseMask | (1 << bit);
        break;
      }
    }
    let tapMask = baseMask;
    for (let bit = 0; bit < 6; bit++) {
      if ((baseMask & (1 << bit)) !== 0) {
        tapMask = baseMask & ~(1 << bit);
        break;
      }
    }
    // Fall back to bottom hole tap if all holes are closed (D5 -> brief breath dip/tap).
    const ms = (t: number) => Math.round((t / 1000) * RATE);
    let steps: GestureEvent[];
    if (kind === "cut") {
      steps = [
        { frame: 0, index: noteIndex, mask: cutMask, pressure: p * 1.04, slur: true, silentUi: true },
        { frame: ms(36), index: noteIndex, mask: baseMask, pressure: p, slur: true, silentUi: true },
      ];
    } else if (kind === "tap") {
      steps = [
        { frame: 0, index: noteIndex, mask: tapMask, pressure: p * 0.94, slur: true, silentUi: true },
        { frame: ms(36), index: noteIndex, mask: baseMask, pressure: p, slur: true, silentUi: true },
      ];
    } else {
      // Classic Irish long roll: Cut -> Main -> Tap -> Main!
      steps = [
        { frame: 0, index: noteIndex, mask: cutMask, pressure: p * 1.05, slur: true, silentUi: true },
        { frame: ms(34), index: noteIndex, mask: baseMask, pressure: p, slur: true, silentUi: true },
        { frame: ms(105), index: noteIndex, mask: tapMask, pressure: p * 0.94, slur: true, silentUi: true },
        { frame: ms(142), index: noteIndex, mask: baseMask, pressure: p, slur: true, silentUi: true },
      ];
    }
    this.node.port.postMessage({ type: "ornament", steps });
  }

  release(): void {
    this.pendingRelease = this.serial;
    this.node?.port.postMessage({ type: "release", serial: this.serial });
  }

  stop(): void {
    this.serial++;
    this.node?.port.postMessage({ type: "stop" });
  }

  reset(): void {
    this.serial++;
    this.node?.port.postMessage({ type: "reset", ...this.current });
  }
}
