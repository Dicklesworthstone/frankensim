import wasmUrl from "./aeroacoustic.wasm?url";
import workletSource from "./whistle.worklet.js?raw";
import clareDFsim from "../../../../data/instruments/descriptions/tin-whistle/clare-d-davies2006.fsim?raw";
import lowGFsim from "../../../../data/instruments/descriptions/tin-whistle/low-g-whistle.fsim?raw";
import organC5Fsim from "../../../../data/instruments/descriptions/tin-whistle/organ-pipe-c5.fsim?raw";

export interface DeviceCatalogEntry {
  id: string;
  label: string;
  subtitle: string;
  fsim: string;
}

export const DEVICE_CATALOG: DeviceCatalogEntry[] = [
  {
    id: "clare-d",
    label: "Clare D Tin Whistle (Davies 2006)",
    subtitle: "clare-d-davies2006.fsim · 267.3 mm · 6 ports · 0.30 mm brass",
    fsim: clareDFsim,
  },
  {
    id: "low-g",
    label: "Low G Brass Whistle (6-Hole Proof)",
    subtitle: "low-g-whistle.fsim · 403.0 mm · 6 ports · 0.40 mm brass",
    fsim: lowGFsim,
  },
  {
    id: "organ-c5",
    label: "Open C5 Flue Organ Pipe (0-Port Proof)",
    subtitle: "organ-pipe-c5.fsim · 274.0 mm · 0 ports · 20 mm bore",
    fsim: organC5Fsim,
  },
];

export interface DevicePreset {
  name: string;
  register: number;
  mask: number;
  pressurePa: number;
  nominalHz: number;
  shortcut: string;
  note?: string;
}

export interface PlayerConfig {
  fsim: string;
  flags: number;
  pressure: number;
  useManualPressure: boolean;
  edgeOffset: number; // meters
  turbGain: number;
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

export interface SidePortGeom {
  x: number;
  radius: number;
  chimney: number;
  bore: number;
}

export interface DeviceTelemetryLayout {
  width: number;
  boreNodes: number;
  jetPoints: number;
  portCount: number;
  boreStart: number;
  jetStart: number;
  liftStart: number;
  portFlowStart: number;
  micIdx: number;
  halfWidthIdx: number;
}

export interface DeviceGeometry {
  name: string;
  layout: DeviceTelemetryLayout;
  length: number;
  boreRadius: number;
  outerRadius: number;
  wallThickness: number;
  tubeLength: number;
  collarOverlap: number;
  headLength: number;
  channelWidth: number;
  channelDepthEntry: number;
  channelDepthExit: number;
  channelLength: number;
  cutupLength: number;
  apertureWidth: number;
  apertureWall: number;
  wedgeLength: number;
  wedgeAngleRad: number;
  stubLength: number;
  edgeY: number;
  edgeOffset: number;
  tubeStart: number;
  ports: SidePortGeom[];
  presets: DevicePreset[];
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

interface GenericWasmExports {
  memory: WebAssembly.Memory;
  device_alloc(len: number): number;
  device_load_fsim(len: number, flags: number): number;
  device_header_ptr(): number;
  device_last_error_ptr(): number;
  device_last_error_len(): number;
  device_preset_count(): number;
  device_preset_mask(index: number): number;
  device_preset_drive(index: number): number;
  device_csg_slice(x0: number, x1: number, y0: number, y1: number, nx: number, ny: number): number;
  device_step_block(
    openMask: number,
    drivePa: number,
    edgeOffsetM: number,
    articulation: number,
    vibrato: number,
    turbGain: number,
  ): number;
}

export const RATE = 48_000;
export const BLOCK = 128;
export const STRIDE = 8;
export const SCALARS = 16;
export const CAPTURE = 256;

const SHORTCUTS = "asdfghjkl;";

/** Extract display name & declarative `(preset ...)` clauses from any `.fsim` file. */
export function parseFsimMetadata(fsim: string): { name: string; presets: DevicePreset[] } {
  const nameMatch = fsim.match(/\(device\s+"([^"]+)"/);
  const name = nameMatch ? nameMatch[1]! : "Aeroacoustic Device";
  const presets: DevicePreset[] = [];
  const regCounters = new Map<number, number>();

  for (const line of fsim.split(/\r?\n/)) {
    const trimmed = line.replace(/;.*$/, "").trim();
    if (!trimmed.startsWith("(preset ")) continue;
    const labelM = trimmed.match(/\(preset\s+"([^"]+)"/);
    if (!labelM) continue;
    const regM = trimmed.match(/:register\s+(\d+)/);
    const maskM = trimmed.match(/:open-mask\s+(0b[01]+|0x[0-9a-fA-F]+|\d+)/);
    const driveM = trimmed.match(/:drive\s+([0-9.]+)(k?Pa)?/);
    const refM = trimmed.match(/:reference-hz\s+([0-9.]+)(k?Hz)?/);
    const noteM = trimmed.match(/:note\s+"([^"]+)"/);

    const register = regM ? Number(regM[1]) : 1;
    const rawMask = maskM ? maskM[1]! : "0";
    const mask = rawMask.startsWith("0b")
      ? parseInt(rawMask.slice(2), 2)
      : rawMask.startsWith("0x")
        ? parseInt(rawMask.slice(2), 16)
        : Number(rawMask);
    const driveScale = driveM?.[2] === "kPa" ? 1000 : 1;
    const pressurePa = driveM ? Number(driveM[1]) * driveScale : 100;
    const refScale = refM?.[2] === "kHz" ? 1000 : 1;
    const nominalHz = refM ? Number(refM[1]) * refScale : 0;

    const slot = regCounters.get(register) ?? 0;
    regCounters.set(register, slot + 1);

    presets.push({
      name: labelM[1]!,
      register,
      mask,
      pressurePa,
      nominalHz,
      shortcut: SHORTCUTS[slot] ?? "",
      note: noteM?.[1],
    });
  }
  return { name, presets };
}

export interface SpectrumReadout {
  binsDb: Float32Array;
  maxHz: number;
  pitchHz: number;
  hnrDb: number;
  h2Db: number;
  h3Db: number;
  splDb: number;
}

/** Dynamic-width telemetry & audio ring buffer synchronized on the AudioContext clock. */
export class DeviceHistory {
  private width = 166;
  private data = new Float32Array(4096 * 166);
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

  reconfigureWidth(newWidth: number): void {
    if (newWidth !== this.width) {
      this.width = newWidth;
      this.data = new Float32Array(4096 * newWidth);
    }
    this.first = 0;
    this.end = 0;
    this.recentAudio.fill(0);
    this.recentPos = 0;
    this.last = undefined;
  }

  insert(frame: number, block: Float32Array, save: boolean): void {
    const expectedLen = BLOCK + (BLOCK / STRIDE) * this.width;
    if (block.length !== expectedLen) return;
    if (save && this.recorded && frame > this.end) {
      const gap = Math.min(frame - this.end, this.pcm.length);
      const i = this.recorded % this.pcm.length;
      this.pcm.fill(0, i, Math.min(this.pcm.length, i + gap));
      if (i + gap > this.pcm.length) this.pcm.fill(0, 0, i + gap - this.pcm.length);
      this.recorded += gap;
    }
    this.last = undefined;
    if (frame !== this.end) this.first = frame;
    const index = (((Math.floor(frame / STRIDE) % 4096) + 4096) % 4096) * this.width;
    this.data.set(block.subarray(BLOCK), index);
    this.end = frame + BLOCK;
    this.first = Math.max(this.first, this.end - 4096 * STRIDE);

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
    const ptr = (((Math.floor(clamped / STRIDE) % 4096) + 4096) % 4096) * this.width;
    if (this.last?.byteOffset === ptr * 4 && this.last.length === this.width) return this.last;
    return (this.last = this.data.subarray(ptr, ptr + this.width));
  }

  capture(frame: number): Float32Array[] {
    const last = Math.min(this.end - STRIDE, frame);
    return Array.from({ length: CAPTURE }, (_, i) =>
      this.at(last - (CAPTURE - 1 - i) * STRIDE).slice(),
    );
  }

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

    const binHz = RATE / n;
    const maxHz = 6000;
    const displayBins = Math.min(n / 2, Math.ceil(maxHz / binHz));
    const binsDb = new Float32Array(displayBins);
    const mag = new Float64Array(n / 2);

    let peakBin = 0;
    let peakMag = 0;
    const minPitchBin = Math.floor(260 / binHz);
    const maxPitchBin = Math.ceil(2500 / binHz);

    for (let k = 0; k < n / 2; k++) {
      const m = Math.hypot(re[k]!, im[k]!) / (n * 0.25);
      mag[k] = m;
      if (k < displayBins) binsDb[k] = 20 * Math.log10(Math.max(m, 1e-6));
      if (k >= minPitchBin && k <= maxPitchBin && m > peakMag) {
        peakMag = m;
        peakBin = k;
      }
    }

    if (rms < 0.004 || peakMag < 0.002) {
      return { binsDb, maxHz, pitchHz: 0, hnrDb: 0, h2Db: -60, h3Db: -60, splDb };
    }

    let fundBin = peakBin;
    if (peakBin * binHz > 720) {
      const b2 = Math.round(peakBin / 2);
      const b3 = Math.round(peakBin / 3);
      const m2 = Math.max(mag[b2 - 1] ?? 0, mag[b2] ?? 0, mag[b2 + 1] ?? 0);
      const m3 = b3 >= minPitchBin ? Math.max(mag[b3 - 1] ?? 0, mag[b3] ?? 0, mag[b3 + 1] ?? 0) : 0;
      if (m3 > 0.35 * peakMag && m3 > m2) fundBin = b3;
      else if (m2 > 0.35 * peakMag) fundBin = b2;
    }

    const a = Math.log(Math.max(mag[fundBin - 1] ?? 1e-9, 1e-9));
    const b = Math.log(Math.max(mag[fundBin] ?? 1e-9, 1e-9));
    const c = Math.log(Math.max(mag[fundBin + 1] ?? 1e-9, 1e-9));
    const denom = a - 2 * b + c;
    const delta = Math.abs(denom) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / denom)) : 0;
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
    const bytes = new ArrayBuffer(44 + 4 * count);
    const view = new DataView(bytes);
    const word = (i: number, x: number) => view.setUint16(i, x, true);
    const long = (i: number, x: number) => view.setUint32(i, x, true);
    const tag = (i: number, s: string) =>
      new Uint8Array(bytes, i, s.length).set(new TextEncoder().encode(s));
    tag(0, "RIFF");
    long(4, bytes.byteLength - 8);
    tag(8, "WAVEfmt ");
    long(16, 16);
    word(20, 3); // IEEE float, retain the pressure even outside nominal full scale
    word(22, 1);
    long(24, RATE);
    long(28, RATE * 4);
    word(32, 4);
    word(34, 32);
    tag(36, "data");
    long(40, 4 * count);
    for (let i = 0; i < count; i++) {
      const s = this.pcm[(this.recorded - count + i) % this.pcm.length]! / 2.5;
      view.setFloat32(44 + 4 * i, s, true);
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

export class AeroacousticEngine {
  private preview: GenericWasmExports;
  private context?: AudioContext;
  private node?: AudioWorkletNode;
  private ready?: Promise<void>;
  private serial = 0;
  private pendingRelease = 0;
  private encoder = new TextEncoder();
  private fsimBytes = new Uint8Array(0);
  private current: PlayerConfig = {
    fsim: clareDFsim,
    flags: 0,
    pressure: 92,
    useManualPressure: false,
    edgeOffset: 0.000055,
    turbGain: 1.0,
    vibrato: 0.03,
  };
  private activeGeometry?: DeviceGeometry;
  readonly history = new DeviceHistory();
  played = (_index: number) => {};
  failed = (_err: unknown) => {};

  private constructor(private module: WebAssembly.Module) {
    this.preview = new WebAssembly.Instance(module, {}).exports as unknown as GenericWasmExports;
  }

  static async load(): Promise<AeroacousticEngine> {
    const res = await fetch(wasmUrl);
    if (!res.ok) throw Error("Missing aeroacoustic.wasm");
    return new AeroacousticEngine(await WebAssembly.compile(await res.arrayBuffer()));
  }

  private loadIntoPreview(bytes: Uint8Array, flags: number): number {
    const s = this.preview;
    const ptr = s.device_alloc(bytes.length);
    new Uint8Array(s.memory.buffer, ptr, bytes.length).set(bytes);
    const hdrPtr = s.device_load_fsim(bytes.length, flags);
    if (!hdrPtr) {
      const ePtr = s.device_last_error_ptr();
      const eLen = s.device_last_error_len();
      const msg = eLen
        ? new TextDecoder().decode(new Uint8Array(s.memory.buffer, ePtr, eLen))
        : "Generic aeroacoustic engine refused .fsim file.";
      throw Error(msg);
    }
    return hdrPtr;
  }

  configure(cfg: PlayerConfig, forceReload = false): { geometry: DeviceGeometry; csgSlice: CsgSlice } {
    this.current = cfg;
    const bytes = this.encoder.encode(cfg.fsim);
    this.fsimBytes = bytes;
    const hdrPtr = this.loadIntoPreview(bytes, cfg.flags);
    const s = this.preview;
    const hdr = new Float32Array(s.memory.buffer, hdrPtr, 28);
    if (hdr[0] !== 2 || hdr[1] !== RATE || hdr[2] !== BLOCK) {
      throw Error("Unexpected aeroacoustic.wasm ABI header.");
    }

    const width = hdr[4]!;
    const boreNodes = hdr[5]! + 1;
    const jetPoints = hdr[6]! + 1;
    const portCount = hdr[7]!;
    const boreStart = SCALARS;
    const jetStart = boreStart + boreNodes;
    const liftStart = jetStart + jetPoints;
    const portFlowStart = liftStart + portCount;
    const micIdx = portFlowStart + portCount;
    const halfWidthIdx = micIdx + 1;

    const layout: DeviceTelemetryLayout = {
      width,
      boreNodes,
      jetPoints,
      portCount,
      boreStart,
      jetStart,
      liftStart,
      portFlowStart,
      micIdx,
      halfWidthIdx,
    };

    const portFloats = new Float32Array(s.memory.buffer, hdrPtr + 28 * 4, portCount * 4);
    const ports: SidePortGeom[] = Array.from({ length: portCount }, (_, j) => ({
      x: portFloats[4 * j]!,
      radius: portFloats[4 * j + 1]!,
      chimney: portFloats[4 * j + 2]!,
      bore: portFloats[4 * j + 3]!,
    }));
    const meta = parseFsimMetadata(cfg.fsim);

    const geometry: DeviceGeometry = {
      name: meta.name,
      layout,
      length: hdr[8]!,
      boreRadius: hdr[9]!,
      outerRadius: hdr[10]!,
      wallThickness: hdr[11]!,
      tubeLength: hdr[12]!,
      collarOverlap: hdr[13]!,
      headLength: hdr[14]!,
      channelWidth: hdr[15]!,
      channelDepthEntry: hdr[16]!,
      channelDepthExit: hdr[17]!,
      channelLength: hdr[18]!,
      cutupLength: hdr[19]!,
      apertureWidth: hdr[20]!,
      apertureWall: hdr[21]!,
      wedgeLength: hdr[22]!,
      wedgeAngleRad: hdr[23]!,
      stubLength: hdr[24]!,
      edgeY: hdr[25]!,
      edgeOffset: hdr[26]!,
      tubeStart: hdr[27]!,
      ports,
      presets: meta.presets,
    };

    this.activeGeometry = geometry;
    this.history.reconfigureWidth(width);
    this.node?.port.postMessage({
      type: "player",
      fsimBytes: forceReload ? bytes : undefined,
      flags: cfg.flags,
      pressure: cfg.pressure,
      useManualPressure: cfg.useManualPressure,
      edgeOffset: cfg.edgeOffset,
      turbGain: cfg.turbGain,
      vibrato: cfg.vibrato,
      forceReload,
    });

    // Rasterize the compiled Rust 3D CSG F-rep sagittal slice cleanly framed around this device's head!
    const nx = 220;
    const ny = 88;
    const x0 = -(0.5 * geometry.cutupLength + geometry.channelLength + 0.002);
    const x1 = Math.max(0.024, geometry.tubeStart + 0.016);
    const rHead = geometry.boreRadius + geometry.apertureWall;
    const y0 = -(rHead + 0.0018);
    const y1 = rHead + 0.0032;
    const slicePtr = s.device_csg_slice(x0, x1, y0, y1, nx, ny);
    const data = slicePtr
      ? new Uint8Array(s.memory.buffer, slicePtr, nx * ny).slice()
      : new Uint8Array(nx * ny);

    return { geometry, csgSlice: { nx, ny, x0, x1, y0, y1, data } };
  }

  demo(presetIndex: number): { capture: Float32Array[]; spectrum: SpectrumReadout } {
    const geom = this.activeGeometry!;
    const s = this.preview;
    const hist = new DeviceHistory();
    hist.reconfigureWidth(geom.layout.width);
    this.loadIntoPreview(this.fsimBytes, this.current.flags);
    const preset = geom.presets[presetIndex] ?? geom.presets[0]!;
    const p = this.current.useManualPressure ? this.current.pressure : preset.pressurePa;
    const blockLen = BLOCK + (BLOCK / STRIDE) * geom.layout.width;
    for (let i = 0; i < 120; i++) {
      const offset = s.device_step_block(
        preset.mask,
        p,
        this.current.edgeOffset,
        i < 5 ? 0.85 : 0.0,
        this.current.vibrato,
        this.current.turbGain,
      );
      if (!offset) throw Error("Preview gesture refused.");
      hist.insert(i * BLOCK, new Float32Array(s.memory.buffer, offset, blockLen), false);
    }
    return { capture: hist.capture(Infinity), spectrum: hist.analyzeAudio() };
  }

  player(cfg: PlayerConfig): void {
    this.current = cfg;
    this.node?.port.postMessage({
      type: "player",
      flags: cfg.flags,
      pressure: cfg.pressure,
      useManualPressure: cfg.useManualPressure,
      edgeOffset: cfg.edgeOffset,
      turbGain: cfg.turbGain,
      vibrato: cfg.vibrato,
    });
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
    const node = new AudioWorkletNode(ctx, "frankensim-aeroacoustic-device", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: {
        module: this.module,
        fsimBytes: this.fsimBytes,
        flags: this.current.flags,
        pressure: this.current.pressure,
        useManualPressure: this.current.useManualPressure,
        edgeOffset: this.current.edgeOffset,
        turbGain: this.current.turbGain,
        vibrato: this.current.vibrato,
      },
    });
    node.port.onmessage = ({ data }) => {
      if (data.type === "frame") this.history.insert(data.at, data.packet, true);
      else if (data.type === "played" && data.serial === this.serial) this.played(data.index);
    };
    node.onprocessorerror = () => this.failed(Error("Aeroacoustic audio thread stopped."));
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
    const presets = this.activeGeometry!.presets;
    const resolved = events.map((ev) => {
      if (ev.index < 0) return { frame: ev.frame, index: -1 };
      const p = presets[ev.index] ?? presets[0]!;
      return {
        frame: ev.frame,
        index: ev.index,
        mask: ev.mask ?? p.mask,
        pressure: ev.pressure ?? p.pressurePa,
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

  ornament(kind: "cut" | "tap" | "roll", presetIndex: number): void {
    const geom = this.activeGeometry;
    if (!this.node || !geom || geom.ports.length === 0) return;
    const p = geom.presets[presetIndex] ?? geom.presets[0]!;
    const baseMask = p.mask;
    const drive = p.pressurePa;
    const nPorts = geom.ports.length;
    let cutMask = baseMask;
    for (let bit = nPorts - 1; bit >= 0; bit--) {
      if ((baseMask & (1 << bit)) === 0) {
        cutMask = baseMask | (1 << bit);
        break;
      }
    }
    let tapMask = baseMask;
    for (let bit = 0; bit < nPorts; bit++) {
      if ((baseMask & (1 << bit)) !== 0) {
        tapMask = baseMask & ~(1 << bit);
        break;
      }
    }
    const ms = (t: number) => Math.round((t / 1000) * RATE);
    const steps: GestureEvent[] =
      kind === "cut"
        ? [
            { frame: 0, index: presetIndex, mask: cutMask, pressure: drive * 1.04, slur: true, silentUi: true },
            { frame: ms(36), index: presetIndex, mask: baseMask, pressure: drive, slur: true, silentUi: true },
          ]
        : kind === "tap"
          ? [
              { frame: 0, index: presetIndex, mask: tapMask, pressure: drive * 0.94, slur: true, silentUi: true },
              { frame: ms(36), index: presetIndex, mask: baseMask, pressure: drive, slur: true, silentUi: true },
            ]
          : [
              { frame: 0, index: presetIndex, mask: cutMask, pressure: drive * 1.05, slur: true, silentUi: true },
              { frame: ms(34), index: presetIndex, mask: baseMask, pressure: drive, slur: true, silentUi: true },
              { frame: ms(105), index: presetIndex, mask: tapMask, pressure: drive * 0.94, slur: true, silentUi: true },
              { frame: ms(142), index: presetIndex, mask: baseMask, pressure: drive, slur: true, silentUi: true },
            ];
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
    this.node?.port.postMessage({
      type: "reset",
      fsimBytes: this.fsimBytes,
      flags: this.current.flags,
      pressure: this.current.pressure,
      useManualPressure: this.current.useManualPressure,
      edgeOffset: this.current.edgeOffset,
      turbGain: this.current.turbGain,
      vibrato: this.current.vibrato,
      forceReload: true,
    });
  }
}
