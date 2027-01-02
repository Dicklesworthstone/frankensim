// Typed client for the live FrankenSim piano engine (the REDUCED REAL-TIME
// model, explicitly not the offline reference). The engine is WebAssembly in a
// module Worker (`/live/piano/worker.js`); audio flows Worker -> AudioWorklet
// sink without touching the main thread. Everything here is SI.
//
//   const context = createLiveAudioContext();              // inside a user gesture
//   const piano = await LivePianoClient.create(context);
//   piano.onSnapshot((s) => drawStrings(s.keys));
//   piano.noteOn(60, 2.5);                                  // MIDI key, hammer velocity [m/s]
//   piano.sustain(1); piano.noteOff(60);
//
// Strikes are POST-ESCAPEMENT hammer velocities in m/s. Audio samples are
// pressure [Pa] at the declared Rayleigh receiver divided by `info.fullScalePa`
// (a fixed, declared full scale: no normalization, no gain riding).

import { LIVE_BASE_URL, LiveRefusal, createLiveSink, type LiveSink } from './liveAudio';

/** The fastest blow the engine takes. MIDI velocity 127 reaches it. */
export const HAMMER_MAX_M_S = 8;

/** MIDI velocity n -> hammer speed at the strings, the recital's own map (at_string in
 * tools/steinway_player.py, op58.md). Computer-monitored grands report v = 2^((n-52)/25) m/s
 * (Goebl and Bresin, J. Acoust. Soc. Am. 114, 2273 (2003), note 11). Quiet hammers are slower
 * than that. The .12 m/s they lose is fitted: with it the partials of this piano grow with n as
 * those in recordings of three recitals do. Below .24 m/s the last ratio is kept. */
export function midiVelocityToMS(velocity: number): number {
  if (!(velocity > 0)) return 0;
  const reported = 2 ** ((Math.min(127, velocity) - 52) / 25);
  const knee = 0.24;
  return Math.min(HAMMER_MAX_M_S, reported > knee ? 1.035 * (reported - 0.12)
    : (reported * 1.035 * (knee - 0.12)) / knee);
}

/** Exactly what the live model contains; produced by the engine itself. */
export interface PianoInfo {
  model: string;
  outputChannels?: 2;
  secondMicrophoneM?: [number, number, number];
  /** Distances from the key front, thumb ... little, white then black. */
  touchStationsMm?: [number[], number[]];
  /** The loaded worker and binary both support a driven finger. */
  fingerAction?: boolean;
  /** Supports a prescribed fingertip approach as well as effort. */
  articulation?: boolean;
  /** The engine exposes the pre-escapement trajectory and live contact. */
  touchProbe?: boolean;
  damperGuide?: { strokeM: number; compressionM: number; accelerationMS2: number } | null;
  sampleRate: number;
  /** Mechanical steps per second (one per audio sample; the offline default is four). */
  mechanicalRateHz: number;
  substeps: number;
  /** Keys of the scale (88) and speaking strings attached to the bridge (234). */
  keys: number;
  speakingStrings: number;
  /** Partials held in the cold tables (all keys, all strings, up to the table ceiling). */
  tablePartials: number;
  /** Soundboard coordinates: `boardExactLowModes` exact FE modes plus bridge-response Ritz vectors. */
  boardCoordinates: number;
  boardExactLowModes: number;
  /** Lowest and highest board coordinate frequency [Hz]. */
  boardCoordinateHz: [number, number];
  /** Where the board came from and how it was reduced (the reference modules' own statement). */
  boardProvenance: string;
  /** Exact shared material gas consumed by the Rayleigh receiver. */
  acousticGas?: { temperatureK: number; pressurePa: number; densityKgM3: number; soundSpeedMS: number; gamma: number };
  /** Original canonical source identities retained through preparation and playback copies. */
  gasSourcePacks?: { species: string; nasa9: string; transport: string }[];
  /** Hammer felt law (engines built before it was reported omit it). */
  hammerLaw?: string;
  /** The loaded string-loss owner; source sections use source-kelvin-voigt. */
  stringDamping?: string;
  /** Mechanical frames covered by the enclosed spatial integral, if selected. */
  fieldFrames?: number;
  /** Actual source-state identities and section integrals installed in every playback clone. */
  stringMaterials?: {
    model: 'bonded-core-kelvin-voigt-helical-wraps';
    importedPacks: number;
    /** How tension was set: 'target-pitch', 'installed-tension' or a fraction of tensile capacity. */
    tensionPolicy: 'target-pitch' | 'installed-tension' | { yieldFraction: number };
    /** Sourced tensile-limit property every core layer is checked against. */
    limitProperty: string;
    /** True only when overstressed strings were explicitly allowed to play (non-physical). */
    nonPhysicalOverride: boolean;
    sections: Array<{
      key: number;
      /** Core layers, innermost first. */
      stateIdentities: string[];
      outerRadiiM: number[];
      /** Core plus wraps [kg/m]. */
      lineDensityKgM: number;
      axialRigidityN: number;
      flexuralRigidityNm2: number;
      viscousRigidityNm2S: number;
      omegaBandRadS: [number, number];
      /** Helical wraps (mass only), innermost first. */
      wraps: Array<{ stateIdentity: string; wireDiameterM: number; pitchM: number; lineDensityKgM: number }>;
      /** Finished radius: outermost wrap, else core [m]. */
      outerRadiusM: number;
      /** Axial force at which the governing core layer reaches its limit [N]. */
      tensileCapacityN: number;
      governingLayer: number;
      layerLimitsPa: number[];
    }>;
  } | null;
  /** String partials above this frequency are not retained [Hz]. */
  partialBandHz: number;
  maxPartialsPerString: number;
  /** Dynamic string modes granted to one sounding key (all its strings and duplex segments). */
  courseModeBudget: number;
  maxSoundingKeys: number;
  /** Dynamic string modes simulated at once; beyond it the quietest key is retired (counted). */
  maxDynamicModes: number;
  /** Quadrature points of the estimated viscous damper pad per string. */
  damperPoints: number;
  duplex: boolean;
  /** Every non-sounding string stays attached to the bridge as a quasi-static chord. */
  staticAttachment: boolean;
  /** Rayleigh half-space receiver position in the board frame [m]. */
  microphoneM: [number, number, number];
  microphoneTravelSamples: number;
  microphoneFilterDelaySamples: number;
  /** Shortest acoustic travel time plus the receiver's declared filter delay [ms]. */
  microphoneLatencyMs: number;
  microphoneMultipliesPerSample: number;
  /** Pressure that maps to sample value 1.0 [Pa]. Fixed. */
  fullScalePa: number;
  midiMaxVelocityMS: number;
  /** String display stations per key in a snapshot. */
  stations: number;
  /** Relative string energy below which a sounding (undamped / damped) string returns to the static image [J]. */
  retireRingingJ: number;
  retireDampedJ: number;
  /** Silent strings: partials up to this frequency move (0: rigid chords) [Hz], and how many there are now. */
  silentBankHz?: number;
  silentBankModes?: number;
  /** True when the complete reference string-stretching file was explicitly selected. */
  stringStretchingSelected?: boolean;
  /** Amplitude dormancy gate (dT/T tension-shift ratio; 0 disables dormancy). */
  stretchDormancyRatio?: number;
  /** Count of keys running longitudinal string waves (68 plain-steel MIDI 41-108 on built-in Model D). */
  stretchWavesKeys?: number;
  /** Count of keys kept linear (20 wound bass MIDI 21-40 on built-in Model D when plain-steel waves are on). */
  stretchLinearKeys?: number;
  /** True when complete per-key damper geometry/drag was supplied. */
  damperSpecificationSelected?: boolean;
}

/** Soundboard drawing data: FE quadrature points and bare mode shapes. */
export interface PianoBoard {
  /** Interleaved x, y [m] of every surface quadrature point. */
  xy: Float32Array;
  /** Mode shapes at those points, row-major [point][mode], 1/sqrt(kg). */
  shapes: Float32Array;
  /** Bare-board mode frequencies [Hz]. */
  modeHz: Float64Array;
}

export interface PianoKeySnapshot {
  midi: number;
  held: boolean;
  /** The key's dampers are on its strings (key up and pedal not fully down). */
  damped: boolean;
  /** Hammer crown position [m]; 0 is the undeflected string plane, rest is -0.020. */
  hammerPositionM: number;
  /** Total felt force on the strings during the last step [N]. */
  hammerForceN: number;
  /** Energy of the key's dynamic strings relative to their chords [J]. */
  relativeEnergyJ: number;
  /** Partials of the displayed (first) string, 0 when only duplex segments still ring. */
  partials: number;
  /** Dynamic speaking strings of the key. */
  strings: number;
  /** Bridge displacement under the key [m]. */
  bridgeDisplacementM: number;
  /** Transverse displacement [m] of the first string at x/L = (j + 0.5)/stations. */
  stringShapeM: Float32Array;
}

/** Energy books [J]. `residualJ` is what the books do not explain. */
export interface PianoLedger {
  inputJ: number;
  storedJ: number;
  dissipatedJ: number;
  residualJ: number;
  stringLossJ: number;
  boardLossJ: number;
  damperLossJ: number;
  /** Felt (crush and relaxation) plus shank loss. */
  hammerLossJ: number;
  catchLossJ: number;
  /** Relative string energy discarded when strings returned to the static image. */
  retiredJ: number;
  /** Numerical work of the silent-string bank's explicit exchange with the board (signed). */
  couplingJ: number;
}

export type PianoArticulation = 'natural' | 'legato' | 'detached';

/** The most recent finger stroke. Forces and compression are maxima
 * sampled on the accepted steps from initial contact to let-off. */
export interface PianoTouch {
  midi: number;
  digit: number;
  effort: number;
  /** Latest digit and key motion [m, m/s, m, m/s], load [N],
   * skin and pulp indentation [m], area [m²], flexor and extensor
   * forces [N] and passive torque [N m]. Empty after retirement. */
  contact?: Float32Array;
  /** First snapshot of this press only. Each row has time from
   * pickup [s] followed by the eleven contact fields above. */
  attack?: Float32Array;
  articulation?: PianoArticulation;
  approachMS?: number;
  hammerMS: number;
  elapsedS: number;
  motorMS: number;
  normalN: number;
  flexorN: number;
  extensorN: number;
  compressionM: number;
  depthM: number;
}

export interface PianoSnapshot {
  /** Pad and lever samples for every moving finger, oldest press first.
   * Only the most recent attack has a history, carried by touch. */
  contacts?: PianoTouch[];
  touch?: PianoTouch;
  sustain: number;
  /** Heights above the seated position in metres, indexed from MIDI 21. */
  guides?: Float32Array;
  /** Vertical travel at the reference key station [m], from A0. */
  dips?: Float32Array;
  ledger: PianoLedger;
  dynamicModes: number;
  dynamicStrings: number;
  peakPa: number;
  forcedRetirements: number;
  /** Bare soundboard modal coordinates [m sqrt(kg)]; w(x, y) = sum(shapes * coordinates). */
  boardCoordinates: Float32Array;
  keys: PianoKeySnapshot[];
  renderedFrames: number;
  /** Audio already rendered ahead of the playhead when the snapshot was taken [ms]. */
  aheadMs: number;
  raw: Float32Array;
}

export interface PianoQuality {
  courseModeBudget: number;
  partialBandHz: number;
  maxDynamicModes: number;
}

export interface PianoStats {
  type: 'stats';
  /** Audio time rendered per wall time spent rendering, over the last 250 ms. */
  realtimeFactor: number | null;
  /** Smoothed render time / audio time (1 = exactly real time). */
  load: number;
  worstChunkMs: number;
  queuedMs: number;
  targetMs: number;
  underruns: number;
  underrunFrames: number;
  /** Sounding keys, dynamic string modes and dynamic speaking strings. */
  voices: number;
  dynamicModes: number;
  dynamicStrings: number;
  peakPa: number;
  /** Samples at or above full scale (the browser clips them; nothing is limited here). */
  clippedSamples: number;
  /** Keys retired early because the mode budget was full. */
  forcedRetirements: number;
  retirements: number;
  /** Strikes withdrawn because the contact solve refused at this clock. */
  contactFailures: number;
  rebuilds: number;
  noteOns: number;
  refusedNoteOns: number;
  /** Sounding-string mechanical steps exceeding slope/strain bounds or losing positive tension. */
  stretchOutOfDomain?: number;
  renderedFrames: number;
  playedFrames: number;
  /** The limits in force for keys struck now. */
  quality: PianoQuality;
}

/** How much this computer holds at full detail, measured once before the first key. */
export interface PianoLimit {
  /** String modes that may move at once, and about how many notes that is. */
  modes: number;
  notes: number;
  /** Estimated fixed and per-note costs after a strike, as fractions of real time. */
  idle: number;
  perNote: number;
  /** Minimum budget exceeds the target load, which leaves a margin for other work. */
  short: boolean;
  /** Measured on the small sounding chord. A load above 1 missed real time. */
  probe?: { notes: number; load: number };
  /** The engine runs in an audio thread (host.js), which is served in time, not in a Worker. */
  thread?: boolean;
}

export interface PianoBenchRow {
  keys: number;
  dynamicStrings: number;
  dynamicModes: number;
  realtimeFactor: number;
  worstChunkMs: number;
  chunkMs: number;
  peakFullScale: number;
  peakPa: number;
  error: string | null;
}

/** Physical tension preparation; octave weights are ordered 2:1, 4:2, 6:3, 8:4. */
export interface PianoStretchTuning {
  concertAHz: number;
  bassOctaveWeights?: readonly number[] | Float32Array | Float64Array;
  trebleOctaveWeights?: readonly number[] | Float32Array | Float64Array;
  maxPartialHz?: number;
}

/** Perfectly bonded concentric string sections, resolved from original source packs at a fixed state. */
export interface PianoStringMaterials {
  /** Original NormalizedMaterialCardPack bytes, in geometry material_index order; 1..128, total <=16 MiB. */
  packs: Array<Uint8Array | ArrayBuffer>;
  /** frankensim-piano-materials-v2 CSV: tension and strength lines, then key,layer,outer_radius_m,wire_diameter_m,pitch_m,material_index; complete selected scale, <=256 KiB. */
  geometry: string;
  /** Exact typed temperature-axis name in every pack. */
  temperatureAxis: string;
  temperatureK: number;
  /** Source property for solid Kelvin–Voigt bending viscosity [Pa s]. */
  viscosityProperty: string;
  /** Exact cyclic-frequency-axis name in every pack. */
  frequencyAxis: string;
  frequencyHz: number;
}

/** Original canonical gas sources, explicitly associated without name lookup. */
export interface GasSourceOptions {
  components: { speciesPack: Uint8Array; nasa9Pack: Uint8Array; transportPack: Uint8Array }[];
  /** null explicitly selects no water identity; never inferred from spelling. */
  waterSpecies: string | null;
  phase: 'frozen' | 'liquid-water';
}

/** Shared constructor options for standalone playback and scheduled PianoLane playback. */
export interface PianoEngineOptions {
  /**
   * 0/undefined = the complete embedded board (32 coordinates); 1..16 = that many exact low FE modes only;
   * 48/64/96/128 = that larger reduction of the same FE slice, fetched from `live/piano/boards/`;
   * 'auto' = the keyboard's standard board, the same on every device.
   */
  boardCoordinates?: number | 'auto';
  /** Complete gen_board file. Omit boardCoordinates or use 0. */
  boardBytes?: ArrayBuffer | Uint8Array;
  courseModeBudget?: number;
  /** Omitted under live keys: measured once (`LivePianoClient.limit`). */
  maxDynamicModes?: number;
  /** Pressure mapped to 1.0 [Pa] (default 10). */
  fullScalePa?: number;
  /** Mechanical steps per audio sample, with a mechanical rate <=192 kHz. */
  substeps?: 1 | 2 | 4;
  /** Original physical SI scale CSV; omitted selects the embedded scale. */
  scaleCsv?: string;
  stretchTuning?: PianoStretchTuning;
  /** Complete reference linear/stretch/waves specification; waves require geometry-derived axial board rows. */
  stringStretching?: string;
  /** Enable reference longitudinal string waves (10 kHz axial band) on built-in Model D plain-steel keys (MIDI 41-108; wound bass MIDI 21-40 stay linear). */
  plainSteelWaves?: boolean;
  /** Complete reference pad/free specification in SI units; controls active and sympathetic strings. */
  damperSpecification?: string;
  /** T[K] P[Pa] RH, mixture T P mole|mass N SPECIES FRACTION…, or thermochemical with gasSources; resolved in Rust. */
  gas?: string;
  /** Canonical source triples for gas's thermochemical record; shared with kit atmosphere ingress. */
  gasSources?: GasSourceOptions;
  /** Canonical source data and explicit concentric geometry; no material or radius guessing. */
  stringMaterials?: PianoStringMaterials;
}

export interface LivePianoOptions extends PianoEngineOptions {
  /** Left and right Rayleigh receivers [x,y,z,x,y,z] in metres.
   * Single-rate playback in room air, optionally on an authored scale. */
  receiversM?: readonly [number, number, number, number, number, number];
  /** Prepared spatial paths in delay, mode, receiver order for this board. */
  fieldBytes?: ArrayBuffer;
  /** Select the RT-0425 contact card on a spaced pair. */
  publishedFelt?: boolean;
  /** Or the felt measured on voiced concert hammers. Needs a spaced pair and
   * a binary that names it; not together with publishedFelt. */
  voicedFelt?: boolean;
  /** A studio may offer its embedded mono piano on an older binary.
   * Missing outputChannels then identifies the unprepared fallback. */
  allowEmbeddedFallback?: boolean;
  /** During calibration keep this many simultaneous strikes at the
   * declared detail of each key, including those left ringing by the
   * pedal. A positive integer within both the key and mode budgets. */
  reserveVoices?: number;
  /** Probe the embedded four-note load after the automatic board test
   * and reduce untouched strings if necessary. Off unless requested. */
  adaptiveResonance?: boolean;
  /** Explicit undriven span [0,600] Hz. For spaced receivers, or the
   * unprepared embedded piano. Held keys stay dynamic. */
  silentBankHz?: number;
  /** Defaults to LIVE_BASE_URL (`live/<hash>/` in a build). */
  baseUrl?: string;
  destination?: AudioNode;
  /** Render-ahead target [ms] (default 18). */
  targetMs?: number;
  /** Snapshot cadence [Hz] (default 30; 0 disables). */
  snapshotHz?: number;
  /** Run the engine in the audio thread of a context that plays to no speaker,
   * where the browser offers one (public/live/piano/host.js). The samples are
   * the same; a busy computer serves that thread in time. */
  audioThread?: boolean;
}

/** What the client asks of the Worker, and of host.js in its place. */
interface EngineThread {
  onmessage: ((event: MessageEvent) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}

interface ReadyMessage {
  info: PianoInfo;
  board: PianoBoard;
  keyGeometry: Float64Array;
  initMs: number;
  limit?: PianoLimit;
}

interface Pending {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
}

const KEY_HEADER = 9;

/** Decode the flat Float32Array snapshot posted by the worker. */
export function parsePianoSnapshot(data: Float32Array, renderedFrames = 0, aheadMs = 0): PianoSnapshot {
  const keyCount = data[0] ?? 0;
  const stations = data[1] ?? 0;
  const boardModes = data[2] ?? 0;
  // The bank adds one signed exchange value after the original 18 header values.
  const header = data.length - boardModes - keyCount * (KEY_HEADER + stations);
  if (header !== 18 && header !== 19) throw new RangeError('unsupported piano snapshot layout; rebuild the piano WASM and client together');
  const at = (index: number): number => data[index] ?? 0;
  const keys: PianoKeySnapshot[] = [];
  let offset = header + boardModes;
  for (let k = 0; k < keyCount; k++) {
    keys.push({
      midi: at(offset),
      held: at(offset + 1) > 0,
      damped: at(offset + 2) > 0,
      hammerPositionM: at(offset + 3),
      hammerForceN: at(offset + 4),
      relativeEnergyJ: at(offset + 5),
      partials: at(offset + 6),
      strings: at(offset + 7),
      bridgeDisplacementM: at(offset + 8),
      stringShapeM: data.subarray(offset + KEY_HEADER, offset + KEY_HEADER + stations),
    });
    offset += KEY_HEADER + stations;
  }
  return {
    sustain: at(3),
    ledger: {
      inputJ: at(4),
      storedJ: at(5),
      dissipatedJ: at(6),
      residualJ: at(7),
      stringLossJ: at(8),
      boardLossJ: at(9),
      damperLossJ: at(10),
      hammerLossJ: at(11),
      catchLossJ: at(12),
      retiredJ: at(13),
      couplingJ: header === 19 ? at(18) : 0,
    },
    dynamicModes: at(14),
    dynamicStrings: at(15),
    peakPa: at(16),
    forcedRetirements: at(17),
    boardCoordinates: data.subarray(header, header + boardModes),
    keys,
    renderedFrames,
    aheadMs,
    raw: data,
  };
}

export class LivePianoClient {
  readonly info: PianoInfo;
  readonly board: PianoBoard;
  /** Per key: midi, speaking length [m], strike station (fraction of length), unison strings, first partial [Hz]. */
  readonly keyGeometry: Float64Array;
  /** Time the engine took to assemble the instrument in the worker [ms]. */
  readonly initMs: number;
  /** Measured at start; absent when `maxDynamicModes` was given. */
  readonly limit: PianoLimit | undefined;

  private readonly worker: EngineThread;
  private readonly sink: LiveSink;
  private readonly pending = new Map<number, Pending>();
  private readonly snapshotListeners = new Set<(snapshot: PianoSnapshot) => void>();
  private readonly statsListeners = new Set<(stats: PianoStats) => void>();
  private readonly errorListeners = new Set<(error: LiveRefusal) => void>();
  private nextId = 1;
  private lastStats: PianoStats | null = null;
  private disposed = false;

  private constructor(worker: EngineThread, sink: LiveSink, ready: ReadyMessage) {
    this.worker = worker;
    this.sink = sink;
    this.info = ready.info;
    this.board = ready.board;
    this.keyGeometry = ready.keyGeometry;
    this.initMs = ready.initMs;
    this.limit = ready.limit;
    worker.onmessage = (event: MessageEvent) => this.receive(event.data);
    worker.onerror = (event) => this.workerFailed(event);
  }

  /**
   * Load the WebAssembly engine, assemble the Model D board and the 88-key
   * string tables (about half a second) and start the silent stream.
   * `audioContext` must run at 48 kHz (see `createLiveAudioContext`).
   */
  static async create(audioContext: AudioContext, options: LivePianoOptions = {}): Promise<LivePianoClient> {
    if (options.audioThread) {
      try {
        return await LivePianoClient.open(audioContext, options);
      } catch {
        // A Worker alone asks less of the browser. A fault of the engine itself comes again there.
      }
    }
    return LivePianoClient.open(audioContext, { ...options, audioThread: false });
  }

  private static async open(audioContext: AudioContext, options: LivePianoOptions): Promise<LivePianoClient> {
    const baseUrl = options.baseUrl ?? LIVE_BASE_URL;
    const sink = await createLiveSink(audioContext, options.destination ? { baseUrl, destination: options.destination } : { baseUrl });
    let worker: EngineThread;
    try {
      worker = options.audioThread
        ? await (await import(/* @vite-ignore */ `${baseUrl}/piano/host.js`) as { openEngine(base: string, rate: number): Promise<EngineThread> })
          .openEngine(baseUrl, audioContext.sampleRate)
        : new Worker(`${baseUrl}/piano/worker.js`, { type: 'module', name: 'fs-impact-strings' }) as EngineThread;
    } catch (error) {
      sink.dispose();
      throw error;
    }
    const port = sink.createProducerPort();
    let rejectStartup!: (error: LiveRefusal) => void;
    const failed = new Promise<never>((_resolve, reject) => { rejectStartup = reject; });
    const first = new Promise<ReadyMessage>((resolve) => {
      worker.onmessage = (event: MessageEvent) => {
        const message = event.data;
        if (message?.type === 'ready') {
          resolve({ info: message.info, board: message.board, keyGeometry: message.keyGeometry ?? new Float64Array(0), initMs: message.initMs, limit: message.limit });
        }
        else if (message?.type === 'error') rejectStartup(new LiveRefusal(message.code ?? 'worker_error', message.message, message.command));
      };
      worker.onerror = (event) => {
        event.preventDefault();
        rejectStartup(new LiveRefusal('worker_error', event.message || 'the piano worker failed to load'));
      };
    });
    const { baseUrl: _baseUrl, destination: _destination, audioThread: _audioThread, ...engineOptions } = options;
    worker.postMessage({ type: 'init', sampleRate: audioContext.sampleRate, port, options: engineOptions }, [port]);
    let ready: ReadyMessage;
    try {
      ready = await Promise.race([first, failed]);
      // Ready settles before the final device resume; a worker fault must still
      // abort startup promptly while that second asynchronous step is pending.
      if (audioContext.state === 'suspended') await Promise.race([audioContext.resume(), failed]);
    } catch (error) {
      worker.terminate();
      sink.dispose();
      throw error;
    }
    return new LivePianoClient(worker, sink, ready);
  }

  private workerFailed(event: ErrorEvent): void {
    event.preventDefault();
    if (this.disposed) return;
    const refusal = new LiveRefusal('worker_failed', event.message || 'the piano worker stopped');
    const listeners = [...this.errorListeners];
    for (const pending of this.pending.values()) pending.reject(refusal);
    this.pending.clear();
    this.dispose();
    // A render fault can recur on every timer turn; stop the failed worker now.
    this.worker.terminate();
    for (const listener of listeners) listener(refusal);
  }

  private receive(message: { type?: string; [key: string]: unknown }): void {
    switch (message?.type) {
      case 'snapshot':
        if (this.snapshotListeners.size > 0) {
          const snapshot = parsePianoSnapshot(message.data as Float32Array, message.renderedFrames as number, message.aheadMs as number);
          if (message.guides instanceof Float32Array) snapshot.guides = message.guides;
          if (message.dips instanceof Float32Array) snapshot.dips = message.dips;
          if (message.touch) snapshot.touch = message.touch as PianoTouch;
          if (Array.isArray(message.contacts)) snapshot.contacts = message.contacts as PianoTouch[];
          for (const listener of this.snapshotListeners) listener(snapshot);
        }
        break;
      case 'stats':
        this.lastStats = message as unknown as PianoStats;
        for (const listener of this.statsListeners) listener(this.lastStats);
        break;
      case 'reply':
      case 'bench': {
        const pending = this.pending.get(message.id as number);
        if (pending) {
          this.pending.delete(message.id as number);
          pending.resolve(message.type === 'bench' ? message.results : message.value);
        }
        break;
      }
      case 'error': {
        const refusal = new LiveRefusal((message.code as string) ?? 'worker_error', message.message as string, message.command as string | undefined);
        const pending = message.id !== undefined ? this.pending.get(message.id as number) : undefined;
        if (pending) {
          this.pending.delete(message.id as number);
          pending.reject(refusal);
        }
        for (const listener of this.errorListeners) listener(refusal);
        break;
      }
      default:
        break;
    }
  }

  private send(name: string, ...args: unknown[]): void {
    if (!this.disposed) this.worker.postMessage({ type: 'cmd', name, args });
  }

  private request<T>(name: string, ...args: unknown[]): Promise<T> {
    if (this.disposed) return Promise.reject(new LiveRefusal('disposed', 'the piano client is disposed', name));
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (value: unknown) => void, reject });
      this.worker.postMessage({ type: 'cmd', name, args, id });
    });
  }

  /** Strike a key (MIDI 21..108) with a post-escapement hammer velocity in m/s, (0, 8]. */
  noteOn(midi: number, speedMS: number): void {
    this.send('noteOn', midi, speedMS);
  }

  /** A live press through the shared finger and key action. Effort uses
   * the controller scale (0, 4.5], with 1 = thumb and 5 = little finger. */
  pressKey(midi: number, digit: number, effort: number, style: PianoArticulation = 'natural'): void {
    if (style === 'natural') this.send('pressKey', midi, digit, effort);
    else this.send('pressKey', midi, digit, effort, style === 'legato' ? 1 : 2);
  }

  /** The same press by a player who has practised it: the contraction is the one that throws the
   * hammer at this speed in m/s, (0, 8]. The reply's touch reports the speed that was reached. */
  strikeKey(midi: number, digit: number, hammerMS: number, style: PianoArticulation = 'natural'): void {
    this.send('strikeKey', midi, digit, hammerMS, style === 'natural' ? 0 : style === 'legato' ? 1 : 2);
  }

  /** Strike with a MIDI velocity through the published velocity curve (midiVelocityToMS). */
  noteOnMidi(midi: number, velocity: number): void {
    if (velocity > 0) this.send('noteOn', midi, midiVelocityToMS(velocity));
    else this.send('noteOff', midi);
  }

  /** MIDI release velocity 1..127. Zero or omitted selects a normal key return. */
  noteOff(midi: number, releaseVelocity = 0): void {
    this.send('noteOff', midi, releaseVelocity);
  }

  /** Sustain pedal travel 0..1 including lost travel on a guided action. */
  sustain(value: number): void {
    this.send('sustain', Math.max(0, Math.min(1, Number(value))));
  }

  /** Sostenuto pedal: pressing it latches the dampers of the keys held down then. */
  sostenuto(on: boolean): void {
    this.send('sostenuto', on);
  }

  /** Una corda pedal: strikes from now on miss the last string of each course. */
  unaCorda(on: boolean): void {
    this.send('unaCorda', on);
  }

  /** Hold a key down without a strike: its dampers lift and its strings ring along. Release with noteOff. */
  silentKeyDown(midi: number): void {
    this.send('silentKeyDown', midi);
  }

  allNotesOff(): void {
    this.send('allNotesOff');
  }

  /** Limits for keys struck afterwards; notes already sounding keep their detail. */
  setQuality(quality: Partial<PianoQuality>): void {
    this.send('setQuality', quality);
  }

  setTargetMs(ms: number): void {
    this.send('setTargetMs', ms);
  }

  setSnapshotHz(hz: number): void {
    this.send('setSnapshotHz', hz);
  }

  /** Stiff-string partial frequencies [Hz] the live model retains for a key. */
  partials(midi: number): Promise<Float64Array> {
    return this.request<Float64Array>('partials', midi);
  }

  /** Offline speed test on a separate engine instance: real-time factor versus sounding keys. */
  bench(options: { keys?: number[]; counts?: number[]; seconds?: number; speedMS?: number; sustain?: number } = {}): Promise<PianoBenchRow[]> {
    return this.request<PianoBenchRow[]>('bench', options);
  }

  onSnapshot(listener: (snapshot: PianoSnapshot) => void): () => void {
    this.snapshotListeners.add(listener);
    return () => this.snapshotListeners.delete(listener);
  }

  onStats(listener: (stats: PianoStats) => void): () => void {
    this.statsListeners.add(listener);
    return () => this.statsListeners.delete(listener);
  }

  onError(listener: (error: LiveRefusal) => void): () => void {
    this.errorListeners.add(listener);
    return () => this.errorListeners.delete(listener);
  }

  /** Latest stats message, if any. */
  get stats(): PianoStats | null {
    return this.lastStats;
  }

  /**
   * Estimated strike-to-ear latency [ms]: audio queued ahead of the playhead,
   * the receiver's acoustic travel and filter delay, and the output device.
   * The hammer's own flight to the string (2 mm / speed) comes on top.
   */
  latencyEstimateMs(): { queuedMs: number; receiverMs: number; outputMs: number; totalMs: number } {
    const queuedMs = this.lastStats ? this.lastStats.queuedMs : 0;
    const receiverMs = this.info.microphoneLatencyMs;
    const outputMs = this.sink.deviceLatencyMs();
    return { queuedMs, receiverMs, outputMs, totalMs: queuedMs + receiverMs + outputMs };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.onmessage = null;
    this.worker.onerror = null;
    try {
      this.worker.postMessage({ type: 'cmd', name: 'dispose' });
    } catch {
      // the worker is already gone
    }
    setTimeout(() => this.worker.terminate(), 200);
    this.sink.flush();
    this.sink.dispose();
    for (const pending of this.pending.values()) pending.reject(new LiveRefusal('disposed', 'the piano client is disposed'));
    this.pending.clear();
    this.snapshotListeners.clear();
    this.statsListeners.clear();
    this.errorListeners.clear();
  }
}
