// Client for `fs-live-mix` (public/live/mix-worklet.js): several live engine Workers, each a
// lane whose audio is stamped with the frame it plays at, summed in lock-step with the
// AudioContext clock. See public/live/lane.js for the Worker side.
//
// Frames are frames of the music: the context's own until the music is held, and later by the time
// it stood still after that. `frame()` converts.

import { LIVE_BASE_URL, LIVE_SAMPLE_RATE, LiveRefusal, loadWorkletModule } from "./liveAudio";
import type { AheadLane, ClockChange, Progress, ScorePlay } from "./ahead";
import type { GasSourceOptions, PianoEngineOptions } from "./pianoClient";
export type { GasSourceOptions } from "./pianoClient";

export interface LaneStats {
  queuedFrames: number;
  /** Frames dropped because they arrived after they played (whole messages and partly late heads). */
  lateFrames: number;
  /**
   * Frames a streaming lane skipped (it fell behind and stepped ahead: its skippedFrames). A lane
   * resting between strokes is not a gap. No frame is both, so late + gap is the audio lost.
   */
  gapFrames: number;
}

export interface LiveMix {
  readonly context: AudioContext;
  readonly node: AudioWorkletNode;
  /** Join a lane: the mixer starts sending it clock ticks (attach once its Worker is ready). */
  attach(id: string, port: MessagePort): void;
  dropLane(id: string): void;
  /**
   * Stop the music now, with a 5 ms ramp, and discard every lane's audio older than `epoch`. Resolves
   * with the frame the music then stands at, for the lanes' `resync(epoch, frame, play)`.
   */
  cut(epoch: number): Promise<number>;
  /** Stop the music where it is; `go` plays on from that very sample. */
  hold(): void;
  /** Play on a few milliseconds from now; returns that context frame. */
  go(): number;
  /** While on, the mixer holds by itself rather than play past what a lane has delivered. */
  guard(on: boolean): void;
  /** The music's frame at context frame `at` (default: now), also before the last hold (output latency). */
  frame(at?: number): number;
  /** The music stopped at `frame` or left it, at context frame `at`; `short`: the lane that ran out. */
  onClock(listener: (c: ClockChange) => void): () => void;
  onStats(listener: (frame: number, lanes: Record<string, LaneStats>) => void): () => void;
  dispose(): void;
}

export async function createLiveMix(context: AudioContext, destination: AudioNode, channels = 2): Promise<LiveMix> {
  if (context.sampleRate !== LIVE_SAMPLE_RATE) {
    throw new LiveRefusal("sample_rate", `live engines render ${LIVE_SAMPLE_RATE} Hz only; this AudioContext runs at ${context.sampleRate} Hz.`);
  }
  await loadWorkletModule(context, `${LIVE_BASE_URL}/mix-worklet.js`).catch((e: unknown) => {
    throw new Error(`the live mixer could not be loaded (if the site was just updated, reload the page): ${(e as Error)?.message ?? e}`);
  });
  const node = new AudioWorkletNode(context, "fs-live-mix", { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [channels] });
  node.connect(destination);
  const listeners = new Set<(frame: number, lanes: Record<string, LaneStats>) => void>();
  const clockListeners = new Set<(c: ClockChange) => void>();
  const cuts = new Map<number, (frame: number) => void>();
  // where the music was at the last few changes; a `planned` one is this page's own guess at a coming go
  let changes: { at: number; frame: number; running: boolean; planned?: boolean }[] = [{ at: 0, frame: 0, running: true }];
  const contextFrame = () => context.currentTime * context.sampleRate;
  const frame = (at = contextFrame()): number => {
    let i = changes.length - 1;
    while (i > 0 && changes[i]!.at > at) i--;
    const c = changes[i]!;
    return c.running ? c.frame + Math.max(0, at - c.at) : c.frame;
  };
  node.port.onmessage = (e: MessageEvent<{ type: string; frame: number; lanes: Record<string, LaneStats> } & ClockChange>) => {
    const m = e.data;
    if (m?.type === "stats") for (const l of listeners) l(m.frame, m.lanes);
    else if (m?.type === "clock") {
      changes = [...changes.filter((c) => !c.planned).slice(-15), { at: m.at, frame: m.frame, running: !m.held }];
      if (m.cut !== undefined) {
        cuts.get(m.cut)?.(m.frame);
        cuts.delete(m.cut);
      }
      for (const l of clockListeners) l(m);
    }
  };
  return {
    context,
    node,
    attach(id: string, port: MessagePort): void {
      node.port.postMessage({ type: "lane", id, port }, [port]);
    },
    dropLane(id: string): void {
      node.port.postMessage({ type: "drop", id });
    },
    cut(epoch: number): Promise<number> {
      return new Promise((resolve) => {
        cuts.set(epoch, resolve);
        node.port.postMessage({ type: "cut", epoch });
      });
    },
    hold(): void {
      node.port.postMessage({ type: "hold" });
    },
    go(): number {
      // ~20 ms, on a quantum: long enough for the message to be there first. If it is not, the music
      // leaves with the message, and the clock's own report corrects this guess
      const at = Math.ceil((contextFrame() + 0.02 * context.sampleRate) / 128) * 128;
      const last = changes[changes.length - 1]!;
      if (!last.running) changes = [...changes, { at, frame: last.frame, running: true, planned: true }];
      node.port.postMessage({ type: "go", at });
      return at;
    },
    guard(on: boolean): void {
      node.port.postMessage({ type: "guard", on });
    },
    frame,
    onClock(listener) {
      clockListeners.add(listener);
      return () => clockListeners.delete(listener);
    },
    onStats(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    dispose(): void {
      listeners.clear();
      clockListeners.clear();
      for (const resolve of cuts.values()) resolve(frame());
      cuts.clear();
      node.port.postMessage({ type: "dispose" }); // the worklet closes every lane port and stops processing
      node.port.onmessage = null;
      node.disconnect();
    },
  };
}

/** The error a lane's `ready` rejects with when the lane is disposed before its Worker is ready. */
export class LaneDisposed extends Error {
  constructor(label: string) {
    super(`${label} was stopped before it was ready`);
    this.name = "LaneDisposed";
  }
}

/**
 * The Worker side of a lane: the Worker, the channel whose port2 joins the mix once the Worker is
 * ready, and a `ready` that settles exactly once. Disposing it terminates the Worker, drops the mix
 * lane, closes the channel and rejects a `ready` still pending (with LaneDisposed), so nothing waits
 * forever on a Worker that is gone and a `ready` that was already in flight is ignored.
 */
class LaneWorker<R> {
  readonly worker: Worker;
  readonly ready: Promise<R>;
  /**
   * Called once when the Worker fails after it was ready (a wasm trap mid-song: every later turn would
   * throw again, about every 10 ms, while the lane stayed silent). The lane is disposed first.
   */
  onFailure: ((e: Error) => void) | null = null;
  private readonly channel = new MessageChannel();
  private settled = false;
  private attached = false;
  private disposed = false;
  private rejectReady: (e: Error) => void = () => {};

  /** `name`: the Worker's name (devtools); `label`: how errors name it ("the snare engine"). */
  constructor(url: string, name: string, private readonly label: string, private readonly mix: LiveMix, private readonly id: string, onMessage: (m: { type: string; [k: string]: unknown }) => void) {
    try { this.worker = new Worker(url, { type: "module", name }); }
    catch (e) {
      this.channel.port1.close();
      this.channel.port2.close();
      throw e;
    }
    this.ready = new Promise<R>((resolve, reject) => {
      this.rejectReady = reject;
      this.worker.onmessage = (e: MessageEvent) => {
        const m = e.data;
        if (this.disposed || !m) return;
        if (m.type === "ready") {
          if (this.settled) return;
          try { mix.attach(id, this.channel.port2); }
          catch (e) { this.fail(e instanceof Error ? e : new Error(String(e))); return; }
          this.settled = true;
          this.attached = true;
          resolve(m as R);
        } else if (m.type === "error") {
          this.fail(new Error(String(m.message)));
        } else onMessage(m);
      };
      // a module Worker that fails to load (a 404 after the site was updated, say) fires a bare Event
      this.worker.onerror = (e) => {
        e.preventDefault();
        this.fail(new Error(e.message || (this.settled ? `${label} failed` : `${label} could not be loaded (if the site was just updated, reload the page)`)));
      };
    });
    this.ready.catch(() => {}); // a caller that awaits it sees the rejection; nobody else should
  }

  /** If init cannot be transferred, construction leaves no caller able to dispose this lane. */
  initialize(options: Record<string, unknown>): void {
    const port = this.channel.port1;
    try { this.worker.postMessage({ type: "init", ...options, port }, [port]); }
    catch (e) { this.dispose(); throw e; }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.onmessage = null;
    this.worker.onerror = null;
    this.worker.terminate();
    this.channel.port1.close();
    // only a lane that joined the mix leaves it: a new lane may already be joining under the same id
    if (this.attached) this.mix.dropLane(this.id);
    else this.channel.port2.close();
    if (!this.settled) { this.settled = true; this.rejectReady(new LaneDisposed(this.label)); }
  }

  private fail(e: Error): void {
    if (this.disposed) return;
    const report = this.settled ? this.onFailure : null;
    this.onFailure = null;
    if (!this.settled) { this.settled = true; this.rejectReady(e); }
    this.dispose();
    report?.(e);
  }
}

// ------------------------------------------------------------------ kit piece lanes
/** Canonical material-card pack inputs; physics resolution stays in Rust. */
export interface KitMaterialOptions {
  surfacePack: Uint8Array;
  /** Omitted: explicitly use the primary material on both vibrating surfaces. */
  secondaryPack?: Uint8Array;
  strikerPack: Uint8Array;
  temperatureAxis: string;
  temperatureK: number;
  /** Per-solid source coordinates, whitespace-separated AXIS=VALUE in the
   * card's SI quantity convention. Each record is independent, including when
   * the secondary reuses the primary card. Empty means no extra coordinates. */
  heldEnvironment?: { primary: string; secondary: string; striker: string };
  /** Geometric effective volume: mass follows the striker material's density. */
  strikerVolumeM3: number;
  strikerTipRadiusM: number;
  /** Independently declared Hunt-Crossley impact loss [s/m]. */
  impactLossSM: number;
  /** Selected source viscosity replaces the surfaces' preset structural decay. */
  bendingLoss?: {
    model: 'kelvin-voigt-plane-stress';
    frequencyAxis: string;
    frequencyHz: number;
    primaryAngleRad: number;
    secondaryAngleRad: number;
  };
  /** Drum-head loss, exclusive with bendingLoss. A curve reads each original
   *  head card at its complete held conditions; its band and coefficients stay in Rust.
   *  Cymbals and hi-hats retain their existing loss in either film mode. */
  filmLoss?: 'stated-unknown' | { model: 'generalized-maxwell'; frequencyAxis: string };
}
export interface KitMaterialInfo {
  primary: { stateIdentity: string; cardIdentity: string; densityKgM3: number; youngPa: number; poisson: number };
  secondary: KitMaterialInfo['primary'];
  striker: KitMaterialInfo['primary'];
  strikerVolumeM3: number;
  strikerMassKg: number;
  strikerTipRadiusM: number;
  impactLossSM: number;
  importedPacks: number;
  bendingLoss?: null | {
    model: 'kelvin-voigt-plane-stress';
    primary: { stateIdentity: string; matrixPaS: number[]; omegaBandRadS: [number, number]; angleRad: number };
    secondary: { stateIdentity: string; matrixPaS: number[]; omegaBandRadS: [number, number]; angleRad: number };
  };
  /** The stated-unknown receipt, or null when no such declaration was made. */
  filmLossStatedUnknown?: string | null;
  /** Native source-curve receipt; the remaining edge loss is explicitly unknown. */
  filmLossCurve?: null | {
    property: 'loss_tangent_tensile';
    temperatureK: number;
    bandHz: [[number, number], [number, number]];
    edgeLoss: string;
  };
}
export interface KitReady {
  /** Both head tensions can be set independently in N/m. */
  canTune?: boolean;
  /** The source-card constructor accepts a different solid at the original dimensions. */
  canCast?: boolean;
  /** Additional contact bodies accepted by this engine and piece. */
  strikers?: string[];
  info: { piece: string; gridScale: number; radius: number; surfaceNodes: number; h: number; bodies: { name: string; nodes: number; h?: number; facing?: number }[];
    /** Integration rate in Hz, which can exceed the requested minimum. */
    rate?: number;
    gas?: { temperatureK: number; pressurePa: number; densityKgM3: number; soundSpeedMps: number; sourceSpecies?: number };
    materials?: KitMaterialInfo | null;
    /** A drum's head-loss receipt: preset fit, stated unknown, or remaining unknown edge loss; null for cymbals. */
    headLoss?: string | null };
  /** Exact requested atmosphere, retained through every grid trial and rebuild. */
  gasRecord?: string;
  /** The shared hi-hat's prepared pedal load; absent on fixed presets. */
  hihatPedal?: { initialForceN: number };
  /** Second head or plate. Multiply local motion by facing to use the struck face's axis. */
  lower?: { xy: Float32Array; h: number; radius: number; facing: number };
  /** Number of distinct wire rows resolved on the lower head. */
  wireRows?: number;
  xy: Float32Array;
  h: number;
  radius: number;
  scale: number;
  /** The measured speed at this grid; absent for a lane that is computed ahead (`handOver`). */
  realtime?: number;
  /** Receiver sensitivity [FS/Pa] applied to physical pressure. */
  pressureGain?: number;
  /** Monitor calibration. Common pressure always reports 1 and "none". */
  levelFix?: number;
  levels?: "ok" | "none";
  /** Grids of the list whose build refused, with the engine's text; empty when none did (absent from an older worker). */
  refused?: { scale: number; message: string }[];
}
export interface KitField {
  frame: number;
  /** The lane epoch it was computed in (see KitLane.resync). */
  epoch?: number;
  v: Float32Array;
  /** Signed transverse travel [m], at the same sample and nodes as v. */
  displacement?: Float32Array;
  /** Same sample on the lower grid, along that body's normal [m/s, m]. */
  lower?: { v: Float32Array; displacement: Float32Array };
  /** Signed row number on the lower grid. Positive motion points out below the head. */
  wires?: Record<number, { v: Float32Array; displacement: Float32Array }>;
  kinetic: number;
  force: number;
}
/** The surface every `stepMs` for the first milliseconds after a stroke, `count` arrays back to back. */
export interface KitBurst {
  frame: number;
  takeId?: number;
  stepMs: number;
  count: number;
  v: Float32Array;
  /** Peak striker force [N] in each step, ending at the corresponding velocity snapshot. */
  forceN: Float32Array;
  /** Kinetic energy of the piece [J] at each snapshot. Excludes the striker. */
  kineticJ: Float64Array;
}
export interface LaneWorkerStats {
  realtime: number;
  renderedFrames: number;
  skippedFrames: number;
  lateEvents: number;
  asleep?: boolean;
  voices?: number;
  peakPa?: number;
  dynamicModes?: number;
  noteOns?: number;
  refusedNoteOns?: number;
  /** Piano: sounding-string mechanical steps exceeding slope/strain bounds or losing positive tension. */
  stretchOutOfDomain?: number;
  forcedRetirements?: number;
}

/** A mechanical command: either a stick impact or a pedal force, never an audio envelope. */
type LaterContact = { x: number; y: number; speed: number; offset: number };
export type KitAction = { x: number; y: number; speed: number; others?: LaterContact[]; striker?: string } | { pedalForceN: number; transitionSeconds: number };
/** A fixed-score command at an absolute frame of the music; simultaneous commands retain their order. */
export type KitScoreEvent = { frame: number; takeId?: number } & KitAction;
/** A key or pedal event of a fixed score (one operation per event; silent lifts a key without a strike). */
export interface PianoScoreEvent { frame: number; on?: number; off?: number; silent?: number; speed?: number; sustain?: number; unaCorda?: boolean; sostenuto?: boolean }

/** One kit piece computed in its own Worker, playing into a lane of the mix. */
export class KitLane implements AheadLane {
  readonly piece: string;
  readonly ready: Promise<KitReady>;
  onField: ((f: KitField) => void) | null = null;
  onBurst: ((b: KitBurst) => void) | null = null;
  onTake: ((id: number, samples: Float32Array, steadyForceN?: number) => void) | null = null;
  onStats: ((s: LaneWorkerStats) => void) | null = null;
  /** About every 0.1 s: computed up to `frame`, which took `busyMs` of wall time since the last resync. */
  onProgress: ((p: Progress) => void) | null = null;
  private readonly lane: LaneWorker<KitReady>;
  private readonly worker: Worker;

  /**
   * `chunk`: most frames per audio message (default 128; a score lane far ahead can send larger ones, see lane.js).
   * `handOver`: play a score that is computed ahead at any speed; audio and fields leave the Worker that
   * many frames before their time, and nothing is ever skipped (./ahead.ts, lane.js).
   * `scales`: grid coarsenings, finest first; the first the engine can build plays (./detail.ts).
   * `benchMs`: how much of one stroke the reported speed is measured over (default 112 ms; see kit/worker.js).
   * `waitForInput`: keep a prepared instrument at rest until its first impact or pedal action.
   * `displacement`: request node displacements together with velocities from engines that expose them.
   * `gasRecord`: one canonical gas-state record retained through grid trials and rebuilding; an
   * explicit record requires an engine with material-atmosphere support.
   * `gasSources`: canonical source triples for a thermochemical gas record;
   * the same immutable source state reaches loading and microphone propagation.
   * `materials`: source-bound elastic surfaces and a spherical striker. Bulk material data changes
   * mass, stiffness and Hertz contact; preset T60/support/rim/wire laws remain separate declarations.
   * `hihatPedal`: settle the shared `hihat` under this force before benchmarking and playing it.
   * The same gas/material sources and cymbal motion are retained through later pedal commands.
   * `description`: the text of a struck vessel's description file (fs_vkplate::vessel). `piece` then only
   * names the lane, `scales` coarsen the described grid, and `pedal` presses the vessel's pad onto its film.
   * `cards`: build the piece from the kit's own specimen cards, as a performance is solved, with this wire
   * load [N/m] and striker (mass [kg], K, alpha, mu, patch radius [m]), or with `settings`, the rows a
   * performance's score sets on it (name, tab, value). `reduction`: with `cards` or a
   * `description`, let a coarse grid step slower than 48 kHz and follow the standing air waves less far up
   * (`airReach`: waves across the head with `cards`, Hz with a description).
   */
  constructor(mix: LiveMix, piece: string, opts: { compiled?: WebAssembly.Module; gain?: number; description?: string; strikers?: Record<string, readonly number[]>; cards?: { settings?: string; headTensions?: readonly [number, number]; solid?: readonly [number, number, number, number]; strandLoadPerM?: number; striker?: readonly number[] }; reduction?: { slowestClockHz?: number; airReach?: number; shortWaves?: readonly number[]; without?: readonly string[] }; gasRecord?: string; gasSources?: GasSourceOptions; materials?: KitMaterialOptions; hihatPedal?: { initialForceN: number }; aheadFrames?: number; chunk?: number; handOver?: number; scales?: readonly number[]; benchMs?: number; fieldHz?: number; fieldFrames?: number; bursts?: boolean; waitForInput?: boolean; displacement?: boolean }) {
    this.piece = piece;
    this.lane = new LaneWorker<KitReady>(`${LIVE_BASE_URL}/kit/worker.js`, `kit-${piece}`, `the ${piece} engine`, mix, piece, (m) => {
      if (m.type === "field") this.onField?.(m as unknown as KitField);
      else if (m.type === "burst") this.onBurst?.(m as unknown as KitBurst);
      else if (m.type === "take" && typeof m.id === "number" && m.samples instanceof Float32Array)
        this.onTake?.(m.id, m.samples, typeof m.steadyForceN === "number" ? m.steadyForceN : undefined);
      else if (m.type === "stats") this.onStats?.(m as unknown as LaneWorkerStats);
      else if (m.type === "progress") this.onProgress?.(m as unknown as Progress);
    });
    this.worker = this.lane.worker;
    this.ready = this.lane.ready;
    this.lane.initialize({ piece, ...opts });
  }
  strike(x: number, y: number, speed: number, frame?: number, takeId?: number, others?: LaterContact[], striker?: string): void {
    this.worker.postMessage({ type: "strike", x, y, speed, frame, takeId, others, striker });
  }
  /** Move the shared hi-hat's pull rod without adding a stick stroke or resetting its ringing. */
  pedal(forceN: number, transitionSeconds: number, frame?: number): void {
    this.worker.postMessage({ type: "pedal", forceN, transitionSeconds, frame });
  }
  sequence(startFrame: number, loopFrames: number, events: ({ offset: number } & KitAction)[]): void {
    this.worker.postMessage({ type: "sequence", startFrame, loopFrames, events });
  }
  /** Replace the fixed score, retaining earlier pending events only if an inclusive boundary is given. */
  score(events: KitScoreEvent[], fromFrame?: number): void {
    this.worker.postMessage({ type: "score", events, fromFrame });
  }
  stopScore(): void {
    this.worker.postMessage({ type: "stopScore" });
  }
  /** After `mix.cut(epoch)` answered `frame`: start afresh there, from rest, with `play` or silence. */
  resync(epoch: number, frame: number, play?: ScorePlay): void {
    this.worker.postMessage({ type: "resync", epoch, frame, play });
  }
  /** Compute up to `frames` ahead of the music. */
  ahead(frames: number): void {
    this.worker.postMessage({ type: "ahead", frames });
  }
  stop(): void {
    this.worker.postMessage({ type: "stop" });
  }
  /** Called once if the engine fails after it was ready; the lane has already left the mix (LaneWorker.onFailure). */
  set onFailure(f: ((e: Error) => void) | null) {
    this.lane.onFailure = f;
  }
  /** Terminate the Worker and leave the mix; a `ready` still pending rejects with LaneDisposed. */
  dispose(): void {
    this.onField = this.onBurst = null;
    this.onStats = null;
    this.onProgress = null;
    this.lane.dispose();
  }
}

export interface PianoReady {
  info: Record<string, unknown>;
  boardCoordinates: number;
  /** Present when snapshots were requested: the board's quadrature points and mode shapes. */
  board?: { xy: Float32Array; shapes: Float32Array; modeHz: Float64Array };
  keyGeometry?: Float64Array;
}

/** The live piano computed in its own Worker, playing into a lane of the mix. */
export class PianoLane implements AheadLane {
  readonly ready: Promise<PianoReady>;
  onStats: ((s: LaneWorkerStats) => void) | null = null;
  /** As KitLane.onProgress. */
  onProgress: ((p: Progress) => void) | null = null;
  /** engine.snapshot() for the state at frame `frame` (only with `snapshotHz`), and its lane epoch. */
  onSnapshot: ((frame: number, data: Float32Array, epoch: number) => void) | null = null;
  private readonly lane: LaneWorker<PianoReady>;
  private readonly worker: Worker;

  /** `chunk` and `handOver` as KitLane; without options.boardCoordinates the score board of boards.js plays. */
  constructor(mix: LiveMix, opts: { aheadFrames?: number; chunk?: number; handOver?: number; options?: PianoEngineOptions; gain?: number; snapshotHz?: number } = {}) {
    this.lane = new LaneWorker<PianoReady>(`${LIVE_BASE_URL}/piano/lane-worker.js`, "piano-lane", "the piano engine", mix, "piano", (m) => {
      if (m.type === "snapshot") this.onSnapshot?.(m.frame as number, m.data as Float32Array, (m.epoch as number) ?? 0);
      else if (m.type === "stats") this.onStats?.(m as unknown as LaneWorkerStats);
      else if (m.type === "progress") this.onProgress?.(m as unknown as Progress);
    });
    this.worker = this.lane.worker;
    this.ready = this.lane.ready;
    this.lane.initialize(opts);
  }
  sequence(startFrame: number, loopFrames: number, events: { offset: number; on?: number; off?: number; speed?: number }[]): void {
    this.worker.postMessage({ type: "sequence", startFrame, loopFrames, events });
  }
  /** Replace the fixed score (played once, sorted once in the Worker). */
  score(events: PianoScoreEvent[]): void {
    this.worker.postMessage({ type: "score", events });
  }
  /** Drop the rest of the score; every key and the pedal are released. */
  stopScore(): void {
    this.worker.postMessage({ type: "stopScore" });
  }
  /** After `mix.cut(epoch)` answered `frame`: start afresh there, from rest, with `play` or silence. */
  resync(epoch: number, frame: number, play?: ScorePlay): void {
    this.worker.postMessage({ type: "resync", epoch, frame, play });
  }
  /** Compute up to `frames` ahead of the music. */
  ahead(frames: number): void {
    this.worker.postMessage({ type: "ahead", frames });
  }
  stop(): void {
    this.worker.postMessage({ type: "stop" });
  }
  /** Called once if the engine fails after it was ready; the lane has already left the mix (LaneWorker.onFailure). */
  set onFailure(f: ((e: Error) => void) | null) {
    this.lane.onFailure = f;
  }
  /** Terminate the Worker and leave the mix; a `ready` still pending rejects with LaneDisposed. */
  dispose(): void {
    this.onSnapshot = null;
    this.onStats = null;
    this.onProgress = null;
    this.lane.dispose();
  }
}
