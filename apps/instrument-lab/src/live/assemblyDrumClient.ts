// Typed browser client for the generic `fs-runtime-wasm` assembly binding
// (bead frankensim-rc-1109-root-3gc12.11.9).
//
// Runs `drum_strike.fsim` (or any admitted `.fsim` assembly + material packs)
// in `/live/assembly/worker.js` wired directly to the shared `fs-live-sink`
// AudioWorklet, with zero bespoke engine crate and zero hard-coded snapshot offsets.

import { LIVE_BASE_URL, LiveRefusal, createLiveSink, type LiveSink } from './liveAudio';
import type { DrumMonitor } from './drumClient';
import type {
  RuntimeInputDescriptor,
  SnapshotDescriptor,
  WindowLedgerSnapshot,
} from './assemblyRuntime.mjs';

export interface AssemblyDrumOptions {
  baseUrl?: string;
  assemblyUrl?: string;
  packUrls?: string[];
  precision?: 'f64' | 'f32' | 'mixed';
  rungIndex?: number;
  seedOverride?: number;
  batterProbe?: string;
  resonantProbe?: string;
  /** Declared mechanical steps per 48 kHz microphone sample, 1 to 16. */
  substeps?: number;
  fullScalePa?: number;
  monitor?: DrumMonitor;
  targetMs?: number;
  adaptiveTarget?: boolean;
  snapshotHz?: number;
  autoStrike?: boolean;
  destination?: AudioNode;
}

export interface AssemblyDrumReady {
  assemblyUrl: string;
  precision: string;
  chosenRungs: Array<{ part: string; rung: string }>;
  inputs: RuntimeInputDescriptor[];
  descriptor: SnapshotDescriptor;
  sampleRateHz: number;
  substeps: number;
  fullScalePa: number;
  batterProbe: string;
  resonantProbe: string;
  monitor: DrumMonitor;
  buildMs: number;
}

export interface AssemblyDrumSnapshot {
  timeS: number;
  steps: number;
  probes: Record<string, number | number[]>;
  ledger: WindowLedgerSnapshot;
  peakPa: [number, number];
  renderedFrames: number;
  aheadMs: number;
}

export interface AssemblyDrumStats {
  realtimeFactor: number | null;
  worstChunkMs: number;
  queuedMs: number;
  targetMs: number;
  targetRaises: number;
  underruns: number;
  underrunFrames: number;
  renderedFrames: number;
  playedFrames: number;
  monitor: DrumMonitor;
  halted: { code: string; stage?: string; message: string } | null;
  latencyEstimateMs: number;
}

type Pending = {
  resolve: (value: unknown) => void;
  reject: (reason: LiveRefusal) => void;
  settleOn: string;
};

export class AssemblyDrumClient {
  ready: AssemblyDrumReady;

  private readonly worker: Worker;
  private readonly sink: LiveSink;
  private readonly pending = new Map<number, Pending>();
  private readonly snapshotListeners = new Set<(snapshot: AssemblyDrumSnapshot) => void>();
  private readonly statsListeners = new Set<(stats: AssemblyDrumStats) => void>();
  private readonly errorListeners = new Set<(error: LiveRefusal) => void>();
  private nextId = 1;
  private disposed = false;

  private constructor(worker: Worker, sink: LiveSink, ready: AssemblyDrumReady) {
    this.worker = worker;
    this.sink = sink;
    this.ready = ready;
    worker.onmessage = (event: MessageEvent) => this.receive(event.data);
    worker.onerror = (event: ErrorEvent) => {
      const refusal = new LiveRefusal('worker_error', event.message || 'the assembly runtime worker crashed');
      for (const waiter of this.pending.values()) waiter.reject(refusal);
      this.pending.clear();
      for (const listener of this.errorListeners) listener(refusal);
    };
  }

  static async create(
    audioContext: AudioContext,
    options: AssemblyDrumOptions = {},
  ): Promise<AssemblyDrumClient> {
    const baseUrl = options.baseUrl ?? LIVE_BASE_URL;
    const sink = await createLiveSink(
      audioContext,
      options.destination ? { baseUrl, destination: options.destination } : { baseUrl },
    );
    const worker = new Worker(`${baseUrl}/assembly/worker.js`, {
      type: 'module',
      name: 'fs-runtime-assembly',
    });
    const port = sink.createProducerPort();
    const first = new Promise<AssemblyDrumReady>((resolve, reject) => {
      worker.onmessage = (event: MessageEvent) => {
        const message = event.data;
        if (message?.type === 'ready') resolve(message as AssemblyDrumReady);
        else if (message?.type === 'error') {
          reject(new LiveRefusal(String(message.code), String(message.message), message.command));
        }
      };
      worker.onerror = (event) => {
        reject(new LiveRefusal('worker_error', event.message || 'the assembly runtime worker failed to load'));
      };
    });
    worker.postMessage(
      {
        type: 'init',
        sampleRate: audioContext.sampleRate,
        port,
        assemblyUrl: options.assemblyUrl,
        packUrls: options.packUrls,
        precision: options.precision,
        rungIndex: options.rungIndex,
        seedOverride: options.seedOverride,
        batterProbe: options.batterProbe,
        resonantProbe: options.resonantProbe,
        substeps: options.substeps,
        fullScalePa: options.fullScalePa,
        monitor: options.monitor,
        targetMs: options.targetMs,
        adaptiveTarget: options.adaptiveTarget,
        snapshotHz: options.snapshotHz,
        autoStrike: options.autoStrike,
      },
      [port],
    );
    let ready: AssemblyDrumReady;
    try {
      ready = await first;
      if (audioContext.state === 'suspended') await audioContext.resume();
    } catch (error) {
      worker.onmessage = null;
      worker.onerror = null;
      worker.terminate();
      sink.dispose();
      throw error;
    }
    return new AssemblyDrumClient(worker, sink, ready);
  }

  /** Rewind to the saved initial checkpoint and trigger a clean strike. */
  strike(): Promise<'retriggered'> {
    return this.request<{ outcome: 'retriggered' }>('strike', {}, 'strike').then((r) => r.outcome);
  }

  /** Rewind to the saved initial state and silence the output. */
  reset(): Promise<void> {
    return this.request<void>('reset', {}, 'done');
  }

  /** Update an interactive input declared in `ready.inputs`. */
  setInput(name: string, value: number): Promise<void> {
    return this.request<void>('setInput', { name, value }, 'done');
  }

  setMonitor(mode: DrumMonitor): Promise<void> {
    return this.request<void>('setMonitor', { mode }, 'done');
  }

  onSnapshot(listener: (snapshot: AssemblyDrumSnapshot) => void): () => void {
    this.snapshotListeners.add(listener);
    return () => this.snapshotListeners.delete(listener);
  }

  onStats(listener: (stats: AssemblyDrumStats) => void): () => void {
    this.statsListeners.add(listener);
    return () => this.statsListeners.delete(listener);
  }

  onError(listener: (error: LiveRefusal) => void): () => void {
    this.errorListeners.add(listener);
    return () => this.errorListeners.delete(listener);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const waiter of this.pending.values()) {
      waiter.reject(new LiveRefusal('disposed', 'the assembly drum client was disposed'));
    }
    this.pending.clear();
    this.worker.onmessage = null;
    this.worker.onerror = null;
    this.worker.postMessage({ type: 'cmd', name: 'dispose' });
    setTimeout(() => this.worker.terminate(), 250);
    this.sink.flush();
    this.sink.dispose();
    this.snapshotListeners.clear();
    this.statsListeners.clear();
    this.errorListeners.clear();
  }

  private request<T>(name: string, args: object, settleOn: string): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new LiveRefusal('disposed', 'the assembly drum client was disposed', name));
    }
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (v: unknown) => void, reject, settleOn });
      this.worker.postMessage({ type: 'cmd', id, name, args });
    });
  }

  private settle(id: unknown, type: string, value: unknown): void {
    if (typeof id !== 'number') return;
    const waiter = this.pending.get(id);
    if (waiter && waiter.settleOn === type) {
      this.pending.delete(id);
      waiter.resolve(value);
    }
  }

  private receive(message: { type?: string; id?: number } & Record<string, unknown>): void {
    switch (message.type) {
      case 'snapshot': {
        const snapshot = message as unknown as AssemblyDrumSnapshot;
        for (const listener of this.snapshotListeners) listener(snapshot);
        break;
      }
      case 'stats': {
        const raw = message as unknown as Omit<AssemblyDrumStats, 'latencyEstimateMs'>;
        const stats: AssemblyDrumStats = {
          ...raw,
          latencyEstimateMs: raw.queuedMs + this.sink.deviceLatencyMs(),
        };
        for (const listener of this.statsListeners) listener(stats);
        break;
      }
      case 'ready':
        this.ready = message as unknown as AssemblyDrumReady;
        this.settle(message.id, 'ready', this.ready);
        break;
      case 'strike':
        this.settle(message.id, 'strike', message);
        break;
      case 'done':
        this.settle(message.id, 'done', undefined);
        break;
      case 'error': {
        const refusal = new LiveRefusal(
          String(message.code ?? 'worker_error'),
          String(message.message ?? 'unknown error'),
          typeof message.command === 'string' ? message.command : undefined,
        );
        const waiter = typeof message.id === 'number' ? this.pending.get(message.id) : undefined;
        if (waiter && typeof message.id === 'number') {
          this.pending.delete(message.id);
          waiter.reject(refusal);
        } else {
          for (const listener of this.errorListeners) listener(refusal);
        }
        break;
      }
      default:
        break;
    }
  }
}
