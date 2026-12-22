export declare const SNAPSHOT_DESCRIPTOR_SCHEMA: 'frankensim.runtime.snapshot_descriptor.v1';
export declare const WINDOW_LEDGER_SCHEMA: 'frankensim.window_ledger.v1';

export type DrumEngineBackend = 'legacy' | 'assembly';
export declare function resolveDrumEngineMode(search?: string): DrumEngineBackend;

export declare const DRUM_STRIKE_ASSETS: Readonly<{
  assembly: string;
  packs: readonly string[];
  sampleRateHz: number;
  dtS: number;
  fullScalePa: number;
  batterProbe: string;
  resonantProbe: string;
}>;

export interface RuntimeRefusalInfo {
  code: string;
  stage: string;
  message: string;
}

export interface RuntimeInputDescriptor {
  index: number;
  name: string;
  target: string;
  port: string;
  unit: string;
  dims: [number, number, number, number, number, number];
  width: number;
  default_value: number | null;
}

export interface MicrophoneClock {
  readonly dtS: number;
  readonly substeps: number;
  readonly sampleRateHz: number;
}

export interface RuntimeProbeDescriptor {
  index: number;
  name: string;
  kind: string;
  target: string;
  quantity: string;
  unit: string;
  dims: [number, number, number, number, number, number];
  offset: number;
  len: number;
  shape: number[];
}

export interface SnapshotDescriptor {
  schema: string;
  assembly: string;
  total_len: number;
  probes: RuntimeProbeDescriptor[];
}

export interface WindowLedgerTotals {
  stored_change_j: number;
  boundary_energy_in_j: number;
  sink_heat_j: number;
  dissipated_j: number;
  numerical_loss_j: number;
  connection_defect_j: number;
  energy_residual_j: number;
  largest_absolute_energy_defect_j: number;
  entropy_generated_j_per_k: number;
  mass_residual_kg: number | null;
}

export interface LedgerColorTag {
  color: string;
  payload?: unknown;
}

export interface WindowLedgerSnapshot {
  schema: string;
  steps: number;
  duration_s: number;
  overall_color: LedgerColorTag;
  energy_color: LedgerColorTag;
  entropy_color: LedgerColorTag;
  mass_color: LedgerColorTag | null;
  totals: WindowLedgerTotals;
  [key: string]: unknown;
}

export interface LoadSessionOptions {
  seedOverride?: bigint | number;
  precision?: 'f64' | 'f32' | 'mixed';
  rungIndex?: number;
}

export declare function framePacks(packs: readonly Uint8Array[]): {
  bytes: Uint8Array;
  lengths: Uint32Array;
};

export declare function parseRuntimeRefusal(raw: unknown): RuntimeRefusalInfo;

export declare class AssemblyRuntimeError extends Error {
  readonly code: string;
  readonly stage: string;
  constructor(refusal: RuntimeRefusalInfo);
}

export declare class AssemblyRuntimeSession {
  static microphoneSubsteps(count: number): number;
  readonly descriptor: SnapshotDescriptor;
  readonly inputs: RuntimeInputDescriptor[];
  readonly snapshotLen: number;

  constructor(runtime: unknown);
  static load(
    WasmRuntimeClass: unknown,
    fsimBytes: Uint8Array,
    packs: readonly Uint8Array[],
    options?: LoadSessionOptions,
  ): AssemblyRuntimeSession;

  precision(): string;
  chosenRungs(): Array<{ part: string; rung: string }>;
  timeS(): number;
  steps(): bigint;
  isHalted(): boolean;
  takeRefusal(): RuntimeRefusalInfo | null;
  probe(name: string): RuntimeProbeDescriptor;
  microphoneClock(name: string): MicrophoneClock | undefined;
  input(name: string): RuntimeInputDescriptor;
  setInput(name: string, value: number): void;
  step(dtS: number): bigint;
  readRawProbes(): Float64Array;
  readNamedProbes(): Record<string, number | Float64Array>;
  /** frames counts finite samples delivered. Read steps() for the native clock. */
  renderAudioBlock(
    probeName: string,
    dtS: number,
    substeps: number,
    out: Float32Array,
    fullScale?: number,
  ): { frames: number; refusal: RuntimeRefusalInfo | null };
  /** Equal-length, disjoint channel views. Peaks are in raw probe units. */
  renderDualProbeBlock(
    firstProbeName: string,
    secondProbeName: string,
    dtS: number,
    outFirst: Float32Array,
    outSecond: Float32Array,
    fullScale?: number,
    substeps?: number,
  ): { frames: number; peakFirst: number; peakSecond: number; refusal: RuntimeRefusalInfo | null };
  ledger(): WindowLedgerSnapshot;
  checkpoint(): unknown;
  restore(cp: unknown): void;
  retrigger(): void;
  dispose(): void;
}
