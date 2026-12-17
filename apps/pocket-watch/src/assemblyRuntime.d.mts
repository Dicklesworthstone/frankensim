export declare const SNAPSHOT_DESCRIPTOR_SCHEMA: 'frankensim.runtime.snapshot_descriptor.v1';
export declare const WINDOW_LEDGER_SCHEMA: 'frankensim.window_ledger.v1';

export declare const POCKET_WATCH_ASSETS: Readonly<{
  assembly: string;
  packs: readonly string[];
  dtS: number;
  horizonS: number;
  turnProbe: string;
  spinProbe: string;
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

export interface LedgerColorTag {
  color: string;
  payload?: unknown;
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

export declare function framePacks(packs: readonly Uint8Array[]): {
  bytes: Uint8Array;
  lengths: Uint32Array;
};

export declare function parseRuntimeRefusal(raw: unknown): RuntimeRefusalInfo;
export declare function extractTurnPeaks(turn: readonly number[] | Float64Array): number[];
export declare function measureTailAmplitudeRad(peaks: readonly number[], windowCount?: number): number;
export declare function measureTailFrequencyHz(
  turn: readonly number[] | Float64Array,
  dtS: number,
  cycles?: number,
): number;
export declare function closedFormEscapementBalance(params: {
  muPallet: number;
  rhoOilKgM3: number;
  nuOilM2S: number;
}): { freeFrequencyHz: number; steadyAmplitudeRad: number };

export declare class AssemblyRuntimeError extends Error {
  readonly code: string;
  readonly stage: string;
  constructor(refusal: RuntimeRefusalInfo);
}

export declare class PocketWatchAssemblySession {
  readonly descriptor: SnapshotDescriptor;
  readonly inputs: RuntimeInputDescriptor[];
  readonly snapshotLen: number;

  constructor(runtime: unknown);
  static load(
    WasmRuntimeClass: unknown,
    fsimBytes: Uint8Array,
    packs: readonly Uint8Array[],
    options?: {
      seedOverride?: bigint | number;
      precision?: 'f64' | 'f32' | 'mixed';
      rungIndex?: number;
    },
  ): PocketWatchAssemblySession;

  probe(name: string): RuntimeProbeDescriptor;
  timeS(): number;
  steps(): bigint;
  isHalted(): boolean;
  takeRefusal(): RuntimeRefusalInfo | null;
  step(dtS: number): bigint;
  readRawProbes(): Float64Array;
  recordScalarTrace(probeName: string, dtS: number, stepCount: number): Float64Array;
  ledger(): WindowLedgerSnapshot;
  rewind(): void;
  dispose(): void;
}
