export const NATIVE_WAVE_LIMIT: number;
export const PRESSURE_RECEIPT_HEADER: string;
export const VOICE_RIG_HEADER: string;
export const PRESSURE_RECEIPT_FORMAT: string;
export interface NativeWaveInfo {
  readonly sampleRateHz: number;
  readonly samples: number;
  readonly dataOffset: number;
  readonly dataBytes: number;
}
export interface NativeVoiceRigSummary {
  readonly suite: 'voice-rig';
  readonly site_clip: false;
  readonly output_rate_hz: number;
  readonly samples: number;
  readonly clipped: number;
  readonly rms_pa: number;
  readonly mean_glottal_flow_last_2_s_m3_s: number | null;
}
export function voiceRigSummary(text: string | null, info: NativeWaveInfo): NativeVoiceRigSummary;
export interface NativePressureReceipt {
  readonly format: string;
  readonly renderer: 'wind' | 'strings' | 'resolved' | 'finite-gas-string' | 'lip' | 'voice' | 'plate';
  readonly sampleRateHz: number;
  readonly samples: number;
  readonly fullScalePa: number;
  readonly clippedSamples: number;
  readonly receiverBandHz?: number;
  readonly dryShell?: Readonly<{modes:number; minHz:number; maxHz:number}>;
  readonly reedGridDelaySeconds?: number;
  readonly wavSha256: string;
}
export interface NativeAttackPressure {
  readonly rmsPa: number;
  readonly highPa: number | null;
  readonly highShare: number | null;
}
export interface NativePressureComparison {
  readonly samples: number;
  readonly sampleRateHz: number;
  readonly durationSeconds: number;
  readonly truncated: boolean;
  readonly fullScalePa: number;
  readonly rmsA: number;
  readonly rmsB: number;
  readonly rmsDifference: number;
  readonly peakA: number;
  readonly peakB: number;
  readonly levelDifferenceDb: number | null;
  readonly levelVariationDb: Readonly<{a: number; b: number}> | null;
  readonly identical: boolean;
}
export function inspectNativeWave(bytes: Uint8Array, limit?: number, renderer?: string, decimate?: boolean): NativeWaveInfo;
export function validatePressureReceipt(value: unknown, info: NativeWaveInfo, renderer?: string): NativePressureReceipt;
export function verifyPressureReceipt(value: unknown, bytes: Uint8Array, renderer?: string): Promise<NativePressureReceipt>;
export function nativePcmSamples(bytes: Uint8Array): Float32Array;
export function hannBands(count:number, rate:number, upperHz:number, sample:(i:number) => number):
  Readonly<{rms:number; high:number | null; highShare:number | null}>;
export function compareAttackAt(aBytes: Uint8Array, aReceipt: NativePressureReceipt,
  bBytes: Uint8Array, bReceipt: NativePressureReceipt, seconds: number):
    Readonly<{startSeconds: number; upperHz: number; a: NativeAttackPressure; b: NativeAttackPressure}>;
export function compareLevelAt(aBytes: Uint8Array, aReceipt: NativePressureReceipt,
  bBytes: Uint8Array, bReceipt: NativePressureReceipt, seconds: number): {startSeconds: number; a: number; b: number};
export function compareNativePressure(aBytes: Uint8Array, aReceipt: NativePressureReceipt,
  bBytes: Uint8Array, bReceipt: NativePressureReceipt): NativePressureComparison;
