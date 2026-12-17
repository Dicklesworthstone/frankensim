import type {NativePressureReceipt} from "./native-wave.mjs";

export const LIP_RESULT: string;
export const LIP_PROVENANCE_LIMIT: number;
export interface LipWindows {
  bytes: Uint8Array;
  rate: number;
  samples: number;
  wavDigest: string;
  windows: {
    start_s: number;
    bore_mean_pa: number;
    bore_ac_rms_pa: number;
    bore_ac_peak_pa: number;
    gap_min_m: number;
    gap_mean_m: number;
    gap_max_m: number;
    closed_chunk_fraction: number;
    lip_tension_work_j?: [number, number];
  }[];
}
export function readLipWindows(bytes: Uint8Array, receipt?: NativePressureReceipt): LipWindows;
