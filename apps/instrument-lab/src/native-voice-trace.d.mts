export const TRACE_LIMIT: number;
export const TRACE_HEADER_LIMIT: number;
export const TRACE_RESULT: string;
export interface VoiceTrace {
  header: {rows:number; rate_hz:number; fold_length_m:number; wav_blake3:string; input_blake3:string};
  headerBytes: Uint8Array;
  bytes: Uint8Array;
}
export function voiceTracePlan(source:string): {rows:number; rate:number};
export function readVoiceTrace(header:Uint8Array, data:Uint8Array, plan?:ReturnType<typeof voiceTracePlan>): VoiceTrace;
export function voiceTraceWindow(trace:VoiceTrace, start:number, end:number): {
  seconds:number[]; gapMm:number[]; flowMlS:number[]; count:number; flowRms:number;
  crossings:number; firstSeconds:number|null; lastSeconds:number|null; longestSeconds:number|null; cycleHz:number|null;
};
